'use strict';
/* Persistent driver for `CHAT=1 ./qwen3moe-accel8 <cache> <bits>`.
 *
 * The engine is NEVER modified by this file — we only speak its existing REPL
 * protocol, established by inspection of qwen3moe-accel8.FROZEN.c (run_chat):
 *
 *   stdout, per turn:   "\n> "            prompt, explicitly flushed
 *                       "<reply>\n"       one printf, flushed at end of turn
 *   stderr, per turn:   "[bench] generated=N | decode=..s | .. tok/s | prefill=..s | cache=..% | RSS=.. GB"
 *                       "[mem] peak_rss=.."
 *                   or  "[chat] context window full (X/Y tokens) ..."   turn refused
 *                   or  "[chat] message too long, skipped"              turn refused
 *                   or  "[chat] context reset"                          after /reset
 *
 *   stdin: exactly one line per message — fgets(line, 8192, stdin).
 *          "/reset" clears the KV history. Empty lines are ignored by the engine.
 *
 * Consequences we must live with (no engine changes allowed):
 *   - no token streaming: the reply exists only once generation has finished;
 *   - no interruption: a running generation ends only by killing the process
 *     (respawn reloads dense weights in ~1 s, but the expert cache goes cold);
 *   - one turn at a time: the REPL is strictly serial, so is this driver;
 *   - no system role, and no way to *insert* an assistant turn into the KV: the
 *     engine's history is only ever what the engine itself produced.
 */

const { spawn } = require('child_process');
const fs = require('fs');
const { EventEmitter } = require('events');

const PROMPT = '\n> ';
/* Quiescence before a PROMPT match counts as end-of-turn. The reply and the next
 * prompt are flushed back-to-back, so anything still in flight lands well inside
 * this window; it protects us from a reply that itself ends in "\n> ". */
const QUIESCE_MS = 150;

const BENCH_RE = /^\[bench\] generated=(\d+) \| decode=([\d.]+)s \| ([\d.]+) tok\/s \| prefill=([\d.]+)s \| cache=([\d.]+)% \| RSS=([\d.]+) GB/;
const CTX_FULL_RE = /^\[chat\] context window full \((\d+)\/(\d+) tokens\)/;
const MIDREPLY_RE = /^\[chat\] context window full mid-reply/;
const TOO_LONG_RE = /^\[chat\] message too long/;
const RESET_RE = /^\[chat\] context reset/;

/* Markers the tokenizer treats as atomic special tokens. Left as-is, message
 * content could forge ChatML turns; spacing them out defuses that and stays
 * readable. */
const SPECIAL_RE = /<\|(im_start|im_end|endoftext|object_ref_start|object_ref_end|box_start|box_end|quad_start|quad_end|vision_start|vision_end|vision_pad|image_pad|video_pad|tool_call|tool_response|fim_prefix|fim_middle|fim_suffix|fim_pad|repo_name|file_sep)\|>/g;

/* eslint-disable no-control-regex */
const CTRL_RE = /[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g;
/* eslint-enable no-control-regex */

class EngineError extends Error {
  constructor(code, message, extra) {
    super(message);
    this.name = 'EngineError';
    this.code = code;
    Object.assign(this, extra || {});
  }
}

/* Fold arbitrary text into ONE engine line.
 * The engine's turn separator is the newline that terminates fgets(), so a
 * multi-line message cannot contain "\n". CR is used instead: a real line-break
 * byte the Qwen tokenizer encodes normally (verified end-to-end against ACCEL8
 * with a multi-line C snippet), unlike a literal "\\n" escape which would leak
 * backslash-n into the model's own code output. */
function toEngineLine(text) {
  let s = String(text == null ? '' : text);
  s = s.replace(/\r\n?/g, '\n');
  s = s.replace(CTRL_RE, '');
  s = s.replace(SPECIAL_RE, '<| $1 |>');
  s = s.replace(/\n/g, '\r');
  s = s.replace(/^[\s\r]+|[\s\r]+$/g, '');
  if (s === '/reset') s = '/reset ';   /* the command namespace stays ours */
  return s;
}

class Engine extends EventEmitter {
  constructor(cfg, log) {
    super();
    this.cfg = cfg;
    this.log = log || (() => {});
    this.proc = null;
    this.state = 'stopped';       /* stopped | loading | ready | busy | dead */
    this.lastError = null;
    this._stopping = false;

    /* generation params — fixed for the lifetime of the process (ACCEL8 reads
     * them from the environment once, at startup) */
    this.params = { ctx: cfg.ctx, maxNew: cfg.maxNew, temp: cfg.temp, nucleus: cfg.nucleus };

    this._out = '';               /* stdout accumulator for the current turn */
    this._errLine = '';           /* stderr line accumulator */
    this._pending = null;
    this._readyWaiters = [];
    this._queue = Promise.resolve();

    this.stderrTail = [];
    this.stats = { turns: 0, startedAt: null, lastTurnAt: null, loadSeconds: null };
  }

  /* ---------------- lifecycle ---------------- */

  preflight() {
    if (!fs.existsSync(this.cfg.binary)) {
      throw new EngineError('binary_missing',
        `ACCEL8 binary not found: ${this.cfg.binary}. Set QWEN_BIN to the qwen3moe-accel8 executable.`);
    }
    try { fs.accessSync(this.cfg.binary, fs.constants.X_OK); }
    catch { throw new EngineError('binary_not_executable', `Not executable: ${this.cfg.binary}`); }
    if (!fs.existsSync(this.cfg.snap)) {
      throw new EngineError('model_missing',
        `Model snapshot not found: ${this.cfg.snap}. Set QWEN_SNAP to the model directory.`);
    }
    for (const f of ['tokenizer.json', 'config.json']) {
      if (!fs.existsSync(`${this.cfg.snap}/${f}`)) {
        throw new EngineError('model_incomplete', `Model snapshot is missing ${f}: ${this.cfg.snap}`);
      }
    }
  }

  async start() {
    if (this.proc) return;
    this.preflight();
    if (!(this.params.ctx >= 1 && this.params.ctx <= 4096)) {
      throw new EngineError('bad_ctx', `CTX must be 1..4096 (got ${this.params.ctx})`);
    }
    if (!(this.params.maxNew >= 1)) throw new EngineError('bad_max_new', 'MAX_NEW must be >= 1');
    if (this.params.maxNew >= this.params.ctx) {
      throw new EngineError('bad_max_new',
        `MAX_NEW (${this.params.maxNew}) must leave room inside CTX (${this.params.ctx}); ` +
        `the engine refuses any turn where history + prompt + MAX_NEW > CTX.`);
    }

    const env = Object.assign({}, process.env, {
      CHAT: '1',
      SNAP: this.cfg.snap,
      CTX: String(this.params.ctx),
      MAX_NEW: String(this.params.maxNew),
      TEMP: String(this.params.temp),
      NUCLEUS: String(this.params.nucleus),
    });

    this.state = 'loading';
    this.lastError = null;
    this._out = '';
    this._errLine = '';
    this.stderrTail = [];
    this.emit('state', this.state);

    const args = [String(this.cfg.cacheMB), String(this.cfg.bits)];
    this.log('info', `spawn ${this.cfg.binary} ${args.join(' ')} ` +
      `(CTX=${this.params.ctx} MAX_NEW=${this.params.maxNew} TEMP=${this.params.temp} NUCLEUS=${this.params.nucleus})`);

    const proc = spawn(this.cfg.binary, args, {
      cwd: this.cfg.cwd, env, stdio: ['pipe', 'pipe', 'pipe'],
    });
    this.proc = proc;
    this.stats.startedAt = Date.now();

    proc.stdout.setEncoding('utf8');
    proc.stderr.setEncoding('utf8');
    proc.stdout.on('data', (d) => this._onStdout(d));
    proc.stderr.on('data', (d) => this._onStderr(d));
    proc.stdin.on('error', () => { /* engine gone; the exit handler reports it */ });

    proc.on('error', (e) => {
      this.lastError = e.message;
      this.proc = null;
      this.state = 'dead';
      this._failPending(new EngineError('spawn_failed', `Could not start ACCEL8: ${e.message}`));
      this._failWaiters(new EngineError('spawn_failed', `Could not start ACCEL8: ${e.message}`));
    });

    proc.on('exit', (code, sig) => {
      const expected = this._stopping;
      this.proc = null;
      this.state = expected ? 'stopped' : 'dead';
      this.log('info', `engine exited (code=${code} signal=${sig})`);
      const err = new EngineError('engine_exited',
        `ACCEL8 exited (code=${code}${sig ? `, signal=${sig}` : ''}).` +
        (this.stderrTail.length ? ` Last output: ${this.stderrTail.slice(-3).join(' | ')}` : ''));
      this._failPending(err);
      if (!expected) this._failWaiters(err);
      this.emit('state', this.state);
    });

    /* Readiness = the first "\n> " prompt on stdout, i.e. run_chat's loop head. */
    await new Promise((resolve, reject) => {
      const to = setTimeout(
        () => reject(new EngineError('load_timeout', 'ACCEL8 did not reach its chat prompt within 300 s.')),
        300000);
      this._readyWaiters.push({
        resolve: () => { clearTimeout(to); resolve(); },
        reject: (e) => { clearTimeout(to); reject(e); },
      });
    });

    this.stats.loadSeconds = (Date.now() - this.stats.startedAt) / 1000;
    this.state = 'ready';
    this.emit('state', this.state);
    this.log('info', `engine ready in ${this.stats.loadSeconds.toFixed(1)} s`);
  }

  async stop() {
    if (!this.proc) { this.state = 'stopped'; return; }
    this._stopping = true;
    const proc = this.proc;
    /* Ctrl-D: fgets() returns NULL, run_chat() returns, main() returns 0. */
    try { proc.stdin.end(); } catch { /* already gone */ }
    await new Promise((resolve) => {
      let done = false;
      const finish = () => { if (!done) { done = true; resolve(); } };
      proc.once('exit', finish);
      const t1 = setTimeout(() => { try { proc.kill('SIGTERM'); } catch {} }, 3000);
      const t2 = setTimeout(() => { try { proc.kill('SIGKILL'); } catch {} }, 6000);
      const t3 = setTimeout(finish, 8000);
      proc.once('exit', () => { clearTimeout(t1); clearTimeout(t2); clearTimeout(t3); });
    });
    this._stopping = false;
    this.proc = null;
    this.state = 'stopped';
    this.emit('state', this.state);
  }

  /* Hard kill + fresh spawn. Drops the KV history; the session layer is told. */
  async restart(newParams) {
    this._stopping = true;
    if (this.proc) {
      const proc = this.proc;
      try { proc.kill('SIGKILL'); } catch {}
      await new Promise((r) => { proc.once('exit', r); setTimeout(r, 3000); });
    }
    this._stopping = false;
    this.proc = null;
    this._pending = null;
    this._out = '';
    this.state = 'stopped';
    if (newParams) Object.assign(this.params, newParams);
    await this.start();
    this.emit('kv-dropped');
  }

  /* ---------------- stream plumbing ---------------- */

  _onStdout(chunk) {
    this._out += chunk;
    if (this.state === 'loading') {
      if (this._out.endsWith(PROMPT)) {
        this._out = '';
        const waiters = this._readyWaiters; this._readyWaiters = [];
        waiters.forEach((w) => w.resolve());
      }
      return;
    }
    this._maybeFinish();
  }

  _onStderr(chunk) {
    this._errLine += chunk;
    let i;
    while ((i = this._errLine.indexOf('\n')) >= 0) {
      const line = this._errLine.slice(0, i);
      this._errLine = this._errLine.slice(i + 1);
      if (!line.trim()) continue;
      this.stderrTail.push(line);
      if (this.stderrTail.length > 80) this.stderrTail.shift();
      if (this.cfg.logLevel === 'debug') this.log('debug', `[accel8] ${line}`);
      this._classifyStderr(line);
    }
  }

  /* Opens the "turn is over" gate. Only lines the engine emits exactly once per
   * turn, after the reply has been printed, count. "[chat] context window full
   * mid-reply" is deliberately NOT one of them: it fires during generation and
   * is still followed by a normal [bench] line. */
  _classifyStderr(line) {
    const p = this._pending;
    if (!p) return;
    let m;
    if ((m = BENCH_RE.exec(line))) {
      p.meta = {
        generated: parseInt(m[1], 10),
        decode_s: parseFloat(m[2]),
        tok_per_s: parseFloat(m[3]),
        prefill_s: parseFloat(m[4]),
        expert_cache_hit_pct: parseFloat(m[5]),
        rss_gb: parseFloat(m[6]),
      };
      p.gate = true;
    } else if (MIDREPLY_RE.test(line)) {
      p.truncatedByContext = true;
    } else if ((m = CTX_FULL_RE.exec(line))) {
      p.refusal = new EngineError('context_full',
        `Engine context window is full (${m[1]}/${m[2]} tokens). Clear the chat to start a new context.`,
        { used: parseInt(m[1], 10), capacity: parseInt(m[2], 10) });
      p.gate = true;
    } else if (TOO_LONG_RE.test(line)) {
      p.refusal = new EngineError('message_too_long', 'ACCEL8 rejected the message: too long for a single turn.');
      p.gate = true;
    } else if (RESET_RE.test(line)) {
      p.gate = true;
      p.wasReset = true;
    }
    this._maybeFinish();
  }

  _maybeFinish() {
    const p = this._pending;
    if (!p || !p.gate) return;
    if (p.quiesce) { clearTimeout(p.quiesce); p.quiesce = null; }
    if (!this._out.endsWith(PROMPT)) return;
    p.quiesce = setTimeout(() => {
      if (this._pending !== p) return;
      p.quiesce = null;
      if (!this._out.endsWith(PROMPT)) return;   /* more arrived: not the end after all */
      this._settle(p);
    }, QUIESCE_MS);
  }

  _settle(p) {
    const raw = this._out.slice(0, this._out.length - PROMPT.length);
    this._out = '';
    this._pending = null;
    if (p.timer) clearTimeout(p.timer);
    if (p.quiesce) clearTimeout(p.quiesce);
    this.state = this.proc ? 'ready' : 'dead';
    this.emit('state', this.state);
    if (p.refusal) { p.reject(p.refusal); return; }
    p.resolve({
      text: raw.replace(/\s+$/, ''),
      meta: p.meta || null,
      truncatedByContext: !!p.truncatedByContext,
      wasReset: !!p.wasReset,
    });
  }

  _failPending(err) {
    const p = this._pending;
    if (!p) return;
    this._pending = null;
    if (p.timer) clearTimeout(p.timer);
    if (p.quiesce) clearTimeout(p.quiesce);
    p.reject(err);
  }

  _failWaiters(err) {
    const waiters = this._readyWaiters; this._readyWaiters = [];
    waiters.forEach((w) => w.reject(err));
  }

  /* ---------------- turns ---------------- */

  isBusy() { return this._pending !== null; }

  /* The queue advances on TURN completion, never on caller completion: a client
   * that aborts must not let the next turn write into a still-generating REPL. */
  _sendLine(line, opts) {
    opts = opts || {};
    let callerResolve, callerReject;
    const caller = new Promise((res, rej) => { callerResolve = res; callerReject = rej; });
    const run = () => this._runTurn(line, opts, callerResolve, callerReject);
    this._queue = this._queue.then(run, run);
    return caller;
  }

  _runTurn(line, opts, callerResolve, callerReject) {
    return new Promise((turnDone) => {
      if (!this.proc || this.state === 'dead') {
        callerReject(new EngineError('engine_down', 'ACCEL8 is not running. Start the server engine first.'));
        return turnDone();
      }
      let settled = false;
      let detached = false;   /* caller gave up; keep draining the REPL anyway */

      const p = {
        gate: false, meta: null, refusal: null, quiesce: null, timer: null,
        truncatedByContext: false, wasReset: false,
        resolve: (v) => {
          if (settled) return; settled = true;
          if (!detached) callerResolve(v);
          else this.log('info', `dropped a cancelled reply (${v.meta ? v.meta.generated : '?'} tokens)`);
          turnDone();
        },
        reject: (e) => {
          if (settled) return; settled = true;
          if (!detached) callerReject(e);
          turnDone();
        },
        detach: (reason) => {
          if (settled || detached) return;
          detached = true;
          callerReject(new EngineError('cancelled', reason ||
            'Generation cancelled. ACCEL8 cannot be interrupted, so it finishes the current reply in the background; use restart for a hard stop.'));
        },
      };

      if (opts.signal) {
        if (opts.signal.aborted) { callerReject(new EngineError('cancelled', 'Already cancelled.')); return turnDone(); }
        opts.signal.addEventListener('abort', () => p.detach(), { once: true });
      }

      const timeoutMs = opts.timeoutMs || this.cfg.requestTimeoutMs;
      p.timer = setTimeout(() => {
        if (this._pending !== p) return;
        this.log('error', `turn timed out after ${timeoutMs} ms — restarting the engine`);
        this._pending = null;
        p.reject(new EngineError('timeout',
          `ACCEL8 produced no reply within ${Math.round(timeoutMs / 1000)} s; the engine is being restarted.`));
        this.restart().catch((e) => this.log('error', `restart failed: ${e.message}`));
      }, timeoutMs);

      this._out = '';
      this._pending = p;
      this.state = 'busy';
      this.emit('state', this.state);
      this.stats.turns++;
      this.stats.lastTurnAt = Date.now();
      try {
        this.proc.stdin.write(line + '\n');
      } catch (e) {
        this._failPending(new EngineError('write_failed', `Could not write to ACCEL8: ${e.message}`));
      }
    });
  }

  /* Detach the caller from the turn in flight (soft stop). */
  cancelCurrent(reason) {
    const p = this._pending;
    if (!p) return false;
    p.detach(reason);
    return true;
  }

  /* One user turn. `text` may be multi-line; it is folded to the single-line
   * protocol. Resolves {text, meta, truncatedByContext}. */
  async chat(text, opts) {
    const line = toEngineLine(text);
    if (!line) throw new EngineError('empty_message', 'Message is empty after normalisation.');
    const bytes = Buffer.byteLength(line, 'utf8');
    if (bytes > this.cfg.maxMessageBytes) {
      throw new EngineError('message_too_long',
        `Message is ${bytes} bytes; ACCEL8 reads at most ${this.cfg.maxMessageBytes} per turn ` +
        `(fgets(8192) would split it in two and desynchronise the chat). Send a smaller selection.`,
        { bytes, limit: this.cfg.maxMessageBytes });
    }
    return this._sendLine(line, opts);
  }

  async reset() {
    if (!this.proc) return { wasReset: false };
    return this._sendLine('/reset', { timeoutMs: 60000 });
  }

  health() {
    return {
      state: this.state,
      pid: this.proc ? this.proc.pid : null,
      binary: this.cfg.binary,
      snapshot: this.cfg.snap,
      argv: [this.cfg.cacheMB, this.cfg.bits],
      params: Object.assign({}, this.params),
      turns: this.stats.turns,
      load_seconds: this.stats.loadSeconds,
      uptime_s: this.stats.startedAt ? Math.round((Date.now() - this.stats.startedAt) / 1000) : 0,
      last_error: this.lastError,
      stderr_tail: this.stderrTail.slice(-5),
    };
  }
}

module.exports = { Engine, EngineError, toEngineLine, PROMPT };
