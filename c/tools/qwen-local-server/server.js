'use strict';
/* Minimal, dependency-free HTTP front-end for the frozen ACCEL8 engine.
 *
 *   GET  /health
 *   GET  /v1/models
 *   POST /v1/chat/completions        OpenAI-shaped (see README for the honest limits)
 *   POST /v1/cancel                  detach the caller from the running generation
 *   POST /admin/reset                clear the engine KV history
 *   POST /admin/restart              respawn ACCEL8, optionally with new params
 *   POST /admin/shutdown             stop the engine and exit
 *
 * Binds 127.0.0.1 by default and never emits CORS headers. */

const http = require('http');
const cfg = require('./config');
const { Engine, EngineError } = require('./engine');
const { Session } = require('./session');

const MODEL_ID = 'qwen3-30b-a3b-2507-colibri-q4-accel8';
const MAX_BODY = 4 * 1024 * 1024;

/* ---------------- logging ---------------- */
const LEVELS = { debug: 10, info: 20, error: 30, quiet: 100 };
const threshold = LEVELS[cfg.logLevel] || LEVELS.info;
function log(level, msg) {
  if ((LEVELS[level] || 20) < threshold) return;
  process.stderr.write(`[qwen-server ${new Date().toISOString()}] ${level}: ${msg}\n`);
}

const engine = new Engine(cfg, log);
const session = new Session(engine, cfg, log);

let inFlight = null;   /* {id, startedAt, abort} — one generation at a time */
let seq = 0;

/* ---------------- helpers ---------------- */

function send(res, status, obj, headers) {
  const body = Buffer.from(JSON.stringify(obj, null, 2) + '\n', 'utf8');
  res.writeHead(status, Object.assign({
    'content-type': 'application/json; charset=utf-8',
    'content-length': body.length,
    'cache-control': 'no-store',
  }, headers || {}));
  res.end(body);
}

function sendError(res, status, code, message, extra) {
  send(res, status, { error: Object.assign({ type: 'qwen_local_error', code, message }, extra || {}) });
}

function statusFor(code) {
  switch (code) {
    case 'invalid_request':
    case 'empty_message':
    case 'message_too_long':
    case 'bad_ctx':
    case 'bad_max_new':      return 400;
    case 'context_full':     return 413;
    case 'cancelled':        return 499;
    case 'engine_busy':      return 409;
    case 'engine_down':
    case 'engine_exited':
    case 'binary_missing':
    case 'binary_not_executable':
    case 'model_missing':
    case 'model_incomplete':
    case 'spawn_failed':     return 503;
    case 'timeout':
    case 'load_timeout':     return 504;
    default:                 return 500;
  }
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (c) => {
      size += c.length;
      if (size > MAX_BODY) { reject(new EngineError('invalid_request', 'Request body too large.')); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      if (!raw.trim()) return resolve({});
      try { resolve(JSON.parse(raw)); }
      catch (e) { reject(new EngineError('invalid_request', `Malformed JSON body: ${e.message}`)); }
    });
    req.on('error', reject);
  });
}

/* Cheap defence against DNS-rebinding style access to a localhost service. */
function hostAllowed(req) {
  if (!cfg.isLocalOnly) return true;
  const h = (req.headers.host || '').replace(/:\d+$/, '').replace(/^\[|\]$/g, '');
  return h === '' || h === 'localhost' || h === '127.0.0.1' || h === '::1';
}

function approxTokens(s) { return Math.ceil(s.length / cfg.charsPerToken); }

/* ---------------- handlers ---------------- */

async function handleChat(req, res, body) {
  if (inFlight) {
    return sendError(res, 409, 'engine_busy',
      'ACCEL8 is already generating. It runs one turn at a time; wait or POST /v1/cancel.',
      { busy_for_s: Math.round((Date.now() - inFlight.startedAt) / 1000) });
  }

  const wantStream = body.stream === true;
  const ac = new AbortController();
  const id = `chatcmpl-${Date.now().toString(36)}-${(++seq).toString(36)}`;
  inFlight = { id, startedAt: Date.now(), abort: () => ac.abort() };

  /* The client hanging up is a cancel. ACCEL8 cannot be interrupted, so the
   * engine finishes the turn on its own and the driver drops the reply. */
  const onClose = () => { if (!res.writableEnded) ac.abort(); };
  req.on('aborted', onClose);
  res.on('close', onClose);

  /* Params are baked into the engine process at spawn time; report what we
   * actually used rather than pretending to honour a per-request override. */
  const ignored = [];
  if (body.temperature !== undefined && Number(body.temperature) !== engine.params.temp) ignored.push('temperature');
  if (body.top_p !== undefined && Number(body.top_p) !== engine.params.nucleus) ignored.push('top_p');
  if (body.max_tokens !== undefined && Number(body.max_tokens) !== engine.params.maxNew) ignored.push('max_tokens');

  try {
    const t0 = Date.now();
    const r = await session.complete(body.messages, { signal: ac.signal });
    const wallMs = Date.now() - t0;

    const promptTokens = r.meta ? Math.max(0, approxTokens(JSON.stringify(body.messages))) : 0;
    const completionTokens = r.meta ? r.meta.generated : approxTokens(r.text);
    const payload = {
      id,
      object: 'chat.completion',
      created: Math.floor(Date.now() / 1000),
      model: MODEL_ID,
      choices: [{
        index: 0,
        message: { role: 'assistant', content: r.text },
        finish_reason: r.truncatedByContext ? 'length'
          : (r.meta && r.meta.generated >= engine.params.maxNew) ? 'length' : 'stop',
      }],
      /* prompt_tokens is an estimate: ACCEL8 does not report prompt length. */
      usage: {
        prompt_tokens: promptTokens,
        completion_tokens: completionTokens,
        total_tokens: promptTokens + completionTokens,
        prompt_tokens_estimated: true,
      },
      x_qwen: {
        engine: 'qwen3moe-accel8',
        mode: r.mode,                       /* 'continuation' = KV reuse, 'replay' = reset + flattened history */
        dropped_turns: r.droppedTurns,
        truncated_by_context: r.truncatedByContext,
        wall_ms: wallMs,
        bench: r.meta,                      /* decode_s / tok_per_s / prefill_s / cache hit / RSS, straight from ACCEL8 */
        applied_params: Object.assign({}, engine.params),
        ignored_params: ignored,            /* ACCEL8 reads these at spawn time only — use /admin/restart */
        session: session.info(),
      },
    };

    if (!wantStream) return send(res, 200, payload);

    /* Pseudo-stream: one delta with the whole reply. ACCEL8 buffers its output
     * (single printf after generation), so there is nothing to stream earlier. */
    res.writeHead(200, {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-store',
      connection: 'keep-alive',
    });
    const base = { id, object: 'chat.completion.chunk', created: payload.created, model: MODEL_ID };
    res.write(`data: ${JSON.stringify(Object.assign({}, base, { choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] }))}\n\n`);
    res.write(`data: ${JSON.stringify(Object.assign({}, base, { choices: [{ index: 0, delta: { content: r.text }, finish_reason: null }] }))}\n\n`);
    res.write(`data: ${JSON.stringify(Object.assign({}, base, { choices: [{ index: 0, delta: {}, finish_reason: payload.choices[0].finish_reason }], x_qwen: payload.x_qwen, usage: payload.usage }))}\n\n`);
    res.write('data: [DONE]\n\n');
    res.end();
  } catch (e) {
    const code = e.code || 'internal_error';
    if (code !== 'cancelled') log('error', `chat failed: ${code}: ${e.message}`);
    if (res.writableEnded) return;
    if (res.headersSent) { res.end(); return; }
    sendError(res, statusFor(code), code, e.message,
      code === 'engine_exited' || code === 'engine_down' ? { stderr_tail: engine.stderrTail.slice(-5) } : undefined);
  } finally {
    inFlight = null;
  }
}

async function route(req, res, url) {
  const p = url.pathname.replace(/\/+$/, '') || '/';

  if (req.method === 'GET' && (p === '/health' || p === '/')) {
    return send(res, 200, {
      ok: engine.state === 'ready' || engine.state === 'busy',
      server: 'qwen-local-server',
      version: 1,
      bound: `${cfg.host}:${cfg.port}`,
      model: MODEL_ID,
      busy: !!inFlight,
      busy_for_s: inFlight ? Math.round((Date.now() - inFlight.startedAt) / 1000) : 0,
      engine: engine.health(),
      session: session.info(),
      capabilities: { streaming: false, interruptible: false, concurrent_requests: 1 },
    });
  }

  if (req.method === 'GET' && p === '/v1/models') {
    return send(res, 200, {
      object: 'list',
      data: [{
        id: MODEL_ID, object: 'model', created: 0, owned_by: 'local-colibri',
        x_qwen: { engine: 'qwen3moe-accel8', context_window: engine.params.ctx, max_output_tokens: engine.params.maxNew },
      }],
    });
  }

  if (req.method === 'POST' && p === '/v1/chat/completions') {
    const body = await readBody(req);
    return handleChat(req, res, body);
  }

  if (req.method === 'POST' && p === '/v1/cancel') {
    const detached = engine.cancelCurrent();
    if (inFlight) inFlight.abort();
    return send(res, 200, {
      cancelled: detached,
      note: detached
        ? 'The client was detached. ACCEL8 cannot be interrupted, so it finishes the current reply in the background and the text is discarded. Use POST /admin/restart for a hard stop.'
        : 'Nothing was generating.',
    });
  }

  if (req.method === 'POST' && p === '/admin/reset') {
    if (inFlight) return sendError(res, 409, 'engine_busy', 'Cannot reset while ACCEL8 is generating.');
    await session.reset();
    return send(res, 200, { ok: true, session: session.info() });
  }

  if (req.method === 'POST' && p === '/admin/restart') {
    const body = await readBody(req);
    const next = {};
    if (body.ctx !== undefined) next.ctx = parseInt(body.ctx, 10);
    if (body.max_new !== undefined) next.maxNew = parseInt(body.max_new, 10);
    if (body.temp !== undefined) next.temp = parseFloat(body.temp);
    if (body.nucleus !== undefined) next.nucleus = parseFloat(body.nucleus);
    if (inFlight) inFlight.abort();
    await engine.restart(Object.keys(next).length ? next : undefined);
    session.forget('engine restarted');
    return send(res, 200, { ok: true, engine: engine.health(), note: 'The KV history was dropped.' });
  }

  if (req.method === 'POST' && p === '/admin/shutdown') {
    send(res, 200, { ok: true, note: 'Stopping ACCEL8 and exiting.' });
    setTimeout(() => shutdown('admin request'), 50);
    return;
  }

  return sendError(res, 404, 'not_found', `No route for ${req.method} ${p}`);
}

/* ---------------- server ---------------- */

const server = http.createServer((req, res) => {
  if (!hostAllowed(req)) return sendError(res, 403, 'forbidden', 'This server only answers requests addressed to localhost.');
  let url;
  try { url = new URL(req.url, `http://${req.headers.host || 'localhost'}`); }
  catch { return sendError(res, 400, 'invalid_request', 'Malformed request URL.'); }
  log('debug', `${req.method} ${url.pathname}`);
  route(req, res, url).catch((e) => {
    const code = e && e.code ? e.code : 'internal_error';
    log('error', `${code}: ${e && e.message}`);
    if (!res.headersSent) sendError(res, statusFor(code), code, e && e.message ? e.message : String(e));
    else if (!res.writableEnded) res.end();
  });
});
server.on('clientError', (err, socket) => { try { socket.destroy(); } catch {} });

/* ---------------- start / stop ---------------- */

let shuttingDown = false;
async function shutdown(why) {
  if (shuttingDown) return;
  shuttingDown = true;
  log('info', `shutting down (${why})`);
  try { server.close(); } catch {}
  try { await engine.stop(); } catch (e) { log('error', `engine stop failed: ${e.message}`); }
  process.exit(0);
}
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('uncaughtException', (e) => { log('error', `uncaught: ${e && e.stack}`); shutdown('uncaught exception'); });

async function main() {
  if (!cfg.isLocalOnly) {
    log('error', `WARNING: QWEN_HOST=${cfg.host} exposes this unauthenticated server beyond localhost.`);
  }
  try {
    engine.preflight();
  } catch (e) {
    log('error', e.message);
    process.exit(2);
  }

  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(cfg.port, cfg.host, () => { server.removeListener('error', reject); resolve(); });
  }).catch((e) => {
    log('error', e.code === 'EADDRINUSE'
      ? `Port ${cfg.port} is already in use — a qwen-local-server is probably already running.`
      : `listen failed: ${e.message}`);
    process.exit(e.code === 'EADDRINUSE' ? 3 : 1);
  });

  log('info', `listening on http://${cfg.host}:${cfg.port}`);
  try {
    await engine.start();
    /* stdout line the VS Code extension waits on */
    process.stdout.write(`QWEN_SERVER_READY http://${cfg.host}:${cfg.port}\n`);
  } catch (e) {
    log('error', `engine failed to start: ${e.message}`);
    process.stdout.write(`QWEN_SERVER_ENGINE_FAILED ${e.message.replace(/\s+/g, ' ')}\n`);
  }
}

main().catch((e) => { log('error', e && e.stack); process.exit(1); });
