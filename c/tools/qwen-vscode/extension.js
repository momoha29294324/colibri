'use strict';
/* Qwen Local Chat — VS Code front-end for the frozen qwen3moe-accel8 engine.
 *
 * The extension never talks to the binary directly: it owns the lifecycle of
 * tools/qwen-local-server (spawn / adopt / stop) and speaks its HTTP API.
 *
 * V1 is a chat with editor context. It never writes to the workspace and never
 * runs anything the model proposes. */

const vscode = require('vscode');
const http = require('http');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

/* ---------------------------------------------------------------- http ---- */

function request(cfgHost, cfgPort, method, pathname, body, onAbortHandle) {
  return new Promise((resolve, reject) => {
    const data = body === undefined ? null : Buffer.from(JSON.stringify(body), 'utf8');
    const req = http.request({
      host: cfgHost, port: cfgPort, path: pathname, method,
      headers: Object.assign({ accept: 'application/json' },
        data ? { 'content-type': 'application/json', 'content-length': data.length } : {}),
    }, (res) => {
      let out = '';
      res.setEncoding('utf8');
      res.on('data', (c) => { out += c; });
      res.on('end', () => {
        let json = null;
        try { json = JSON.parse(out); } catch { /* keep raw */ }
        resolve({ status: res.statusCode, json, raw: out });
      });
    });
    req.on('error', reject);
    if (onAbortHandle) onAbortHandle(() => req.destroy(new Error('aborted-by-user')));
    if (data) req.write(data);
    req.end();
  });
}

/* --------------------------------------------------------------- server ---- */

class ServerHandle {
  constructor(output) {
    this.output = output;
    this.proc = null;      /* set only when WE spawned it */
    this.adopted = false;  /* true when we found one already listening */
  }

  /* The server lives beside the extension when installed from a VSIX (bundled
   * by package.sh) and one directory up in the repo layout. */
  static resolveServerScript(configured) {
    if (configured) return configured;
    const candidates = [
      path.resolve(__dirname, 'server', 'server.js'),
      path.resolve(__dirname, '..', 'qwen-local-server', 'server.js'),
    ];
    return candidates.find((p) => fs.existsSync(p)) || candidates[candidates.length - 1];
  }

  cfg() {
    const c = vscode.workspace.getConfiguration('qwenLocal');
    const script = ServerHandle.resolveServerScript(c.get('serverScript'));
    return {
      script,
      host: c.get('host') || '127.0.0.1',
      port: c.get('port') || 8737,
      binaryPath: c.get('binaryPath') || '',
      modelPath: c.get('modelPath') || '',
      ctx: c.get('ctx'), maxNew: c.get('maxNew'),
      temperature: c.get('temperature'), nucleus: c.get('nucleus'),
      cache: c.get('cache'), bits: c.get('bits'),
      systemPrompt: c.get('systemPrompt') || '',
      nodePath: c.get('nodePath') || '',
      autoStart: c.get('autoStartServer'),
    };
  }

  async health() {
    const c = this.cfg();
    try {
      const r = await request(c.host, c.port, 'GET', '/health');
      return r.status === 200 ? r.json : null;
    } catch { return null; }
  }

  isRunning() { return !!this.proc || this.adopted; }

  /* Never duplicates: an already-listening server is adopted. */
  async start(progress) {
    const c = this.cfg();
    const existing = await this.health();
    if (existing) {
      this.adopted = !this.proc;
      this.output.appendLine(`[extension] adopted an existing server on ${c.host}:${c.port}`);
      return existing;
    }
    if (this.proc) return this.health();

    if (!fs.existsSync(c.script)) {
      throw new Error(`Server script not found: ${c.script}\nSet "qwenLocal.serverScript" in your settings.`);
    }

    const env = Object.assign({}, process.env, {
      ELECTRON_RUN_AS_NODE: '1',
      QWEN_HOST: c.host,
      QWEN_PORT: String(c.port),
      QWEN_CTX: String(c.ctx),
      QWEN_MAX_NEW: String(c.maxNew),
      QWEN_TEMP: String(c.temperature),
      QWEN_NUCLEUS: String(c.nucleus),
      QWEN_CACHE: String(c.cache),
      QWEN_BITS: String(c.bits),
    });
    if (c.binaryPath) env.QWEN_BIN = c.binaryPath;
    if (c.modelPath) env.QWEN_SNAP = c.modelPath;

    const exe = c.nodePath || process.execPath;
    this.output.appendLine(`[extension] spawning ${exe} ${c.script}`);
    const proc = spawn(exe, [c.script], { env, cwd: path.dirname(c.script), stdio: ['ignore', 'pipe', 'pipe'] });
    this.proc = proc;
    this.adopted = false;

    let ready = false, failure = null;
    proc.stdout.setEncoding('utf8');
    proc.stdout.on('data', (d) => {
      this.output.append(d);
      if (d.includes('QWEN_SERVER_READY')) ready = true;
      if (d.includes('QWEN_SERVER_ENGINE_FAILED')) failure = d.split('QWEN_SERVER_ENGINE_FAILED')[1].trim();
    });
    proc.stderr.setEncoding('utf8');
    proc.stderr.on('data', (d) => this.output.append(d));
    proc.on('exit', (code) => {
      this.output.appendLine(`[extension] server exited (code=${code})`);
      if (this.proc === proc) this.proc = null;
      if (code === 2) failure = failure || 'ACCEL8 binary or model snapshot not found — check qwenLocal.binaryPath / qwenLocal.modelPath.';
      if (!ready && !failure) failure = `server exited with code ${code}`;
    });

    const t0 = Date.now();
    while (!ready && !failure && this.proc && Date.now() - t0 < 300000) {
      if (progress) progress.report({ message: `loading the model… ${Math.round((Date.now() - t0) / 1000)}s` });
      await new Promise((r) => setTimeout(r, 300));
    }
    if (failure) throw new Error(failure);
    if (!ready) throw new Error('The server did not become ready within 300 s. See "Qwen Local: Show Server Log".');
    return this.health();
  }

  async stop() {
    const c = this.cfg();
    if (this.adopted && !this.proc) {
      try { await request(c.host, c.port, 'POST', '/admin/shutdown', {}); } catch { /* already gone */ }
      this.adopted = false;
      return;
    }
    const proc = this.proc;
    if (!proc) return;
    this.proc = null;
    try { await request(c.host, c.port, 'POST', '/admin/shutdown', {}); } catch { /* fall through to signals */ }
    await new Promise((resolve) => {
      let done = false;
      const finish = () => { if (!done) { done = true; resolve(); } };
      proc.once('exit', finish);
      setTimeout(() => { try { proc.kill('SIGTERM'); } catch {} }, 4000);
      setTimeout(() => { try { proc.kill('SIGKILL'); } catch {} }, 8000);
      setTimeout(finish, 10000);
    });
  }
}

/* ------------------------------------------------------------ chat state --- */

class ChatState {
  constructor() { this.messages = []; }
  clear() { this.messages = []; }
  pushUser(text) { this.messages.push({ role: 'user', content: text }); }
  pushAssistant(text) { this.messages.push({ role: 'assistant', content: text }); }
  dropLastUser() {
    const last = this.messages[this.messages.length - 1];
    if (last && last.role === 'user') this.messages.pop();
  }
}

/* -------------------------------------------------------- webview provider -- */

function nonce() {
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
  let s = '';
  for (let i = 0; i < 32; i++) s += chars[Math.floor(Math.random() * chars.length)];
  return s;
}

class ChatViewProvider {
  constructor(ctx, server, state, output) {
    this.ctx = ctx;
    this.server = server;
    this.state = state;
    this.output = output;
    this.view = null;
    this.busy = false;
    this.abort = null;
    this.autoStarted = false;
  }

  resolveWebviewView(webviewView) {
    this.view = webviewView;
    const w = webviewView.webview;
    w.options = {
      enableScripts: true,
      localResourceRoots: [vscode.Uri.joinPath(this.ctx.extensionUri, 'media')],
    };
    w.html = this.html(w);

    w.onDidReceiveMessage(async (msg) => {
      switch (msg.type) {
        case 'ready':
          this.post({ type: 'history', messages: this.state.messages.map((m) => ({ role: m.role, content: m.content })) });
          this.post({ type: 'busy', busy: this.busy });
          this.refreshStatus();
          if (this.server.cfg().autoStart && !this.autoStarted && !this.server.isRunning()) {
            this.autoStarted = true;
            vscode.commands.executeCommand('qwenLocal.startServer');
          }
          break;
        case 'send': await this.send(msg.text); break;
        case 'stop': await this.stopGeneration(); break;
        case 'clear': await this.clear(); break;
        case 'refresh': this.refreshStatus(); break;
        case 'startServer': vscode.commands.executeCommand('qwenLocal.startServer'); break;
        case 'copy':
          await vscode.env.clipboard.writeText(msg.text);
          vscode.window.setStatusBarMessage('Qwen: copied to clipboard', 2000);
          break;
      }
    });

    webviewView.onDidChangeVisibility(() => { if (webviewView.visible) this.refreshStatus(); });
  }

  post(m) { if (this.view) this.view.webview.postMessage(m); }

  async reveal() {
    await vscode.commands.executeCommand('qwenLocal.chatView.focus');
  }

  /* Status is pulled on demand — never on a timer. */
  async refreshStatus() {
    const h = await this.server.health();
    const c = this.server.cfg();
    this.post({
      type: 'status',
      running: !!h,
      endpoint: `${c.host}:${c.port}`,
      engine: h ? h.engine.state : null,
      ctx: h ? h.engine.params.ctx : c.ctx,
      maxNew: h ? h.engine.params.maxNew : c.maxNew,
      temp: h ? h.engine.params.temp : c.temperature,
      turns: h ? h.session.turns_in_context : 0,
    });
  }

  async clear() {
    if (this.busy) { this.post({ type: 'error', message: 'Wait for the current generation to finish, or press Stop.' }); return; }
    this.state.clear();
    const c = this.server.cfg();
    try { await request(c.host, c.port, 'POST', '/admin/reset', {}); } catch { /* server may be down; local state is cleared anyway */ }
    this.post({ type: 'history', messages: [] });
    await this.refreshStatus();
  }

  async stopGeneration() {
    if (!this.busy) return;
    const c = this.server.cfg();
    if (this.abort) this.abort();
    try { await request(c.host, c.port, 'POST', '/v1/cancel', {}); } catch { /* nothing in flight */ }
    this.post({
      type: 'notice',
      message: 'Stopped. ACCEL8 cannot be interrupted mid-reply, so it finishes this one in the background and the text is discarded — the engine is free again a few seconds later. "Restart Engine" is the hard stop.',
    });
  }

  /* One turn. Sends the full history so the server can reuse the engine KV. */
  async send(text) {
    if (!text || !text.trim()) return;
    if (this.busy) { this.post({ type: 'error', message: 'ACCEL8 runs one turn at a time — it is still generating.' }); return; }

    const c = this.server.cfg();
    if (!(await this.server.health())) {
      this.post({ type: 'error', message: 'The local server is not running. Run "Qwen Local: Start Server".' });
      return;
    }

    this.state.pushUser(text);
    this.post({ type: 'history', messages: this.state.messages.map((m) => ({ role: m.role, content: m.content })) });
    this.busy = true;
    this.post({ type: 'busy', busy: true });

    const messages = [];
    if (c.systemPrompt.trim()) messages.push({ role: 'system', content: c.systemPrompt });
    messages.push(...this.state.messages);

    const t0 = Date.now();
    try {
      const r = await request(c.host, c.port, 'POST', '/v1/chat/completions',
        { model: 'qwen', messages }, (cancel) => { this.abort = cancel; });
      if (r.status === 200 && r.json && r.json.choices) {
        const reply = r.json.choices[0].message.content;
        this.state.pushAssistant(reply);
        this.post({ type: 'history', messages: this.state.messages.map((m) => ({ role: m.role, content: m.content })) });
        const b = r.json.x_qwen && r.json.x_qwen.bench;
        this.post({
          type: 'meta',
          text: b
            ? `${b.generated} tok · ${b.tok_per_s.toFixed(2)} tok/s · prefill ${b.prefill_s.toFixed(2)}s · expert cache ${b.expert_cache_hit_pct.toFixed(0)}% · ${((Date.now() - t0) / 1000).toFixed(1)}s wall`
            : `${((Date.now() - t0) / 1000).toFixed(1)}s wall`,
        });
        if (r.json.x_qwen && r.json.x_qwen.dropped_turns) {
          this.post({ type: 'notice', message: `${r.json.x_qwen.dropped_turns} older turn(s) were dropped to fit the ${r.json.x_qwen.applied_params.ctx}-token context.` });
        }
      } else {
        this.state.dropLastUser();
        this.post({ type: 'history', messages: this.state.messages.map((m) => ({ role: m.role, content: m.content })) });
        const err = (r.json && r.json.error) || {};
        this.post({ type: 'error', message: err.message || `Server returned HTTP ${r.status}.`, code: err.code });
      }
    } catch (e) {
      this.state.dropLastUser();
      this.post({ type: 'history', messages: this.state.messages.map((m) => ({ role: m.role, content: m.content })) });
      if (/aborted-by-user/.test(String(e && e.message))) this.post({ type: 'notice', message: 'Request cancelled.' });
      else this.post({ type: 'error', message: `Could not reach the server: ${e && e.message}` });
    } finally {
      this.busy = false;
      this.abort = null;
      await this.refreshStatus();
      this.post({ type: 'busy', busy: false });
    }
  }

  html(webview) {
    const n = nonce();
    const css = webview.asWebviewUri(vscode.Uri.joinPath(this.ctx.extensionUri, 'media', 'chat.css'));
    const js = webview.asWebviewUri(vscode.Uri.joinPath(this.ctx.extensionUri, 'media', 'chat.js'));
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src ${webview.cspSource}; script-src 'nonce-${n}'; font-src ${webview.cspSource};">
<link href="${css}" rel="stylesheet">
<title>Qwen Local Chat</title>
</head>
<body>
  <header id="status" class="status">
    <span id="dot" class="dot off"></span>
    <span id="statusText">checking…</span>
    <button id="startBtn" class="link" hidden>start server</button>
  </header>

  <main id="log" class="log" aria-live="polite"></main>

  <div id="notice" class="notice" hidden></div>

  <footer class="composer">
    <textarea id="input" rows="3" placeholder="Ask Qwen…  (Enter to send, Shift+Enter for a new line)"></textarea>
    <div class="actions">
      <button id="send" class="primary">Send</button>
      <button id="stop" disabled>Stop</button>
      <button id="clear">Clear</button>
      <span id="spinner" class="spinner" hidden><span class="pulse"></span>Qwen is generating…</span>
      <span id="meta" class="meta"></span>
    </div>
  </footer>

  <script nonce="${n}" src="${js}"></script>
</body>
</html>`;
  }
}

/* ------------------------------------------------------ editor context ------ */

const PRESETS = [
  { label: 'Explain', detail: 'Explain what this code does', prompt: 'Explain what this code does.' },
  { label: 'Fix', detail: 'Find and fix bugs', prompt: 'Find any bug in this code and give a corrected version.' },
  { label: 'Refactor', detail: 'Propose a cleaner version', prompt: 'Refactor this code for clarity. Show the result.' },
  { label: 'Tests', detail: 'Propose tests', prompt: 'Write tests for this code.' },
  { label: 'Document', detail: 'Write comments/docstrings', prompt: 'Add concise documentation comments to this code.' },
  { label: 'Custom…', detail: 'Type your own question', prompt: null },
];

async function pickPrompt() {
  const pick = await vscode.window.showQuickPick(
    PRESETS.map((p) => ({ label: p.label, detail: p.detail, p })),
    { placeHolder: 'What should Qwen do with this code?' });
  if (!pick) return null;
  if (pick.p.prompt) return pick.p.prompt;
  const custom = await vscode.window.showInputBox({ prompt: 'Ask Qwen about this code', placeHolder: 'e.g. why does this leak memory?' });
  return custom && custom.trim() ? custom.trim() : null;
}

function relPath(doc) {
  const ws = vscode.workspace.getWorkspaceFolder(doc.uri);
  return ws ? path.relative(ws.uri.fsPath, doc.uri.fsPath) : path.basename(doc.uri.fsPath);
}

function buildCodeMessage(question, doc, text, range) {
  const lang = doc.languageId || '';
  const where = range
    ? `\`${relPath(doc)}\` lines ${range.start.line + 1}-${range.end.line + 1}`
    : `\`${relPath(doc)}\` (whole file, ${doc.lineCount} lines)`;
  return `${question}\n\nFile: ${where}\nLanguage: ${lang || 'plain text'}\n\n\`\`\`${lang}\n${text}\n\`\`\``;
}

/* The server enforces the same limit; checking here gives a better message. */
const MAX_PAYLOAD_BYTES = 7600;
function tooBig(message) {
  const n = Buffer.byteLength(message, 'utf8');
  return n > MAX_PAYLOAD_BYTES ? n : 0;
}

/* ------------------------------------------------------------ activate ----- */

function activate(context) {
  const output = vscode.window.createOutputChannel('Qwen Local');
  const server = new ServerHandle(output);
  const state = new ChatState();
  const provider = new ChatViewProvider(context, server, state, output);

  context.subscriptions.push(
    output,
    vscode.window.registerWebviewViewProvider('qwenLocal.chatView', provider,
      { webviewOptions: { retainContextWhenHidden: true } }),
  );

  const reg = (id, fn) => context.subscriptions.push(vscode.commands.registerCommand(id, fn));

  reg('qwenLocal.startServer', async () => {
    if (await server.health()) {
      server.adopted = server.adopted || !server.proc;
      vscode.window.setStatusBarMessage('Qwen: server already running', 3000);
      await provider.refreshStatus();
      return;
    }
    await vscode.window.withProgress(
      { location: vscode.ProgressLocation.Notification, title: 'Qwen Local: starting ACCEL8' },
      async (progress) => {
        try {
          await server.start(progress);
          vscode.window.setStatusBarMessage('Qwen: engine ready', 4000);
        } catch (e) {
          const msg = e && e.message ? e.message : String(e);
          const choice = await vscode.window.showErrorMessage(`Qwen Local: ${msg}`, 'Show Log');
          if (choice === 'Show Log') output.show(true);
        }
        await provider.refreshStatus();
      });
  });

  reg('qwenLocal.stopServer', async () => {
    if (!(await server.health())) { vscode.window.setStatusBarMessage('Qwen: server is not running', 3000); await provider.refreshStatus(); return; }
    await vscode.window.withProgress(
      { location: vscode.ProgressLocation.Notification, title: 'Qwen Local: stopping the server' },
      async () => { await server.stop(); });
    await provider.refreshStatus();
    vscode.window.setStatusBarMessage('Qwen: server stopped', 3000);
  });

  reg('qwenLocal.restartEngine', async () => {
    const c = server.cfg();
    if (!(await server.health())) { vscode.window.showWarningMessage('Qwen Local: the server is not running.'); return; }
    await vscode.window.withProgress(
      { location: vscode.ProgressLocation.Notification, title: 'Qwen Local: restarting ACCEL8 (context will be cleared)' },
      async () => {
        try {
          if (provider.abort) provider.abort();
          await request(c.host, c.port, 'POST', '/admin/restart',
            { ctx: c.ctx, max_new: c.maxNew, temp: c.temperature, nucleus: c.nucleus });
          state.clear();
          provider.post({ type: 'history', messages: [] });
          provider.post({ type: 'notice', message: 'Engine restarted; the conversation context was cleared.' });
        } catch (e) {
          vscode.window.showErrorMessage(`Qwen Local: restart failed — ${e && e.message}`);
        }
        await provider.refreshStatus();
      });
  });

  reg('qwenLocal.openChat', () => provider.reveal());
  reg('qwenLocal.clearChat', () => provider.clear());
  reg('qwenLocal.stopGeneration', () => provider.stopGeneration());
  reg('qwenLocal.showServerLog', () => output.show(true));

  reg('qwenLocal.askAboutSelection', async () => {
    const ed = vscode.window.activeTextEditor;
    if (!ed) { vscode.window.showWarningMessage('Qwen Local: no active editor.'); return; }
    const sel = ed.selection;
    if (sel.isEmpty) { vscode.window.showWarningMessage('Qwen Local: nothing is selected.'); return; }
    const question = await pickPrompt();
    if (!question) return;
    const message = buildCodeMessage(question, ed.document, ed.document.getText(sel), sel);
    const n = tooBig(message);
    if (n) { vscode.window.showWarningMessage(`Qwen Local: that selection is ${n} bytes; ACCEL8 reads at most ${MAX_PAYLOAD_BYTES} per turn. Select a smaller region.`); return; }
    await provider.reveal();
    provider.send(message);
  });

  reg('qwenLocal.askAboutActiveFile', async () => {
    const ed = vscode.window.activeTextEditor;
    if (!ed) { vscode.window.showWarningMessage('Qwen Local: no active editor.'); return; }
    const question = await pickPrompt();
    if (!question) return;
    const message = buildCodeMessage(question, ed.document, ed.document.getText(), null);
    const n = tooBig(message);
    if (n) {
      vscode.window.showWarningMessage(`Qwen Local: this file is ${n} bytes; ACCEL8 reads at most ${MAX_PAYLOAD_BYTES} per turn (CTX is ${server.cfg().ctx} tokens). Use "Ask About Selection" instead.`);
      return;
    }
    await provider.reveal();
    provider.send(message);
  });

  context.subscriptions.push({ dispose: () => { server.stop().catch(() => {}); } });
}

function deactivate() { /* the disposable registered in activate() stops the server */ }

module.exports = { activate, deactivate };
