'use strict';
/* Headless end-to-end test of the extension itself.
 *
 * The `vscode` module is stubbed, but nothing else is: the extension really
 * spawns tools/qwen-local-server, which really spawns qwen3moe-accel8, which
 * really answers. This exercises the exact code path used by the
 * "Ask About Selection" command, including the payload the model receives.
 *
 *   node test/headless.js
 */

const Module = require('module');
const path = require('path');
const { execSync } = require('child_process');

let passed = 0, failed = 0;
function check(name, ok, detail) {
  if (ok) { passed++; console.log(`  PASS  ${name}`); }
  else { failed++; console.log(`  FAIL  ${name}${detail ? `\n        ${detail}` : ''}`); }
}

/* ---------------- vscode stub ---------------- */

const posted = [];            /* messages the extension pushed to the webview */
const notifications = [];
const commands = new Map();
let quickPickAnswer = 'Explain';
let activeEditor = null;

const settings = {
  serverScript: path.resolve(__dirname, '..', '..', 'qwen-local-server', 'server.js'),
  binaryPath: '', modelPath: '',
  host: '127.0.0.1', port: parseInt(process.env.QWEN_PORT || '8741', 10),
  ctx: 2048, maxNew: parseInt(process.env.QWEN_MAX_NEW || '96', 10),
  temperature: 0.6, nucleus: 0.95, cache: 10, bits: 4,
  systemPrompt: 'You are a terse local coding assistant. Answer in at most two sentences.',
  autoStartServer: false,
  nodePath: process.execPath,          /* plain node here; in VS Code this is Electron-as-node */
};

const vscodeStub = {
  Uri: {
    joinPath: (base, ...parts) => ({ fsPath: path.join(base.fsPath, ...parts), toString: () => path.join(base.fsPath, ...parts) }),
    file: (p) => ({ fsPath: p, toString: () => p }),
  },
  ProgressLocation: { Notification: 15 },
  EventEmitter: class { constructor() { this.event = () => ({ dispose() {} }); } fire() {} },
  window: {
    createOutputChannel: () => ({
      lines: [],
      append(s) { if (process.env.VERBOSE) process.stdout.write(`  [srv] ${s}`); },
      appendLine(s) { if (process.env.VERBOSE) console.log(`  [srv] ${s}`); },
      show() {}, dispose() {},
    }),
    registerWebviewViewProvider: (id, provider) => { vscodeStub._provider = provider; return { dispose() {} }; },
    showQuickPick: async (items) => items.find((i) => i.label === quickPickAnswer) || null,
    showInputBox: async () => 'custom question',
    showWarningMessage: async (m) => { notifications.push(['warn', m]); return undefined; },
    showErrorMessage: async (m) => { notifications.push(['error', m]); return undefined; },
    showInformationMessage: async (m) => { notifications.push(['info', m]); return undefined; },
    setStatusBarMessage: (m) => { notifications.push(['status', m]); return { dispose() {} }; },
    withProgress: async (_opts, fn) => fn({ report() {} }),
    get activeTextEditor() { return activeEditor; },
  },
  workspace: {
    getConfiguration: () => ({ get: (k) => settings[k] }),
    getWorkspaceFolder: () => ({ uri: { fsPath: path.resolve(__dirname, '..', '..', '..') } }),
  },
  commands: {
    registerCommand: (id, fn) => { commands.set(id, fn); return { dispose() {} }; },
    executeCommand: async (id, ...a) => (commands.has(id) ? commands.get(id)(...a) : undefined),
  },
  env: { clipboard: { writeText: async () => {} } },
};

const origLoad = Module._load;
Module._load = function (request, parent, isMain) {
  if (request === 'vscode') return vscodeStub;
  return origLoad.call(this, request, parent, isMain);
};

/* ---------------- fake webview ---------------- */

const fakeWebview = {
  cspSource: 'vscode-resource:',
  options: {},
  html: '',
  asWebviewUri: (u) => ({ toString: () => `vscode-resource://${u.fsPath}` }),
  postMessage: (m) => { posted.push(m); return true; },
  onDidReceiveMessage: (fn) => { fakeWebview._onMsg = fn; return { dispose() {} }; },
};
const fakeView = {
  webview: fakeWebview,
  visible: true,
  onDidChangeVisibility: () => ({ dispose() {} }),
};

function lastOfType(t) { for (let i = posted.length - 1; i >= 0; i--) if (posted[i].type === t) return posted[i]; return null; }
async function waitForIdle(timeoutMs) {
  const t0 = Date.now();
  /* busy goes true then false around a turn */
  while (Date.now() - t0 < (timeoutMs || 600000)) {
    const b = lastOfType('busy');
    if (b && b.busy === false && posted.some((m) => m.type === 'busy' && m.busy === true)) return true;
    await new Promise((r) => setTimeout(r, 200));
  }
  return false;
}

/* ---------------- run ---------------- */

(async () => {
  console.log('== qwen-vscode headless E2E (stubbed vscode, real server, real ACCEL8) ==\n');

  const ext = require(path.resolve(__dirname, '..', 'extension.js'));
  const subscriptions = [];
  ext.activate({ subscriptions, extensionUri: vscodeStub.Uri.file(path.resolve(__dirname, '..')) });

  check('activate() registers the webview provider', !!vscodeStub._provider);
  for (const id of ['qwenLocal.startServer', 'qwenLocal.stopServer', 'qwenLocal.openChat',
    'qwenLocal.askAboutSelection', 'qwenLocal.askAboutActiveFile', 'qwenLocal.clearChat',
    'qwenLocal.stopGeneration', 'qwenLocal.restartEngine']) {
    check(`command registered: ${id}`, commands.has(id));
  }

  const provider = vscodeStub._provider;
  provider.resolveWebviewView(fakeView);
  check('the webview HTML declares a strict CSP with a nonce',
    /Content-Security-Policy/.test(fakeWebview.html) && /script-src 'nonce-/.test(fakeWebview.html)
      && /default-src 'none'/.test(fakeWebview.html));

  /* ---- start server (really spawns ACCEL8) ---- */
  console.log('\n  -- start server --');
  await commands.get('qwenLocal.startServer')();
  const st = lastOfType('status');
  check('start server: engine reports ready', !!st && st.running && st.engine === 'ready',
    JSON.stringify(st) + ' ' + JSON.stringify(notifications.slice(-2)));
  if (!st || !st.running) {
    console.log('\n  aborting: the engine never came up.');
    await commands.get('qwenLocal.stopServer')();
    process.exit(1);
  }

  /* ---- start again: must adopt, not duplicate ---- */
  const before = execSync('pgrep -f qwen3moe-accel8 | wc -l', { encoding: 'utf8' }).trim();
  await commands.get('qwenLocal.startServer')();
  const after = execSync('pgrep -f qwen3moe-accel8 | wc -l', { encoding: 'utf8' }).trim();
  check('calling Start Server twice does not duplicate the engine', before === after, `${before} -> ${after}`);

  /* ---- Ask About Selection ---- */
  console.log('\n  -- Ask About Selection --');
  const doc = {
    languageId: 'c',
    lineCount: 40,
    uri: { fsPath: path.resolve(__dirname, '..', '..', '..', 'src', 'ring.c') },
    getText: (range) => (range ? [
      'int ring_push(Ring *r, int v) {',
      '    if (r->count == r->cap) return -1;',
      '    r->buf[(r->head + r->count) % r->cap] = v;',
      '    r->count++;',
      '    return 0;',
      '}',
    ].join('\n') : '/* whole file */'),
  };
  activeEditor = {
    document: doc,
    selection: { isEmpty: false, start: { line: 11 }, end: { line: 16 } },
  };
  posted.length = 0;
  quickPickAnswer = 'Explain';
  /* the command hands the turn off to the provider and returns immediately */
  await commands.get('qwenLocal.askAboutSelection')();
  const idle = await waitForIdle();
  check('the turn ran to completion (spinner shown, then cleared)',
    idle && posted.some((m) => m.type === 'busy' && m.busy === true));

  const sentHistory = posted.find((m) => m.type === 'history' && m.messages.length === 1);
  const sentText = sentHistory && sentHistory.messages[0].content;
  check('the selection payload carries the question, path, language and fenced code',
    !!sentText
    && /Explain what this code does\./.test(sentText)
    && /lines 12-17/.test(sentText)
    && /Language: c/.test(sentText)
    && /```c\n[\s\S]*ring_push[\s\S]*```/.test(sentText),
    JSON.stringify(sentText));
  console.log('        payload sent to ACCEL8:\n' + String(sentText).split('\n').map((l) => `          | ${l}`).join('\n'));
  const hist = lastOfType('history');
  const reply = hist && hist.messages.length === 2 ? hist.messages[1].content : null;
  check('an assistant reply about the selected code came back',
    !!reply && /ring|buffer|circular|push|queue/i.test(reply), JSON.stringify(reply || '').slice(0, 300));
  console.log(`        qwen: ${JSON.stringify((reply || '').slice(0, 240))}`);
  const meta = lastOfType('meta');
  check('ACCEL8 bench metadata reaches the UI', !!meta && /tok\/s/.test(meta.text), meta && meta.text);
  console.log(`        meta: ${meta && meta.text}`);

  /* ---- multi-turn from the webview input ---- */
  console.log('\n  -- follow-up turn from the chat box --');
  posted.length = 0;
  await fakeWebview._onMsg({ type: 'send', text: 'In one word: what data structure is that?' });
  const h2 = lastOfType('history');
  check('the follow-up keeps the whole conversation in the view',
    !!h2 && h2.messages.length === 4, h2 && String(h2.messages.length));
  console.log(`        qwen: ${JSON.stringify(((h2 && h2.messages[3] && h2.messages[3].content) || '').slice(0, 200))}`);

  /* ---- oversized selection is refused before hitting the engine ---- */
  posted.length = 0;
  notifications.length = 0;
  activeEditor = {
    document: Object.assign({}, doc, { getText: () => 'x'.repeat(20000) }),
    selection: { isEmpty: false, start: { line: 0 }, end: { line: 400 } },
  };
  await commands.get('qwenLocal.askAboutSelection')();
  check('an oversized selection is refused with a clear warning',
    notifications.some(([k, m]) => k === 'warn' && /at most/.test(m)) && !posted.some((m) => m.type === 'busy' && m.busy),
    JSON.stringify(notifications));

  /* ---- clear ---- */
  posted.length = 0;
  await commands.get('qwenLocal.clearChat')();
  const cleared = lastOfType('history');
  check('Clear Chat empties the view and resets the engine context',
    !!cleared && cleared.messages.length === 0 && (lastOfType('status') || {}).turns === 0,
    JSON.stringify(lastOfType('status')));

  /* ---- stop server / no zombies ---- */
  console.log('\n  -- stop server --');
  await commands.get('qwenLocal.stopServer')();
  await new Promise((r) => setTimeout(r, 1500));
  const stopped = lastOfType('status');
  check('Stop Server reports the server down', !!stopped && stopped.running === false, JSON.stringify(stopped));
  const strays = execSync('pgrep -f qwen3moe-accel8 || true', { encoding: 'utf8' }).trim();
  check('no qwen3moe-accel8 process is left behind', strays === '', strays);

  console.log(`\n== ${passed} passed, ${failed} failed ==`);
  process.exit(failed ? 1 : 0);
})().catch(async (e) => {
  console.error('headless harness crashed:', e);
  try { execSync('pkill -f qwen3moe-accel8 || true'); } catch {}
  process.exit(1);
});
