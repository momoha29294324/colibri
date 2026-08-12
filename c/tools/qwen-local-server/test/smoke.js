'use strict';
/* End-to-end smoke test: boots the real server against the real ACCEL8 binary
 * and the real model, then exercises every route. No mocks.
 *
 *   node test/smoke.js            (uses QWEN_* env, defaults to a small MAX_NEW)
 */

const { spawn, execSync } = require('child_process');
const path = require('path');
const http = require('http');

const HOST = process.env.QWEN_HOST || '127.0.0.1';
const PORT = parseInt(process.env.QWEN_PORT || '8739', 10);
const SERVER = path.resolve(__dirname, '..', 'server.js');

let passed = 0, failed = 0;
function check(name, ok, detail) {
  if (ok) { passed++; console.log(`  PASS  ${name}`); }
  else { failed++; console.log(`  FAIL  ${name}${detail ? `\n        ${detail}` : ''}`); }
}

function req(method, pathname, body, timeoutMs) {
  return new Promise((resolve, reject) => {
    const data = body === undefined ? null : Buffer.from(JSON.stringify(body));
    const r = http.request({
      host: HOST, port: PORT, path: pathname, method,
      headers: Object.assign({ accept: 'application/json' },
        data ? { 'content-type': 'application/json', 'content-length': data.length } : {}),
      timeout: timeoutMs || 900000,
    }, (res) => {
      let out = '';
      res.setEncoding('utf8');
      res.on('data', (c) => { out += c; });
      res.on('end', () => {
        let json = null;
        try { json = JSON.parse(out); } catch { /* non-json (SSE) */ }
        resolve({ status: res.statusCode, json, raw: out });
      });
    });
    r.on('timeout', () => { r.destroy(new Error('client timeout')); });
    r.on('error', reject);
    if (data) r.write(data);
    r.end();
  });
}

function ask(messages) {
  return req('POST', '/v1/chat/completions', { model: 'qwen', messages });
}

(async () => {
  console.log('== qwen-local-server E2E smoke (real ACCEL8) ==\n');

  const env = Object.assign({}, process.env, {
    QWEN_PORT: String(PORT),
    QWEN_HOST: HOST,
    QWEN_MAX_NEW: process.env.QWEN_MAX_NEW || '96',
    QWEN_CTX: process.env.QWEN_CTX || '2048',
    QWEN_LOG: process.env.QWEN_LOG || 'info',
  });

  const srv = spawn(process.execPath, [SERVER], { env, stdio: ['ignore', 'pipe', 'pipe'] });
  const enginePid = { value: null };
  let ready = false, engineFailed = null;
  srv.stdout.setEncoding('utf8');
  srv.stdout.on('data', (d) => {
    process.stdout.write(`  [server] ${d}`);
    if (d.includes('QWEN_SERVER_READY')) ready = true;
    if (d.includes('QWEN_SERVER_ENGINE_FAILED')) engineFailed = d;
  });
  srv.stderr.setEncoding('utf8');
  srv.stderr.on('data', (d) => { if (process.env.VERBOSE) process.stderr.write(`  [server] ${d}`); });

  const t0 = Date.now();
  while (!ready && !engineFailed && Date.now() - t0 < 300000) await new Promise((r) => setTimeout(r, 200));
  check('server starts and reports the engine ready', ready, engineFailed || 'timed out waiting for QWEN_SERVER_READY');
  if (!ready) { srv.kill('SIGKILL'); process.exit(1); }

  /* ---- /health ---- */
  let h = await req('GET', '/health');
  check('GET /health -> 200 ok', h.status === 200 && h.json && h.json.ok === true, JSON.stringify(h.json));
  check('/health reports the ACCEL8 binary and snapshot',
    !!(h.json && /qwen3moe-accel8$/.test(h.json.engine.binary) && h.json.engine.snapshot),
    JSON.stringify(h.json && h.json.engine));
  check('/health engine state is ready', h.json && h.json.engine.state === 'ready', h.json && h.json.engine.state);
  enginePid.value = h.json && h.json.engine.pid;
  check('engine pid is exposed', Number.isInteger(enginePid.value), String(enginePid.value));

  /* ---- /v1/models ---- */
  const m = await req('GET', '/v1/models');
  check('GET /v1/models -> 200 with one model',
    m.status === 200 && m.json && m.json.data && m.json.data.length === 1, JSON.stringify(m.json));

  /* ---- 404 ---- */
  const nf = await req('GET', '/nope');
  check('unknown route -> 404', nf.status === 404, String(nf.status));

  /* ---- bad request ---- */
  const bad = await req('POST', '/v1/chat/completions', { messages: [{ role: 'assistant', content: 'hi' }] });
  check('messages not ending in a user turn -> 400',
    bad.status === 400 && bad.json.error.code === 'invalid_request', JSON.stringify(bad.json));

  /* ---- turn 1 ---- */
  console.log('\n  -- turn 1 (reaches ACCEL8) --');
  const r1 = await ask([
    { role: 'system', content: 'You are a terse assistant. Answer in one short sentence.' },
    { role: 'user', content: 'My favourite colour is teal. Acknowledge in one short sentence.' },
  ]);
  const a1 = r1.json && r1.json.choices && r1.json.choices[0].message.content;
  check('turn 1 -> 200 with assistant content', r1.status === 200 && !!a1, JSON.stringify(r1.json).slice(0, 400));
  check('turn 1 carries ACCEL8 bench metadata (proof it hit the engine)',
    !!(r1.json && r1.json.x_qwen && r1.json.x_qwen.bench && r1.json.x_qwen.bench.tok_per_s > 0),
    JSON.stringify(r1.json && r1.json.x_qwen && r1.json.x_qwen.bench));
  console.log(`        assistant: ${JSON.stringify((a1 || '').slice(0, 160))}`);
  console.log(`        bench: ${JSON.stringify(r1.json && r1.json.x_qwen && r1.json.x_qwen.bench)}`);

  /* ---- turn 2: multi-turn memory over the reused KV ---- */
  console.log('\n  -- turn 2 (multi-turn, KV continuation) --');
  const r2 = await ask([
    { role: 'system', content: 'You are a terse assistant. Answer in one short sentence.' },
    { role: 'user', content: 'My favourite colour is teal. Acknowledge in one short sentence.' },
    { role: 'assistant', content: a1 },
    { role: 'user', content: 'What is my favourite colour? Answer with the single word only.' },
  ]);
  const a2 = r2.json && r2.json.choices && r2.json.choices[0].message.content;
  check('turn 2 -> 200', r2.status === 200 && !!a2, JSON.stringify(r2.json).slice(0, 400));
  check('turn 2 took the KV continuation path (no reset/replay)',
    r2.json && r2.json.x_qwen.mode === 'continuation', r2.json && r2.json.x_qwen.mode);
  check('multi-turn history works: the model recalls "teal"',
    /teal/i.test(a2 || ''), JSON.stringify(a2));
  console.log(`        assistant: ${JSON.stringify((a2 || '').slice(0, 160))}`);

  /* ---- divergent history forces a replay ---- */
  console.log('\n  -- turn 3 (divergent history -> reset + replay) --');
  const r3 = await ask([
    { role: 'user', content: 'Reply with exactly: OK' },
  ]);
  check('divergent history -> replay mode', r3.status === 200 && r3.json.x_qwen.mode === 'replay',
    r3.json && r3.json.x_qwen && r3.json.x_qwen.mode);
  console.log(`        assistant: ${JSON.stringify(((r3.json.choices || [{}])[0].message || {}).content || '')}`);

  /* ---- VS Code selection payload (multi-line code through the 1-line REPL) ---- */
  console.log('\n  -- turn 4 (VS Code selection payload: multi-line code) --');
  const selection = [
    'Explain what this function returns. One sentence.',
    '',
    'File: `src/util.c` (lines 3-6), language: c',
    '',
    '```c',
    'int clamp(int v, int lo, int hi) {',
    '    if (v < lo) return lo;',
    '    if (v > hi) return hi;',
    '    return v;',
    '}',
    '```',
  ].join('\n');
  const r4 = await ask([{ role: 'user', content: selection }]);
  const a4 = r4.json && r4.json.choices && r4.json.choices[0].message.content;
  check('multi-line selection is transmitted intact and answered',
    r4.status === 200 && /clamp|between|range|bound/i.test(a4 || ''), JSON.stringify(a4).slice(0, 300));
  console.log(`        assistant: ${JSON.stringify((a4 || '').slice(0, 220))}`);

  /* ---- oversized message ---- */
  const big = await ask([{ role: 'user', content: 'x'.repeat(20000) }]);
  check('oversized single message -> 400 message_too_long',
    big.status === 400 && big.json.error.code === 'message_too_long', JSON.stringify(big.json).slice(0, 200));

  /* ---- single-flight ---- */
  console.log('\n  -- concurrency guard --');
  const slow = ask([{ role: 'user', content: 'Write a haiku about the sea.' }]);
  await new Promise((r) => setTimeout(r, 900));
  const busy = await ask([{ role: 'user', content: 'Second concurrent request.' }]);
  check('a second concurrent generation -> 409 engine_busy',
    busy.status === 409 && busy.json.error.code === 'engine_busy', `${busy.status} ${JSON.stringify(busy.json).slice(0, 200)}`);
  await slow;

  /* ---- cancel ---- */
  console.log('\n  -- cancel --');
  const pending = ask([{ role: 'user', content: 'Count slowly from one to forty in words.' }]);
  await new Promise((r) => setTimeout(r, 1200));
  const c = await req('POST', '/v1/cancel', {});
  check('POST /v1/cancel detaches the caller', c.status === 200 && c.json.cancelled === true, JSON.stringify(c.json));
  const cancelled = await pending;
  check('the cancelled request returns 499 cancelled',
    cancelled.status === 499 && cancelled.json.error.code === 'cancelled', `${cancelled.status} ${JSON.stringify(cancelled.json).slice(0, 200)}`);
  /* the engine keeps generating; wait for it to come back to ready */
  for (let i = 0; i < 600; i++) {
    h = await req('GET', '/health');
    if (h.json.engine.state === 'ready' && !h.json.busy) break;
    await new Promise((r) => setTimeout(r, 500));
  }
  check('the engine returns to ready after a cancel (REPL stays in sync)',
    h.json.engine.state === 'ready', h.json.engine.state);

  /* the REPL must still answer correctly after a cancelled turn */
  const after = await ask([{ role: 'user', content: 'Reply with exactly: STILL ALIVE' }]);
  check('the engine still answers after a cancelled turn',
    after.status === 200 && /alive/i.test(((after.json.choices || [{}])[0].message || {}).content || ''),
    JSON.stringify(after.json).slice(0, 300));

  /* ---- reset ---- */
  const rs = await req('POST', '/admin/reset', {});
  check('POST /admin/reset clears the session',
    rs.status === 200 && rs.json.session.turns_in_context === 0, JSON.stringify(rs.json));

  /* ---- shutdown, no zombie ---- */
  console.log('\n  -- shutdown --');
  const sd = await req('POST', '/admin/shutdown', {});
  check('POST /admin/shutdown -> 200', sd.status === 200, String(sd.status));
  await new Promise((r) => { srv.once('exit', r); setTimeout(r, 15000); });
  check('the server process exited', srv.exitCode !== null || srv.killed, `exitCode=${srv.exitCode}`);

  let alive = true;
  try { process.kill(enginePid.value, 0); } catch { alive = false; }
  check('no zombie ACCEL8 process left behind', !alive, `pid ${enginePid.value} still alive`);

  let strays = '';
  try { strays = execSync('pgrep -f qwen3moe-accel8 || true', { encoding: 'utf8' }).trim(); } catch { /* pgrep absent */ }
  check('no stray qwen3moe-accel8 in the process table', strays === '', strays);

  if (srv.exitCode === null) srv.kill('SIGKILL');

  console.log(`\n== ${passed} passed, ${failed} failed ==`);
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.error('smoke harness crashed:', e); process.exit(1); });
