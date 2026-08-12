'use strict';
/* Configuration for the Qwen local server.
 * Everything is env-overridable; defaults target this repo's ACCEL8 GOLD setup. */

const path = require('path');
const os = require('os');

const REPO_C_DIR = path.resolve(__dirname, '..', '..');   /* .../colibri-qwen/c */

/* When this server is bundled inside the VS Code extension it no longer sits in
 * the repo, so tools/qwen-vscode/package.sh records where the engine was found.
 * Environment variables still win over anything baked in. */
let baked = {};
try { baked = require('./defaults.json'); } catch { /* not a bundled copy */ }

function intEnv(name, dflt) {
  const v = process.env[name];
  if (v === undefined || v === '') return dflt;
  const n = parseInt(v, 10);
  return Number.isFinite(n) ? n : dflt;
}
function floatEnv(name, dflt) {
  const v = process.env[name];
  if (v === undefined || v === '') return dflt;
  const n = parseFloat(v);
  return Number.isFinite(n) ? n : dflt;
}

const cfg = {
  /* --- engine --- */
  binary:    process.env.QWEN_BIN   || baked.binary || path.join(REPO_C_DIR, 'qwen3moe-accel8'),
  snap:      process.env.QWEN_SNAP  || baked.snap   || path.join(os.homedir(), 'Models', 'qwen3-30b-a3b-2507-colibri-q4'),
  cacheMB:   intEnv('QWEN_CACHE', 10),      /* argv[1] — GOLD: 10 */
  bits:      intEnv('QWEN_BITS', 4),        /* argv[2] — GOLD: 4  */

  /* --- generation (spawn-time env for ACCEL8; see README "Known limits") --- */
  ctx:       intEnv('QWEN_CTX', 2048),      /* engine hard-caps this at 4096 */
  maxNew:    intEnv('QWEN_MAX_NEW', 512),
  temp:      floatEnv('QWEN_TEMP', 0.6),
  nucleus:   floatEnv('QWEN_NUCLEUS', 0.95),

  /* --- http --- */
  host:      process.env.QWEN_HOST || '127.0.0.1',
  port:      intEnv('QWEN_PORT', 8737),

  /* --- behaviour --- */
  requestTimeoutMs: intEnv('QWEN_TIMEOUT_MS', 15 * 60 * 1000),
  /* An engine line is read with fgets(8192); anything longer would be silently
   * split into a second message and desynchronise the REPL. Hard cap well below. */
  maxMessageBytes:  intEnv('QWEN_MAX_MSG_BYTES', 8000),
  /* Rough chars-per-token used only for pre-flight context warnings. */
  charsPerToken:    floatEnv('QWEN_CHARS_PER_TOKEN', 3.5),
  logLevel:  process.env.QWEN_LOG || 'info',   /* 'debug' | 'info' | 'quiet' */
};

/* ACCEL8 in CHAT mode reads nothing relative to its cwd, but keeping it next to
 * the binary is what a manual `./qwen3moe-accel8 10 4` would do. */
cfg.cwd = path.dirname(cfg.binary);

cfg.isLocalOnly = cfg.host === '127.0.0.1' || cfg.host === 'localhost' || cfg.host === '::1';

module.exports = cfg;
