'use strict';
/* Maps an OpenAI-style `messages[]` array onto ACCEL8's single linear KV history.
 *
 * The engine owns exactly one conversation at a time and can only ever hold
 * assistant turns it produced itself (run_chat has no way to inject one). So:
 *
 *   - if the incoming history is a strict prefix-continuation of what the engine
 *     already holds, we send ONLY the new user message and the cached KV is
 *     reused — this is the normal path and costs one short prefill;
 *   - otherwise (new conversation, edited history, other client, engine restart)
 *     we /reset and replay the whole thing as ONE flattened turn. The model then
 *     sees the prior exchange as text rather than as ChatML turns, and every
 *     following request is a prefix-continuation again.
 *
 * A `system` message has no role slot in run_chat's template either, so it is
 * folded as a preamble into the first user turn of the engine's context.
 */

const { EngineError } = require('./engine');

class Session {
  constructor(engine, cfg, log) {
    this.engine = engine;
    this.cfg = cfg;
    this.log = log || (() => {});
    this.transcript = [];        /* logical {role, content} pairs held in the engine KV */
    this.systemPrompt = null;    /* system text folded into the engine context */
    engine.on('kv-dropped', () => this.forget('engine restarted'));
  }

  forget(why) {
    if (this.transcript.length || this.systemPrompt) this.log('info', `dropping session state (${why})`);
    this.transcript = [];
    this.systemPrompt = null;
  }

  async reset() {
    await this.engine.reset();
    this.transcript = [];
    this.systemPrompt = null;
  }

  /* tokens we may spend on a single flattened turn */
  _promptBudgetChars() {
    const { ctx, maxNew } = this.engine.params;
    const tokens = Math.max(64, ctx - maxNew - 64);
    return Math.min(Math.floor(tokens * this.cfg.charsPerToken), this.cfg.maxMessageBytes);
  }

  static normalise(messages) {
    if (!Array.isArray(messages) || messages.length === 0) {
      throw new EngineError('invalid_request', '`messages` must be a non-empty array.');
    }
    const sys = [];
    const turns = [];
    for (const m of messages) {
      if (!m || typeof m !== 'object') throw new EngineError('invalid_request', 'Each message must be an object.');
      const content = typeof m.content === 'string'
        ? m.content
        : Array.isArray(m.content)                        /* OpenAI content-parts form */
          ? m.content.filter((p) => p && p.type === 'text').map((p) => p.text).join('')
          : null;
      if (content === null) throw new EngineError('invalid_request', `Unsupported content for role "${m.role}".`);
      if (m.role === 'system' || m.role === 'developer') sys.push(content);
      else if (m.role === 'user' || m.role === 'assistant') turns.push({ role: m.role, content });
      else throw new EngineError('invalid_request', `Unsupported role "${m.role}" (this server handles system/user/assistant only).`);
    }
    if (!turns.length || turns[turns.length - 1].role !== 'user') {
      throw new EngineError('invalid_request', 'The last message must have role "user".');
    }
    return { system: sys.length ? sys.join('\n\n') : null, turns };
  }

  _isContinuation(system, prior) {
    if ((system || null) !== (this.systemPrompt || null)) return false;
    if (prior.length !== this.transcript.length) return false;
    for (let i = 0; i < prior.length; i++) {
      if (prior[i].role !== this.transcript[i].role) return false;
      if (prior[i].content !== this.transcript[i].content) return false;
    }
    return true;
  }

  /* One self-contained turn carrying system + as much prior conversation as fits. */
  _flatten(system, prior, userMsg) {
    const budget = this._promptBudgetChars();
    const head = system ? `[System instructions]\n${system}\n\n` : '';
    const tail = `${prior.length ? '\n' : ''}[Current message]\n${userMsg}`;
    let room = budget - head.length - tail.length - 40;

    const rendered = [];
    let dropped = 0;
    for (let i = prior.length - 1; i >= 0; i--) {
      const label = prior[i].role === 'user' ? 'User' : 'Assistant';
      const block = `${label}: ${prior[i].content}\n`;
      if (block.length > room) { dropped = i + 1; break; }
      room -= block.length;
      rendered.unshift(block);
    }
    const body = rendered.length ? `[Earlier conversation]\n${dropped ? '(older turns omitted — context window)\n' : ''}${rendered.join('')}` : '';
    return { text: `${head}${body}${tail}`, droppedTurns: dropped };
  }

  /* Run one request. Returns {text, meta, mode, droppedTurns, truncatedByContext}. */
  async complete(messages, opts) {
    const { system, turns } = Session.normalise(messages);
    const prior = turns.slice(0, -1);
    const userMsg = turns[turns.length - 1].content;
    if (!userMsg.trim()) throw new EngineError('invalid_request', 'The last user message is empty.');

    const continuation = this._isContinuation(system, prior);

    if (continuation) {
      const send = (this.transcript.length === 0 && system)
        ? `[System instructions]\n${system}\n\n${userMsg}`
        : userMsg;
      try {
        const r = await this.engine.chat(send, opts);
        this.systemPrompt = system || null;
        this.transcript = prior.concat(
          [{ role: 'user', content: userMsg }, { role: 'assistant', content: r.text }]);
        return Object.assign({ mode: 'continuation', droppedTurns: 0 }, r);
      } catch (e) {
        /* The engine refuses a turn *before* touching its KV, so falling back to
         * a reset + trimmed replay is safe and keeps the chat usable. */
        if (e.code !== 'context_full') throw e;
        this.log('info', 'context full on continuation — replaying a trimmed history into a fresh context');
      }
    }

    await this.reset();
    const flat = this._flatten(system, prior, userMsg);
    const r = await this.engine.chat(flat.text, opts);
    this.systemPrompt = system || null;
    this.transcript = prior.concat(
      [{ role: 'user', content: userMsg }, { role: 'assistant', content: r.text }]);
    return Object.assign({ mode: 'replay', droppedTurns: flat.droppedTurns }, r);
  }

  info() {
    return {
      turns_in_context: this.transcript.length,
      has_system_prompt: !!this.systemPrompt,
      approx_context_chars: this.transcript.reduce((n, m) => n + m.content.length, 0),
    };
  }
}

module.exports = { Session };
