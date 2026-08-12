'use strict';
/* Webview UI. No dependencies, no network of its own: everything goes through
 * postMessage to the extension host. */

(function () {
  const vscode = acquireVsCodeApi();

  const $ = (id) => document.getElementById(id);
  const log = $('log');
  const input = $('input');
  const sendBtn = $('send');
  const stopBtn = $('stop');
  const clearBtn = $('clear');
  const spinner = $('spinner');
  const metaEl = $('meta');
  const noticeEl = $('notice');
  const dot = $('dot');
  const statusText = $('statusText');
  const startBtn = $('startBtn');

  let busy = false;

  /* ---------------- rendering ---------------- */

  function esc(s) {
    return s.replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  /* Minimal markdown: fenced code blocks, inline code, <think> blocks.
   * Everything else is left as plain text — the CSS keeps newlines. */
  function renderInto(el, text) {
    el.textContent = '';
    const parts = String(text).split(/```/);
    parts.forEach((part, i) => {
      if (i % 2 === 1) {
        /* fenced block: first line may be the language tag */
        const nl = part.indexOf('\n');
        const lang = nl >= 0 ? part.slice(0, nl).trim() : '';
        const code = nl >= 0 ? part.slice(nl + 1) : part;
        const wrap = document.createElement('div');
        wrap.className = 'codewrap';
        const pre = document.createElement('pre');
        const c = document.createElement('code');
        if (lang) c.setAttribute('data-lang', lang);
        c.textContent = code.replace(/\n$/, '');
        pre.appendChild(c);
        const btn = document.createElement('button');
        btn.className = 'copy';
        btn.textContent = 'copy';
        btn.addEventListener('click', () => vscode.postMessage({ type: 'copy', text: c.textContent }));
        wrap.appendChild(pre);
        wrap.appendChild(btn);
        el.appendChild(wrap);
      } else {
        renderProse(el, part);
      }
    });
  }

  function renderProse(el, text) {
    /* <think> ... </think> becomes a dimmed aside */
    const chunks = String(text).split(/(<think>[\s\S]*?<\/think>)/g);
    for (const chunk of chunks) {
      if (!chunk) continue;
      const t = /^<think>([\s\S]*)<\/think>$/.exec(chunk);
      if (t) {
        const d = document.createElement('div');
        d.className = 'think';
        d.textContent = t[1].trim();
        el.appendChild(d);
        continue;
      }
      /* inline `code` */
      const span = document.createElement('span');
      const bits = chunk.split(/(`[^`\n]+`)/g);
      for (const b of bits) {
        if (/^`[^`\n]+`$/.test(b)) {
          const code = document.createElement('code');
          code.className = 'inline';
          code.textContent = b.slice(1, -1);
          span.appendChild(code);
        } else if (b) {
          span.appendChild(document.createTextNode(b));
        }
      }
      el.appendChild(span);
    }
  }

  function emptyState() {
    const d = document.createElement('div');
    d.className = 'empty';
    d.innerHTML = 'Local Qwen3-30B-A3B on <code>qwen3moe-accel8</code>.<br>' +
      'Ask a question, or select code and run<br><code>Qwen Local: Ask About Selection</code>.';
    return d;
  }

  function renderHistory(messages) {
    log.textContent = '';
    if (!messages.length) { log.appendChild(emptyState()); return; }
    for (const m of messages) {
      const wrap = document.createElement('div');
      wrap.className = `msg ${m.role}`;
      const who = document.createElement('div');
      who.className = 'who';
      who.textContent = m.role === 'user' ? 'you' : 'qwen';
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      renderInto(bubble, m.content);
      wrap.appendChild(who);
      wrap.appendChild(bubble);
      log.appendChild(wrap);
    }
    log.scrollTop = log.scrollHeight;
  }

  function showNotice(message, isError) {
    noticeEl.textContent = message;
    noticeEl.className = isError ? 'notice error' : 'notice';
    noticeEl.hidden = false;
  }
  function clearNotice() { noticeEl.hidden = true; noticeEl.textContent = ''; }

  function setBusy(v) {
    busy = v;
    spinner.hidden = !v;
    sendBtn.disabled = v;
    stopBtn.disabled = !v;
    clearBtn.disabled = v;
    if (v) { metaEl.textContent = ''; clearNotice(); }
  }

  /* ---------------- events ---------------- */

  function submit() {
    const text = input.value;
    if (!text.trim() || busy) return;
    input.value = '';
    clearNotice();
    vscode.postMessage({ type: 'send', text });
  }

  sendBtn.addEventListener('click', submit);
  stopBtn.addEventListener('click', () => vscode.postMessage({ type: 'stop' }));
  clearBtn.addEventListener('click', () => { clearNotice(); metaEl.textContent = ''; vscode.postMessage({ type: 'clear' }); });
  startBtn.addEventListener('click', () => vscode.postMessage({ type: 'startServer' }));
  statusText.addEventListener('click', () => vscode.postMessage({ type: 'refresh' }));

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); }
  });

  window.addEventListener('message', (ev) => {
    const m = ev.data;
    switch (m.type) {
      case 'history': renderHistory(m.messages); break;
      case 'busy': setBusy(m.busy); break;
      case 'meta': metaEl.textContent = m.text; break;
      case 'notice': showNotice(m.message, false); break;
      case 'error': showNotice(m.code ? `${m.message} (${m.code})` : m.message, true); break;
      case 'status': {
        const running = m.running;
        dot.className = 'dot ' + (!running ? 'off' : m.engine === 'busy' ? 'busy' : 'on');
        statusText.textContent = running
          ? `${m.endpoint} · engine ${m.engine} · ctx ${m.ctx} · max ${m.maxNew} · temp ${m.temp} · ${m.turns} turn(s) in context`
          : `${m.endpoint} · server not running`;
        startBtn.hidden = running;
        break;
      }
    }
  });

  renderHistory([]);
  vscode.postMessage({ type: 'ready' });
}());
