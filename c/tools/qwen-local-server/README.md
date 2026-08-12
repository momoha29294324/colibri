# qwen-local-server

A localhost HTTP front-end for the **frozen** `qwen3moe-accel8` engine.
Zero dependencies, no Docker, no database — one Node file per concern.

The engine is never modified. This server only speaks the REPL protocol that
`CHAT=1 ./qwen3moe-accel8` already exposes.

## What the engine actually gives us

Established by reading `qwen3moe-accel8.FROZEN.c` (`run_chat`, l. 1742-1878) and
confirmed end to end:

| Capability | Reality | Consequence for this server |
|---|---|---|
| Process lifetime | The REPL stays alive across turns | **Persistent process** — one spawn, many turns |
| History | `hist_len` grows; the KV cache is reused per turn | Multi-turn context is *free*; only the new turn is prefilled |
| Roles | `fmt_user_turn` emits `user` + `assistant` only | `system` is folded into the first user turn |
| Assistant turns | Only ones the engine generated itself | A divergent history must be **replayed** as text |
| Input | `fgets(line, 8192, stdin)` — one line per message | Newlines are folded to CR; hard cap 8000 bytes/turn |
| Output | One `printf` **after** generation | **No token streaming is possible** |
| Interruption | None | Cancel = detach the client; hard stop = restart |
| Params | `CTX` / `MAX_NEW` / `TEMP` / `NUCLEUS` read once at startup | Per-request overrides are reported as ignored |
| Concurrency | Strictly serial | One generation at a time; a second returns `409` |

## Run it

```sh
cd tools/qwen-local-server
node server.js
```

Defaults match the GOLD invocation `./qwen3moe-accel8 10 4`:

| Variable | Default |
|---|---|
| `QWEN_BIN` | `<repo>/c/qwen3moe-accel8` |
| `QWEN_SNAP` | `$HOME/Models/qwen3-30b-a3b-2507-colibri-q4` |
| `QWEN_CACHE` / `QWEN_BITS` | `10` / `4` |
| `QWEN_CTX` | `2048` (engine hard limit: 4096) |
| `QWEN_MAX_NEW` | `512` |
| `QWEN_TEMP` / `QWEN_NUCLEUS` | `0.6` / `0.95` |
| `QWEN_HOST` / `QWEN_PORT` | `127.0.0.1` / `8737` |
| `QWEN_TIMEOUT_MS` | `900000` |
| `QWEN_LOG` | `info` (`debug` mirrors every ACCEL8 stderr line) |

It prints `QWEN_SERVER_READY http://host:port` on stdout once the model is
loaded — that is the line the VS Code extension waits on.

## API

| Route | Notes |
|---|---|
| `GET /health` | engine state, pid, params, session size, last stderr lines |
| `GET /v1/models` | one model: `qwen3-30b-a3b-2507-colibri-q4-accel8` |
| `POST /v1/chat/completions` | OpenAI-shaped; see below |
| `POST /v1/cancel` | detach the caller from the running generation |
| `POST /admin/reset` | clear the engine KV history |
| `POST /admin/restart` | respawn ACCEL8, optionally `{ctx, max_new, temp, nucleus}` |
| `POST /admin/shutdown` | stop the engine and exit |

```sh
curl -s localhost:8737/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "qwen",
  "messages": [{"role": "user", "content": "Write a C function that reverses a string."}]
}' | jq -r '.choices[0].message.content'
```

The response is standard OpenAI plus an `x_qwen` block carrying ACCEL8's own
`[bench]` numbers, which path the request took, and which parameters were
ignored:

```json
"x_qwen": {
  "engine": "qwen3moe-accel8",
  "mode": "continuation",
  "bench": { "generated": 47, "tok_per_s": 7.54, "prefill_s": 19.5, "expert_cache_hit_pct": 41.0 },
  "ignored_params": ["temperature"]
}
```

`stream: true` is accepted for client compatibility, but it is **pseudo-
streaming**: ACCEL8 buffers its whole reply, so the SSE carries one delta with
the complete text. Nothing can arrive earlier.

## How multi-turn works

ACCEL8 owns one linear conversation. The server maps `messages[]` onto it:

* **continuation** — the incoming history is exactly what the engine already
  holds, so only the new user message is sent and the cached KV is reused. This
  is the normal path and costs one short prefill.
* **replay** — anything else (new conversation, edited history, another client,
  engine restarted): `/reset`, then the whole exchange is replayed as **one**
  flattened turn. Older turns are dropped if they do not fit; the response
  reports `dropped_turns`. Every request after a replay is a continuation again.

A `context_full` refusal on a continuation is caught and retried once as a
trimmed replay, so a long chat degrades instead of dying.

## Safety

* binds `127.0.0.1`; requests whose `Host` header is not local are refused
* no CORS headers, so a web page cannot read it cross-origin
* no authentication — do not set `QWEN_HOST=0.0.0.0` (the server warns loudly)
* content that looks like `<|im_start|>` is defused before reaching the tokenizer,
  so a pasted file cannot forge a ChatML turn

## Tests

```sh
node test/unit.js     # fast: line protocol, validation, startup failures
node test/smoke.js    # full E2E against the real binary and model (~5 min)
```

`test/smoke.js` covers boot, `/health`, `/v1/models`, a real generation,
multi-turn recall, replay mode, a multi-line code payload, the oversize guard,
the concurrency guard, cancel-then-recover, reset, shutdown and zombie checks.
