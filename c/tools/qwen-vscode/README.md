# Qwen Local Chat — VS Code extension

A chat panel in VS Code talking to your local Qwen3-30B-A3B running on the
frozen `qwen3moe-accel8` engine, through `tools/qwen-local-server`.

```
qwen3moe-accel8  →  qwen-local-server (127.0.0.1)  →  this extension  →  you
```

## Install

The extension is plain JavaScript — there is nothing to compile.

```sh
cd tools/qwen-vscode
./install.sh            # builds a self-contained .vsix and installs it
```

`install.sh` copies the server into the package and records the absolute path of
`qwen3moe-accel8`, so the installed extension finds the engine wherever VS Code
puts it. Restart VS Code afterwards.

* `./install.sh --link` — symlink instead, no network needed (VS Code loads it at
  startup but will not list it in `code --list-extensions`)
* `./install.sh --remove` — uninstall
* <kbd>F5</kbd> from this folder — Extension Development Host, for a one-off try

## Use

1. Open the **Qwen Local** icon in the activity bar (or run `Qwen Local: Open Chat`).
2. `Qwen Local: Start Server` — loads the model, ~1 s, progress in the notification.
3. Type and press <kbd>Enter</kbd> (<kbd>Shift+Enter</kbd> for a newline).
4. Select code in the editor → right-click → **Qwen Local: Ask About Selection**
   (<kbd>⌘⌥Q</kbd>), then pick Explain / Fix / Refactor / Tests / Document / Custom.

The status line at the top shows the endpoint, engine state, context size and how
many turns are currently in the engine context. Under the composer you get the
real ACCEL8 numbers for the last turn: tokens, tok/s, prefill, expert-cache hit.

## Commands

| Command | What it does |
|---|---|
| `Qwen Local: Start Server` | Starts the server, or **adopts** one already listening — never duplicates |
| `Qwen Local: Stop Server` | Graceful shutdown; the engine exits with it |
| `Qwen Local: Open Chat` | Focuses the chat view |
| `Qwen Local: Ask About Selection` | Sends the selection with its path, line range and language |
| `Qwen Local: Ask About Active File` | Same for the whole file (small files only — CTX is 2048) |
| `Qwen Local: Clear Chat` | Clears the view **and** the engine KV history |
| `Qwen Local: Stop Generation` | Soft stop — see below |
| `Qwen Local: Restart Engine` | Hard stop: kills and respawns ACCEL8, clears the context |
| `Qwen Local: Show Server Log` | The server output channel, including ACCEL8 stderr |

## Settings

All under `qwenLocal.*`: `host`, `port`, `binaryPath`, `modelPath`, `serverScript`,
`ctx`, `maxNew`, `temperature`, `nucleus`, `cache`, `bits`, `systemPrompt`,
`autoStartServer`, `nodePath`.

`ctx` / `maxNew` / `temperature` / `nucleus` are read by ACCEL8 **at startup**, so
changing them takes effect on the next `Start Server` or `Restart Engine`.

## What Stop actually does

ACCEL8 cannot be interrupted mid-reply. **Stop** detaches the client: the UI
returns immediately, the engine finishes the current reply on its own, and the
text is discarded — the engine is free again a few seconds later. That keeps the
REPL in sync. For a genuine kill, use `Restart Engine`, which costs a model
reload (~1 s) and a cold expert cache, and clears the conversation.

## Deliberate V1 limits

* **Never writes to your workspace** and never runs anything the model proposes.
  Code comes back as text with a copy button; you apply it yourself.
* **No streaming** — the reply appears at once, because ACCEL8 buffers it.
* **One turn at a time** — a second request gets a clear "engine busy".
* **2048-token context** by default. A long chat drops its oldest turns and says
  so; `Clear Chat` starts fresh.
* **~7.6 KB per message.** The engine reads one line of at most 8192 bytes per
  turn, so large selections are refused up front rather than silently truncated.

## Test

```sh
node test/headless.js
```

Stubs the `vscode` API but really spawns the server, really loads the model and
really generates: command registration, CSP, server adoption, the exact selection
payload, multi-turn, the oversize guard, clear, stop, and zombie checks.
