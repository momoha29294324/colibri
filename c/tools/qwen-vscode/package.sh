#!/bin/sh
# Build a .vsix. The server is copied into ./server/ first, so the packaged
# extension is self-contained and works from any install location.
#
# Needs network access the first time (npx fetches @vscode/vsce). Use
# ./install.sh (symlink mode) if you would rather not download anything.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
SRC="$HERE/../qwen-local-server"
OUT="${1:-$HERE/qwen-local-chat.vsix}"

[ -f "$SRC/server.js" ] || { echo "error: $SRC/server.js not found" >&2; exit 1; }

echo "staging the server into $HERE/server"
rm -rf "$HERE/server"
mkdir -p "$HERE/server"
for f in server.js engine.js session.js config.js package.json README.md; do
  cp "$SRC/$f" "$HERE/server/$f"
done

# The bundled copy leaves the repo, so record where the engine and model are.
# QWEN_BIN / QWEN_SNAP and the qwenLocal.* settings still override this.
BIN=$(cd "$HERE/../.." && pwd)/qwen3moe-accel8
SNAP="${QWEN_SNAP:-$HOME/Models/qwen3-30b-a3b-2507-colibri-q4}"
[ -x "$BIN" ] || echo "warning: $BIN is not executable — set qwenLocal.binaryPath after installing" >&2
printf '{\n  "binary": "%s",\n  "snap": "%s"\n}\n' "$BIN" "$SNAP" > "$HERE/server/defaults.json"
echo "baked engine path: $BIN"

echo "packaging"
npx --yes @vscode/vsce@latest package \
  --no-dependencies --allow-missing-repository --skip-license -o "$OUT"

echo
echo "built: $OUT"
echo "install with:  code --install-extension \"$OUT\""
