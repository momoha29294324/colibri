#!/bin/sh
# Install the Qwen Local Chat extension into VS Code.
#
#   ./install.sh          build a self-contained .vsix and install it (recommended)
#   ./install.sh --link   symlink this folder into ~/.vscode/extensions (no network)
#   ./install.sh --remove uninstall both forms
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
ID="moscale.qwen-local-chat"
LINK="${VSCODE_EXTENSIONS:-$HOME/.vscode/extensions}/$ID"
MODE="${1:---vsix}"

command -v code >/dev/null 2>&1 || { echo "error: the 'code' CLI is not on PATH (VS Code: Shell Command: Install 'code' command in PATH)" >&2; exit 1; }

case "$MODE" in
  --remove)
    code --uninstall-extension "$ID" 2>/dev/null || true
    [ -L "$LINK" ] && rm "$LINK" && echo "removed $LINK"
    echo "uninstalled"
    ;;

  --link)
    [ -f "$HERE/../qwen-local-server/server.js" ] || { echo "error: tools/qwen-local-server not found next to this extension" >&2; exit 1; }
    mkdir -p "$(dirname "$LINK")"
    if [ -L "$LINK" ]; then rm "$LINK"
    elif [ -e "$LINK" ]; then echo "error: $LINK exists and is not a symlink" >&2; exit 1
    fi
    ln -s "$HERE" "$LINK"
    echo "linked: $LINK -> $HERE"
    echo "note: VS Code loads symlinked extensions at startup but does not list them in 'code --list-extensions'."
    ;;

  --vsix)
    VSIX="$HERE/qwen-local-chat.vsix"
    "$HERE/package.sh" "$VSIX"
    [ -L "$LINK" ] && rm "$LINK" && echo "removed the older symlink at $LINK"
    code --install-extension "$VSIX" --force
    echo
    code --list-extensions | grep -q "^$ID$" && echo "verified: $ID is installed"
    ;;

  *)
    echo "usage: $0 [--vsix | --link | --remove]" >&2
    exit 1
    ;;
esac

cat <<'EOF'

Restart VS Code, then:
  1. run  Qwen Local: Start Server     (loads the model, a few seconds)
  2. click the Qwen Local icon in the activity bar
  3. select code and run  Qwen Local: Ask About Selection  (cmd+alt+q)
EOF
