#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if command -v uv >/dev/null 2>&1; then
  UV=$(command -v uv)
elif [ -x /opt/homebrew/bin/uv ]; then
  UV=/opt/homebrew/bin/uv
elif [ -x "$HOME/.local/bin/uv" ]; then
  UV="$HOME/.local/bin/uv"
else
  echo '需要先安装 uv：https://docs.astral.sh/uv/getting-started/installation/' >&2
  exit 1
fi
exec "$UV" run --script "$SCRIPT_DIR/archive.py" "$@"
