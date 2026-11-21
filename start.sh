#!/usr/bin/env bash
# Start LearningAssist with one command.
#
#   ./start.sh              # normal start, opens on http://127.0.0.1:8000
#   PORT=9000 ./start.sh    # use a different port
#
# This script only exists to remove setup friction: it checks for `uv`, installs
# the Python packages the first time, then runs the web server.
set -u

cd "$(dirname "$0")" || exit 1

say() { printf '%s\n' "$*"; }

if ! command -v uv >/dev/null 2>&1; then
  say "I could not find 'uv', the tool that installs and runs Python for this app."
  say ""
  say "Install it with ONE of these, then run ./start.sh again:"
  say "  macOS (Homebrew):   brew install uv"
  say "  any Linux/macOS:    curl -LsSf https://astral.sh/uv/install.sh | sh"
  say "  Windows:            winget install --id=astral-sh.uv"
  say ""
  say "See https://docs.astral.sh/uv/getting-started/installation/"
  exit 1
fi

if command -v python3 >/dev/null 2>&1; then :; else
  say "Python 3 is needed. 'uv' can install it for you; continuing and trying."
fi

say "Preparing packages (first run only)…"
if ! uv sync --dev >/dev/null 2>&1; then
  say "Package setup failed. Running it again with full output so you can see why:"
  uv sync --dev
  exit 1
fi

PORT="${PORT:-8000}"
URL="http://127.0.0.1:${PORT}"

say ""
say "  LearningAssist is starting."
say "  Open this in your browser:  ${URL}"
say ""
say "  Leave this window open while you use the app."
say "  Press Ctrl+C here to stop it."
say ""

# Open the browser if the desktop supports it. This is a convenience only; the
# app works fine if nothing opens.
if command -v xdg-open >/dev/null 2>&1; then
  ( sleep 2; xdg-open "$URL" >/dev/null 2>&1 ) &
elif command -v open >/dev/null 2>&1; then
  ( sleep 2; open "$URL" >/dev/null 2>&1 ) &
fi

exec uv run uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
