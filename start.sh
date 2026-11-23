#!/usr/bin/env bash
# Start LearningAssist with one command.
#
#   ./start.sh                        # normal start, http://127.0.0.1:8000
#   PORT=9000 ./start.sh              # use a different port
#   HOST=0.0.0.0 ./start.sh           # let other devices on your network connect
#   ./start.sh --tunnel               # share with your own devices via Cloudflare
#
# --tunnel uses Cloudflare's "privately shared" tunnel: your teammate needs the
# link you are given by the command it prints AND must be on the same Cloudflare
# login or receive an invite. It does NOT create a public URL.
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
HOST="${HOST:-127.0.0.1}"

if [ "$HOST" != "127.0.0.1" ]; then
  # Warn loudly: this server has no login screen, and anyone who can reach it
  # can use the saved API key.
  LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
  URL="http://${LAN_IP:-<your-ip>}:${PORT}"
else
  URL="http://127.0.0.1:${PORT}"
fi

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

if [ "${1:-}" = "--tunnel" ]; then
  if ! command -v cloudflared >/dev/null 2>&1; then
    say "cloudflared is not installed. Install it, then run ./start.sh --tunnel again:"
    say "  https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
    exit 1
  fi
  say "Starting a tunnel limited to your own Cloudflare account."
  say "Run this from a second terminal, and share only with people you invite:"
  say "  cloudflared tunnel --url ${URL}"
  say ""
fi

if [ "$HOST" != "127.0.0.1" ]; then
  say "IMPORTANT: this app has no login screen."
  say "Anyone who can reach ${URL} can read your decks and use the saved AI key."
  say "Share only on a network you trust, and stop the app when finished."
  say ""
fi

exec uv run uvicorn app.main:app --host "$HOST" --port "$PORT"
