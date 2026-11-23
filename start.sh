#!/usr/bin/env bash
# Start LearningAssist with one command.
#
#   ./start.sh                        # normal start, http://127.0.0.1:8000
#   PORT=9000 ./start.sh              # use a different port
#   HOST=0.0.0.0 ./start.sh           # share on your network (password required)
#   ./start.sh --tunnel               # share over a public Cloudflare link
#
# When HOST is not 127.0.0.1 the app is reachable by others, so it switches on a
# shared-password login and prints a password (or uses LA_SHARED_PASSWORD). The
# AI service address and key are fixed at start-up and cannot be changed from
# the browser, so a visitor cannot redirect the key.
#
# --tunnel also turns that password gate on, because the public link would
# otherwise publish every deck. The link itself is a Cloudflare quick tunnel
# (no account needed): anyone holding the URL reaches the sign-in page, so the
# password is what protects it.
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
# Localhost-only means only this computer can reach the app, so it needs no
# password. Any other address is reachable by others, so the password gate is
# switched on and a password is generated if one was not supplied.
HOST="${HOST:-127.0.0.1}"

# --tunnel implies sharing: the tunnel exposes this port to the internet, so the
# password gate must be on. Without this, the tunnel would publish an app that
# serves every deck to anyone holding the link.
if [ "${1:-}" = "--tunnel" ]; then
  if [ "$HOST" = "127.0.0.1" ] || [ "$HOST" = "localhost" ]; then
    HOST="0.0.0.0"
  fi
fi

# Refuse early, in plain words, if this port is already taken. Otherwise uvicorn
# prints a stack trace, the script exits, and it looks like the app is "already
# running and quitting" for no reason.
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
  say "Port ${PORT} is already in use."
  say ""
  say "Another copy of LearningAssist (or another program) is using it. Either:"
  say "  - open the copy that is already there:  http://127.0.0.1:${PORT}"
  say "  - stop it:  pkill -f 'uvicorn app.main:app'"
  say "  - or use a different port:  PORT=9000 ./start.sh"
  exit 1
fi

if [ "$HOST" = "127.0.0.1" ] || [ "$HOST" = "localhost" ]; then
  URL="http://127.0.0.1:${PORT}"
  SHARED=0
else
  LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
  URL="http://${LAN_IP:-<your-ip>}:${PORT}"
  SHARED=1
fi

if [ "$SHARED" = "1" ]; then
  export LA_PUBLIC=true
  if [ -z "${LA_SHARED_PASSWORD:-}" ]; then
    LA_SHARED_PASSWORD="$(uv run python -c 'import secrets; print(secrets.token_urlsafe(6))')"
    export LA_SHARED_PASSWORD
    GENERATED_PASSWORD=1
  else
    GENERATED_PASSWORD=0
  fi
fi

say ""
say "  LearningAssist is starting."
say "  Open this in your browser:  ${URL}"
if [ "$SHARED" = "1" ]; then
  say ""
  say "  This address is reachable by other devices, so a password is required."
  if [ "$GENERATED_PASSWORD" = "1" ]; then
    say "  Password for this session:  ${LA_SHARED_PASSWORD}"
    say "  (Generated for you. Share it only with people you invite. It changes"
    say "   when you restart unless you set LA_SHARED_PASSWORD yourself.)"
  else
    say "  Password: the LA_SHARED_PASSWORD you set."
  fi
  say ""
  say "  The AI service address and key cannot be changed from the browser,"
  say "  so a visitor cannot make the app send your key anywhere."
  say "  Stop the app when you are finished sharing."
fi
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
  say "Now open the public link. In a SECOND terminal run:"
  say ""
  say "  cloudflared tunnel --url http://127.0.0.1:${PORT} --no-autoupdate"
  say ""
  say "It prints a https://...trycloudflare.com link about 5 seconds later."
  say "Send your groupmate that link TOGETHER WITH the password above."
  say "Anyone without the password sees only the sign-in page."
  say ""
fi

exec uv run uvicorn app.main:app --host "$HOST" --port "$PORT"
