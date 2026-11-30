#!/usr/bin/env bash
# Start, stop or check a local Ollama model for LearningAssist.
#
#   ./scripts/local_llm.sh start     # start the server and pull the model
#   ./scripts/local_llm.sh stop      # stop the server
#   ./scripts/local_llm.sh status    # is it running, is the model there
#   ./scripts/local_llm.sh test      # generate cards with it, end to end
#
# Why this exists: the app can talk to any OpenAI-compatible service. Ollama
# speaks that protocol, so a model running on this laptop can stand in for the
# remote one. Nothing leaves the machine, which is the privacy claim on the
# slides. The trade-off is quality: a small local model writes worse cards.
set -u

cd "$(dirname "$0")/.." || exit 1

MODEL="${LA_LLM_LOCAL_MODEL:-${LOCAL_MODEL:-qwen2.5:0.5b}}"
PORT="${LA_LLM_LOCAL_PORT:-11434}"
OLLAMA_BIN="${OLLAMA_BIN:-$HOME/.local/bin/ollama}"
LOG="$HOME/.local/share/ollama-serve.log"
URL="http://127.0.0.1:$PORT"

say() { printf '%s\n' "$*"; }

need_ollama() {
  if [ ! -x "$OLLAMA_BIN" ]; then
    say "Ollama is not installed at $OLLAMA_BIN"
    say "Install it for this user only, with no root needed:"
    say "  curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst | tar --zstd -xf - -C ~/.local"
    exit 1
  fi
}

is_up() { curl -sf "$URL/api/version" >/dev/null 2>&1; }

start() {
  need_ollama
  if is_up; then
    say "Ollama already running at $URL"
  else
    mkdir -p "$(dirname "$LOG")"
    setsid "$OLLAMA_BIN" serve >"$LOG" 2>&1 </dev/null &
    say "Starting Ollama… (log: $LOG)"
    for _ in $(seq 1 30); do
      is_up && break
      sleep 1
    done
    is_up || { say "Ollama did not start. Last lines of the log:"; tail -20 "$LOG"; exit 1; }
    say "Ollama is up at $URL"
  fi
  say "Making sure the model '$MODEL' is downloaded…"
  "$OLLAMA_BIN" pull "$MODEL" || exit 1
  say ""
  say "Ready. In the app's Settings tab, choose 'Local model'."
}

stop() {
  if is_up; then
    pkill -x ollama && say "Stopped." || say "Could not stop it."
  else
    say "Not running."
  fi
}

status() {
  if is_up; then say "server: up at $URL"; else say "server: down"; fi
  if command -v "$OLLAMA_BIN" >/dev/null 2>&1; then
    "$OLLAMA_BIN" list 2>/dev/null | sed 's/^/model:  /'
  fi
}

test_it() {
  is_up || { say "Start it first: $0 start"; exit 1; }
  export PATH="$HOME/.local/bin:$PATH"
  env LA_LLM_BASE_URL="$URL/v1" LA_LLM_MODEL="$MODEL" LA_LLM_API_KEY=ollama LA_LLM_CACHE=false \
    uv run python - <<'PY'
from pathlib import Path
from app.ingestion.extract import extract
from app.nlp.approaches import run_approach

deck = Path("data/samples/ml_intro.pdf").expanduser()
if not deck.exists():
    raise SystemExit(f"No sample deck at {deck}; run: uv run python scripts/make_sample.py")
pages = extract(deck)[:5]
cards, report = run_approach(pages, approach="approach2")
print(f"{len(pages)} pages -> {len(cards)} cards "
      f"({report.accepted} accepted, {report.rejected} rejected), "
      f"{report.llm_calls} model calls")
for card in cards[:5]:
    print(f"  [p{card.page_no}] {card.status:10} Q: {card.question[:70]}")
PY
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  test) test_it ;;
  *) say "usage: $0 {start|stop|status|test}"; exit 1 ;;
esac
