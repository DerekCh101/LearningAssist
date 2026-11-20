#!/usr/bin/env bash
# One-shot quality gate: tests + import smoke check.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== tests =="
uv run pytest -q

echo "== import smoke =="
uv run python - <<'PY'
import app.main          # noqa: F401
from app.nlp import approaches, verify, classifier, rulebased  # noqa: F401
print("imports ok")
PY

echo "== all checks passed =="
