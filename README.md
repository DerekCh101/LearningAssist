# LearningAssist

Turn **your own lecture slides** (digital PDF / PPTX) into **page-grounded Q&A
flashcards** for active recall — a free, locally runnable alternative to paid
monthly study-tool subscriptions.

Every card cites the slide page it came from, and unsupported answers are
rejected rather than invented.

## Quick start

```bash
# One-time: install uv (fast Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

./start.sh
# installs dependencies on first run, then serves http://127.0.0.1:8000
```

For development with auto-reload: `uv run uvicorn app.main:app --reload`

Generate a demo deck to try it out:

```bash
uv run python scripts/make_sample.py   # writes data/samples/ml_intro.pdf/.pptx
```

## Configuration

Settings come from environment variables (a local `.env` works):

| Variable | Default | Purpose |
|---|---|---|
| `LA_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible endpoint |
| `LA_LLM_MODEL` | `local-model` | Model name |
| `LA_LLM_API_KEY` (or `DEEPSEEK_API_KEY`) | – | API key; leave empty to use Approach 1 only |
| `LA_TFIDF_MIN` | `0.18` | TF-IDF verification gate |
| `LA_EMBED_MIN` | `0.45` | Embedding verification gate |
| `LA_ENABLE_EMBEDDINGS` | `true` | Use sentence-embeddings when installed |
| `LA_ENABLE_OCR` | `false` | OCR fallback (out of primary scope) |

For a fully offline setup point `LA_LLM_BASE_URL` at a local Ollama server
(`http://localhost:11434/v1`) and use a local model name.

The endpoint, model and key are read from the environment **at start-up** and
cannot be changed from the browser. This is deliberate: the app attaches the key
to every AI request, so a page able to change the endpoint could have the key
sent to a stranger. To change them, edit `.env` and restart.

## Sharing with other people

The app listens on `127.0.0.1` only, so by default nothing but your own browser
can reach it. If you deliberately share it:

```bash
./start.sh --tunnel          # prints a one-session password
HOST=0.0.0.0 ./start.sh      # same, for devices on your network
```

Both switch on a password login (`LA_SHARED_PASSWORD` overrides the generated
one) that hides every page and deck until signed in, throttle repeated password
guesses, and cap AI generation per hour (`LA_GENERATE_PER_HOUR`, default 12).
The endpoint stays fixed, so even a signed-in visitor cannot redirect the key.

Optional embedding-based verification:

```bash
uv sync --extra embeddings
```

## The three approaches (from the project scope)

| | Method | Hallucination resistance | Coverage | Labeled data |
|---|---|---|---|---|
| **Approach 1** | Rule-based extraction → QA pairs | High (spans copied) | Lower | None |
| **Approach 2** | Extraction → LLM → verify & reject | Medium | Medium | None |
| **Approach 3** | Extraction → classifier → LLM → TF-IDF + embedding verification | High | High | Some |

Approach 3 is the default. The classifier uses a trained model from
`data/classifier.pkl` when available, otherwise heuristics.

Train it from the seed labels:

```bash
uv run python scripts/train_classifier.py
```

## Evaluation

```bash
uv run python scripts/evaluate.py --source data/samples/ml_intro.pdf
```

Writes `data/evaluation_report.md` with card counts, **grounded precision**
(share of cards passing support checks), **page coverage**, and a manual
spot-check table — matching the evaluation criteria in the project scope.

## Tests

```bash
uv run pytest
```

## Documentation

| Document | Who it is for |
|---|---|
| [`docs/README.md`](docs/README.md) | **Start here** — a map of which document answers which question, and where each project deliverable draws from. |
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Anyone — plain-English explanation of the idea, the three methods, the checking machinery, **the formulas (Section 6)**, and the measured improvement loop. No coding assumed. |
| [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) | Students using the app: upload, review, study, export, troubleshooting. |
| [`docs/PRESENTATION_SCRIPT.md`](docs/PRESENTATION_SCRIPT.md) | The 12–15 minute video, split into four parts with a running clock and handover lines. |
| [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) | The short three-minute screen recording of the live demo segment. |
| [`docs/FEEDBACK_LOOP.md`](docs/FEEDBACK_LOOP.md) | The evidence: before/after results on two real lecture decks, plus the negative control. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Developers: data flow, a formula summary, trust boundaries, degradation paths. |
| `slides/LearningAssist.pptx` | The presentation deck (22 slides), rebuilt with `uv run python scripts/make_slides.py`. |

## Privacy & security

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the data flow, trust boundaries
and threat-model notes.

- Uploads, extracted text, decks and study history stay in `data/` on this machine.
- No accounts, no sync, no telemetry.
- The only outbound traffic is the optional LLM call. Use a local model to keep
  everything on-device.
- The AI service address, model and key come only from `.env` at startup. The
  Settings page is read-only and the endpoint refuses changes (403), so a link
  shared with someone else cannot redirect your key.
- The app binds to `127.0.0.1` by default. Sharing (`./start.sh --tunnel`, or any
  non-localhost `HOST`) switches on a shared-password gate, a login throttle and
  a per-hour generation cap.

## Out of scope

Scanned handwritten notes, image-only slides without OCR, cross-language
generation/verification, and copyrighted textbooks not owned by the student.

## Layout

```
app/
  main.py             FastAPI routes + static UI
  config.py           settings
  ingestion/          PDF/PPTX extraction + segmentation
  nlp/                classifier, prompts, LLM client, rule-based, verification
  storage/            SQLite + local files
  study/              SM-2-lite spaced repetition
  web/                HTML/CSS/JS frontend
scripts/              sample generator, evaluation, classifier training
tests/                pipeline, scheduler and API tests
```
