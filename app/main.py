"""FastAPI application: local, privacy-respecting flashcard generator."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import security
from app.config import BACKENDS, active_backend, settings
from app.ingestion.extract import ExtractionError, extract, with_quality
from app.nlp.approaches import APPROACHES, run_approach
from app.nlp.generator import LLMClient, LLMError
from app.nlp.verify import embeddings_available
from app.settings_store import (
    apply_overrides,
    load_overrides,
    purge_llm_credentials,
    save_overrides,
)
from app.storage import export as deck_export
from app.storage import files
from app.storage.db import Database
from app.study import scheduler

WEB_DIR = Path(__file__).resolve().parent / "web"
logger = logging.getLogger("learningassist")

app = FastAPI(title="LearningAssist", version="0.1.0")
db = Database(settings.db_path)

# User preferences may be stored locally. The AI endpoint, model and key never
# are: they come from the environment, and any copy left by an older version is
# removed here so a stored value cannot outlive this fix.
apply_overrides(settings, load_overrides(settings.data_dir))
for _removed in purge_llm_credentials(settings.data_dir):
    if _removed == "llm_api_key":
        logger.warning(
            "Removed a saved AI key from data/settings.json. The key now comes only "
            "from LA_LLM_API_KEY; if you had pasted one into the app before, "
            "replace it in .env with a new key."
        )
    else:
        logger.info("Removed saved %s from data/settings.json (environment only now).", _removed)

# Attach the shared-password gate before any route exists, so no endpoint can
# be defined outside it. A no-op when the app is bound to localhost.
security.install(app, settings.data_dir)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    approach: str = Field(default="approach3")
    cards_per_page: int = Field(default=3, ge=1, le=8)
    replace_existing: bool = True


class CardUpdate(BaseModel):
    question: str | None = None
    answer: str | None = None
    kind: str | None = None
    status: str | None = None


class DeckRename(BaseModel):
    name: str


class ReviewRequest(BaseModel):
    grade: str = Field(pattern="^(again|hard|good|easy)$")


class BulkRequest(BaseModel):
    action: str = Field(pattern="^(accept|delete_unverified)$")


class SettingsUpdate(BaseModel):
    """Preferences only. The AI address/model/key are fixed at startup.

    The fields still exist so an old client gets a clear 403 instead of a
    silently ignored request.
    """
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    # A backend NAME ("remote" / "local"), never a URL. See update_settings.
    llm_backend: str | None = None


# ---------------------------------------------------------------------------
# Meta / settings
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, Any]:
    llm = LLMClient()
    return {
        "status": "ok",
        "llm_configured": bool(llm.api_key),
        "llm_model": llm.model,
        "embeddings_available": embeddings_available(),
        "approaches": list(APPROACHES),
    }


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    active = active_backend(settings.llm_backend)
    return {
        # These describe the connection actually in use, not the remote default.
        # Showing the remote URL while the local model is active made the panel
        # contradict the backend picker on the same screen.
        "llm_base_url": active["base_url"],
        "llm_model": active["model"],
        "llm_api_key_set": bool(active["api_key"]),
        # Never echo any part of the key. Even a hint narrows a guess.
        "llm_connection_locked": True,
        # The active backend and the names the browser may choose between.
        "llm_backend": active["name"],
        "llm_backends": [
            {"name": name, "model": active_backend(name)["model"]} for name in BACKENDS
        ],
        "cards_per_page": settings.cards_per_page,
        "tfidf_min_similarity": settings.tfidf_min_similarity,
        "embed_min_similarity": settings.embed_min_similarity,
        "enable_embeddings": settings.enable_embeddings,
        "embeddings_available": embeddings_available(),
        "enable_ocr": settings.enable_ocr,
    }


@app.put("/api/settings")
def update_settings(body: SettingsUpdate) -> dict[str, Any]:
    """Preferences may change; the AI destination and credentials may not.

    The address, model and key are fixed at startup from the environment
    (LA_LLM_BASE_URL / LA_LLM_MODEL / LA_LLM_API_KEY). Accepting them over HTTP
    let any visitor repoint the model URL and receive the saved key in the
    Authorization header, so those fields are refused rather than merged.
    Changing them means editing `.env` and restarting.
    """
    if body.llm_base_url is not None or body.llm_model is not None or body.llm_api_key is not None:
        raise HTTPException(
            status_code=403,
            detail=(
                "The AI service address, model and key are fixed by this computer's "
                "settings. Change them in .env (LA_LLM_BASE_URL, LA_LLM_MODEL, "
                "LA_LLM_API_KEY) and restart the app."
            ),
        )

    # Switching between two pre-configured backends is allowed because the
    # browser sends a NAME, never an address or a key. Both endpoints and both
    # keys are read from .env at startup, so a visitor still cannot redirect the
    # key to a server they control.
    if body.llm_backend is not None:
        if body.llm_backend not in BACKENDS:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown AI backend '{body.llm_backend}'. Choose one of: {', '.join(BACKENDS)}.",
            )
        settings.llm_backend = body.llm_backend

    overrides = load_overrides(settings.data_dir)
    save_overrides(settings.data_dir, overrides)
    return get_settings()


# ---------------------------------------------------------------------------
# Upload + generate
# ---------------------------------------------------------------------------
@app.post("/api/decks")
async def create_deck(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    approach: str = Form(default="approach3"),
    cards_per_page: int = Form(default=3),
) -> dict[str, Any]:
    if approach not in APPROACHES:
        raise HTTPException(400, f"Unknown approach '{approach}'.")

    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()
    if ext not in files.ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file type '{ext or 'none'}'. In scope: PDF and PPTX (student-owned slides).",
        )

    data = await file.read()
    if not data:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, "File is larger than the configured upload limit.")

    deck_id = files.new_deck_id()
    stored = files.save_upload(deck_id, filename, data)

    try:
        pages = extract(stored)
    except ExtractionError as exc:
        files.remove_deck_files(deck_id)
        raise HTTPException(422, str(exc)) from exc

    assessed = with_quality(pages)
    usable = [page for page, quality in assessed if quality != "empty"]
    if not usable:
        files.remove_deck_files(deck_id)
        raise HTTPException(
            422,
            "No extractable text found. Image-only or scanned slides are out of scope "
            "(enable OCR or upload a digital PDF/PPTX).",
        )

    deck_name = (name or Path(filename).stem).strip() or "Untitled deck"
    db.create_deck(
        deck_id,
        deck_name,
        files.sanitize_filename(filename),
        ext,
        approach,
        meta={
            "original_filename": filename,
            "bytes": len(data),
            # Remembered so "Continue" restores the same settings you chose.
            "cards_per_page": cards_per_page,
        },
    )
    for page, quality in assessed:
        db.add_page(deck_id, page.page_no, page.text, quality, page.meta)

    return {
        "deck": db.get_deck(deck_id),
        "pages": [
            {
                "page_no": p.page_no,
                "quality": quality,
                "chars": len(p.text),
                # The whole page, so the review panel can expand to show it all.
                "text": p.text,
                "preview": p.text[:280],
                "meta": p.meta,
            }
            for p, quality in assessed
        ],
    }


@app.post("/api/decks/{deck_id}/generate")
def generate_cards(deck_id: str, body: GenerateRequest) -> dict[str, Any]:
    deck = db.get_deck(deck_id)
    if not deck:
        raise HTTPException(404, "Deck not found.")

    stored_pages = db.list_pages(deck_id)
    from app.ingestion.extract import SlidePage

    pages = [
        SlidePage(p["page_no"], p["text"], p.get("meta", {}))
        for p in stored_pages
        if p["quality"] != "empty"
    ]
    if not pages:
        raise HTTPException(422, "Deck has no pages with extractable text.")

    started = time.time()
    try:
        cards, report = run_approach(pages, body.approach, body.cards_per_page)
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc

    # Regeneration replaces the previous card set by default, so repeated clicks
    # don't pile up duplicates. Study history for old cards is removed with them.
    replaced = 0
    if body.replace_existing:
        replaced = db.delete_all_cards(deck_id)

    for generated in cards:
        db.add_card(
            {
                "id": files.new_card_id(),
                "deck_id": deck_id,
                "page_no": generated.page_no,
                "question": generated.question,
                "answer": generated.answer,
                "kind": generated.kind,
                "status": generated.status,
                "source_text": generated.source_text,
                "similarity": generated.similarity,
                "meta": generated.meta,
            }
        )

    stored = db.list_cards(deck_id)
    return {
        "cards": stored,
        "replaced": replaced,
        "report": {**report.to_dict(), "duration_s": round(time.time() - started, 2)},
        "stats": db.deck_stats(deck_id),
    }


# ---------------------------------------------------------------------------
# Decks
# ---------------------------------------------------------------------------
@app.get("/api/decks")
def list_decks() -> list[dict[str, Any]]:
    decks = db.list_decks()
    for deck in decks:
        deck["stats"] = db.deck_stats(deck["id"])
    return decks


@app.get("/api/decks/{deck_id}")
def get_deck(deck_id: str, status: str | None = None, page: int | None = None) -> dict[str, Any]:
    deck = db.get_deck(deck_id)
    if not deck:
        raise HTTPException(404, "Deck not found.")
    cards = db.list_cards(deck_id, status)
    if page is not None:
        cards = [c for c in cards if c["page_no"] == page]
    counts = db.page_card_counts(deck_id)
    pages = [
        {
            "page_no": p["page_no"],
            "quality": p["quality"],
            "chars": len(p["text"]),
            "text": p["text"],
            "preview": p["text"][:280],
            "cards": counts.get(p["page_no"], 0),
        }
        for p in db.list_pages(deck_id)
    ]
    return {
        "deck": deck,
        "pages": pages,
        "cards": cards,
        "stats": db.deck_stats(deck_id),
    }


@app.patch("/api/decks/{deck_id}")
def rename_deck(deck_id: str, body: DeckRename) -> dict[str, Any]:
    if not body.name.strip():
        raise HTTPException(400, "Name cannot be empty.")
    if not db.rename_deck(deck_id, body.name.strip()):
        raise HTTPException(404, "Deck not found.")
    return db.get_deck(deck_id) or {}


@app.get("/api/decks/{deck_id}/export.csv")
def export_deck_csv(deck_id: str) -> Response:
    deck = db.get_deck(deck_id)
    if not deck:
        raise HTTPException(404, "Deck not found.")
    content = deck_export.to_csv(db.list_cards(deck_id))
    filename = files.sanitize_filename(deck["name"] or "deck") + ".csv"
    return Response(
        content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/decks/{deck_id}/export.anki.txt")
def export_deck_anki(deck_id: str) -> PlainTextResponse:
    deck = db.get_deck(deck_id)
    if not deck:
        raise HTTPException(404, "Deck not found.")
    content = deck_export.to_anki_tsv(db.list_cards(deck_id), deck["name"])
    filename = files.sanitize_filename(deck["name"] or "deck") + ".anki.txt"
    return PlainTextResponse(
        content,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.delete("/api/decks/{deck_id}")
def delete_deck(deck_id: str) -> dict[str, Any]:
    if not db.delete_deck(deck_id):
        raise HTTPException(404, "Deck not found.")
    files.remove_deck_files(deck_id)
    return {"deleted": True}


@app.post("/api/decks/import")
async def import_deck_csv(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
) -> dict[str, Any]:
    filename = file.filename or "import.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(400, "Import expects a .csv file.")
    raw = await file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "CSV must be UTF-8 encoded.") from None
    try:
        cards = deck_export.parse_csv(text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    deck_id = files.new_deck_id()
    deck_name = (name or Path(filename).stem).strip() or "Imported deck"
    db.create_deck(
        deck_id, deck_name, files.sanitize_filename(filename), ".csv", "import",
        meta={"imported": True, "rows": len(cards)},
    )
    page_numbers = sorted({c["page_no"] for c in cards})
    for page_no in page_numbers:
        db.add_page(deck_id, page_no, "", "sparse", {"imported": True})
    for card in cards:
        db.add_card({"id": files.new_card_id(), "deck_id": deck_id, **card})
    return {"deck": db.get_deck(deck_id), "imported": len(cards)}


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------
@app.patch("/api/cards/{card_id}")
def update_card(card_id: str, body: CardUpdate) -> dict[str, Any]:
    card = db.get_card(card_id)
    if not card:
        raise HTTPException(404, "Card not found.")
    fields = body.model_dump(exclude_none=True)
    if "status" in fields and fields["status"] not in {"accepted", "unverified"}:
        raise HTTPException(400, "Status must be 'accepted' or 'unverified'.")
    if "kind" in fields and fields["kind"] not in {"definition", "formula", "example"}:
        raise HTTPException(400, "Kind must be definition, formula or example.")
    db.update_card(card_id, **fields)
    return db.get_card(card_id) or {}


@app.delete("/api/cards/{card_id}")
def delete_card(card_id: str) -> dict[str, Any]:
    if not db.delete_card(card_id):
        raise HTTPException(404, "Card not found.")
    return {"deleted": True}


@app.post("/api/cards/{card_id}/explain")
def explain_card(card_id: str) -> dict[str, Any]:
    card = db.get_card(card_id)
    if not card:
        raise HTTPException(404, "Card not found.")
    llm = LLMClient()
    if not llm.available:
        raise HTTPException(400, "No LLM configured for explanations.")
    try:
        text = llm.explain(card["question"], card["answer"], card["source_text"])
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc
    return {"explanation": text}


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------
@app.get("/api/decks/{deck_id}/study")
def study_queue(deck_id: str, all_cards: bool = False) -> dict[str, Any]:
    """The due queue for a session.

    `new_limit` caps how many never-seen cards appear at once so a first session
    stays short. `all_cards=true` is the learner explicitly asking to review the
    deck again without that cap: every card in the deck is returned, including
    ones not due yet, so a deck can be drilled repeatedly. Nothing is written to
    the schedule until a grade is submitted.
    """
    if not db.get_deck(deck_id):
        raise HTTPException(404, "Deck not found.")
    if all_cards:
        cards = db.all_study_cards(deck_id)
        return {
            "cards": cards,
            "stats": db.deck_stats(deck_id),
            "uncapped": True,
            "due": len(db.due_cards(deck_id, new_limit=settings.daily_new_card_limit)),
        }
    cards = db.due_cards(deck_id, new_limit=settings.daily_new_card_limit)
    return {
        "cards": cards,
        "stats": db.deck_stats(deck_id),
        "uncapped": False,
        "new_limit": settings.daily_new_card_limit,
    }


@app.post("/api/decks/{deck_id}/cards/bulk")
def bulk_cards(deck_id: str, body: BulkRequest) -> dict[str, Any]:
    if not db.get_deck(deck_id):
        raise HTTPException(404, "Deck not found.")
    if body.action == "accept":
        n = db.bulk_update_status(deck_id, "unverified", "accepted")
    elif body.action == "delete_unverified":
        n = db.bulk_delete(deck_id, "unverified")
    else:  # pragma: no cover - validated by schema
        raise HTTPException(400, "Unknown action.")
    return {"affected": n, "stats": db.deck_stats(deck_id)}


@app.post("/api/cards/{card_id}/review")
def review_card(card_id: str, body: ReviewRequest) -> dict[str, Any]:
    card = db.get_card(card_id)
    if not card:
        raise HTTPException(404, "Card not found.")
    state = db.get_review(card_id)
    updated = scheduler.review(state, body.grade)  # type: ignore[arg-type]
    db.upsert_review(card_id, updated)
    db.log_review(card_id, body.grade)
    return {"state": updated, "stats": db.deck_stats(card["deck_id"])}


@app.get("/api/cards/{card_id}/review")
def get_review(card_id: str) -> dict[str, Any]:
    if not db.get_card(card_id):
        raise HTTPException(404, "Card not found.")
    return {"state": db.get_review(card_id) or scheduler.initial_state()}


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------
@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.exception_handler(ExtractionError)
def extraction_error_handler(_, exc: ExtractionError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=os.environ.get("LA_HOST", "127.0.0.1"),
        port=int(os.environ.get("LA_PORT", "8000")),
        reload=bool(os.environ.get("LA_RELOAD")),
    )
