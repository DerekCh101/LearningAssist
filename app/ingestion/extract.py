"""Slide ingestion: PDF, PPTX and PPT -> list of SlidePage objects.

Only text-based, student-owned documents are in scope. Image-only pages yield no
text and are marked as low quality so downstream steps skip them rather than
invent content.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.config import settings


@dataclass
class SlidePage:
    page_no: int
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def word_count(self) -> int:
        return len(self.text.split())


class ExtractionError(Exception):
    pass


_UUID_JUNK = re.compile(r"^[\s\-_=*•\.·|]+$")


def _clean_text(raw: str) -> str:
    """Normalise whitespace and drop running headers/footers while keeping structure."""
    from app.nlp.mathnorm import strip_running_lines

    lines: list[str] = []
    for line in raw.replace("\r", "\n").split("\n"):
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        if not line:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        if _UUID_JUNK.match(line):
            continue
        lines.append(line)
    joined = "\n".join(lines).strip()
    joined = strip_running_lines(joined)
    # collapse runs of blank lines
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _assess(text: str, meta: dict) -> str:
    """Return a quality label: good | sparse | empty."""
    words = len(text.split())
    if words == 0:
        return "empty"
    if words < settings.min_words_per_page:
        return "sparse"
    if meta.get("image_heavy") and words < 15:
        return "sparse"
    return "good"


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def extract_pdf(path: Path) -> list[SlidePage]:
    try:
        import pymupdf  # type: ignore
    except ImportError:  # pragma: no cover - fallback for older name
        import fitz as pymupdf  # type: ignore

    pages: list[SlidePage] = []
    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # noqa: BLE001
        raise ExtractionError(f"Could not open PDF: {exc}") from exc

    with doc:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            meta: dict = {"width": page.rect.width, "height": page.rect.height}
            images = page.get_images(full=True)
            meta["images"] = len(images)
            meta["image_heavy"] = bool(images) and len(text.split()) < 20

            if settings.enable_ocr and len(text.split()) < settings.min_words_per_page:
                try:
                    ocr_text = page.get_textpage_ocr().extractText()  # type: ignore[attr-defined]
                    if ocr_text and len(ocr_text.split()) > len(text.split()):
                        text = ocr_text
                        meta["ocr"] = True
                except Exception:  # noqa: BLE001 - OCR is optional and best-effort
                    meta["ocr"] = False

            cleaned = _clean_text(text)
            pages.append(SlidePage(idx, cleaned, meta))
    return pages


# ---------------------------------------------------------------------------
# PPTX
# ---------------------------------------------------------------------------
# PowerPoint keeps inserted equations separate from normal text runs, in the
# Office Math namespace. `python-pptx` does not expose them, so they must be
# read from the XML or they vanish without warning.
_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_M_T = f"{{{_M_NS}}}t"
_M_OMATH = f"{{{_M_NS}}}oMath"
_M_FRAC = f"{{{_M_NS}}}f"
_M_NUM = f"{{{_M_NS}}}num"
_M_DEN = f"{{{_M_NS}}}den"
_M_NARY = f"{{{_M_NS}}}nary"
_M_NARYPR = f"{{{_M_NS}}}naryPr"
_M_SUB = f"{{{_M_NS}}}sub"
_M_SUP = f"{{{_M_NS}}}sup"
_M_E = f"{{{_M_NS}}}e"


def _omml_to_text(node) -> str:
    """Flatten an Office Math fragment into plain readable text.

    Fractions become "(num)/(den)" so a card never reads like "L = 1N".
    Everything else is the equation's own characters in order.
    """
    if node.tag == _M_FRAC:
        num = node.find(_M_NUM)
        den = node.find(_M_DEN)
        num_text = _omml_to_text(num).strip() if num is not None else ""
        den_text = _omml_to_text(den).strip() if den is not None else ""
        return f"({num_text})/({den_text})"
    if node.tag == _M_NARY:
        # Summations store their symbol as an attribute, not as text.
        op = node.find(_M_NARYPR)
        symbol = op.get(f"{{{_M_NS}}}chr") if op is not None else None
        symbol = symbol or "∑"
        body = "".join(_omml_to_text(child) for child in node if child.tag == _M_E)
        sub = node.find(_M_SUB)
        sup = node.find(_M_SUP)
        limits = ""
        if sub is not None:
            limits += _omml_to_text(sub).strip()
        if sup is not None:
            limits += "=" + _omml_to_text(sup).strip()
        return f"{symbol}<{limits}> {body}" if limits else f"{symbol} {body}"
    if node.tag == _M_T:
        return node.text or ""
    return "".join(_omml_to_text(child) for child in node)


def _extract_pptx_equations(paragraph) -> str:
    """Return the Office Math equations inside one paragraph, as text."""
    equations = []
    for el in paragraph._p.iter(_M_OMATH):
        text = _omml_to_text(el).strip()
        if text:
            equations.append(text)
    return " ".join(equations)


def _extract_pptx_shapes(shapes, out: list[str]) -> None:
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            _extract_pptx_shapes(shape.shapes, out)
            continue
        if getattr(shape, "has_text_frame", False):
            for para in shape.text_frame.paragraphs:
                text = "".join(run.text for run in para.runs) or para.text
                # An equation-only paragraph has no runs at all, so this is
                # often the only text the paragraph has.
                equations = _extract_pptx_equations(para)
                text = " ".join(part for part in (text.strip(), equations) if part)
                if text:
                    out.append(text)
        if getattr(shape, "has_table", False):
            for row in shape.table.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    out.append(" | ".join(cells))


def extract_pptx(path: Path) -> list[SlidePage]:
    from pptx import Presentation

    try:
        prs = Presentation(path)
    except Exception as exc:  # noqa: BLE001
        raise ExtractionError(f"Could not open PPTX: {exc}") from exc

    pages: list[SlidePage] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        _extract_pptx_shapes(slide.shapes, parts)

        notes = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = (slide.notes_slide.notes_text_frame.text or "").strip()

        text = _clean_text("\n".join(parts))
        meta = {"notes": notes, "images": sum(1 for s in slide.shapes if s.shape_type == 13)}
        meta["image_heavy"] = bool(meta["images"]) and len(text.split()) < 15
        pages.append(SlidePage(idx, text, meta))

    if not pages:
        raise ExtractionError("No slides found in presentation.")
    return pages


# ---------------------------------------------------------------------------
# PPT (legacy binary) - out of primary scope, try libreoffice if available
# ---------------------------------------------------------------------------
def extract_ppt(path: Path) -> list[SlidePage]:
    import shutil
    import subprocess
    import tempfile

    soffice = shutil.which("libreoffice") or shutil.which("soffice")
    if not soffice:
        raise ExtractionError(
            "Legacy .ppt files need LibreOffice to convert. Please save as .pptx or PDF."
        )
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pptx", "--outdir", tmp, str(path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
        )
        converted = list(Path(tmp).glob("*.pptx"))
        if not converted:
            raise ExtractionError("LibreOffice could not convert the .ppt file.")
        return extract_pptx(converted[0])


def extract(path: Path | str) -> list[SlidePage]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        pages = extract_pdf(path)
    elif ext == ".pptx":
        pages = extract_pptx(path)
    elif ext == ".ppt":
        pages = extract_ppt(path)
    else:
        raise ExtractionError(f"Unsupported file type: {ext}")
    return pages


def with_quality(pages: list[SlidePage]) -> list[tuple[SlidePage, str]]:
    return [(p, _assess(p.text, p.meta)) for p in pages]
