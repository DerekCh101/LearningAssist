"""Math-aware text normalisation for slide extraction.

PDF/PPTX extraction mangles mathematical notation: `Σ` often arrives as `!` or
`#`, `∈` as `→`, sub/superscripts are flattened, and bullet markers leak into
answers. Cards built from raw text look broken and fail verification, so we
normalise both the source text and any generated answer into a comparable form.

Nothing here "guesses" content: it only maps unambiguous glyph substitutions
that are characteristic of broken symbol-font extraction.
"""
from __future__ import annotations

import re

# Glyph substitutions seen in real slide decks (e.g. COURSE lecture PDFs).
# Order matters: longer/more specific patterns first.
_GLYPH_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"→\s*R\^?\s*([MN])\b"), r"∈ R^\1"),          # ω →RM  ->  ω ∈ R^M
    (re.compile(r"(?<=[\w\)])\s*→\s*(?=[R𝕽])"), " ∈ "),        # generic x →R
    (re.compile(r"⩽|⩾"), ""),                                  # strip odd comparators
    (re.compile(r"(?:(?<=^)|(?<=[\s=(]))\s*!\s*(?=[A-Za-z(\\])"), " Σ "),   # "1 ! i=1"
    (re.compile(r"(?:(?<=^)|(?<=[\s=(]))\s*#\s*(?=[A-Za-z(\\])"), " Σ "),   # "#M i=1"
    (re.compile(r"∥\s*([A-Za-zω]+)\s*∥\s*2\s*;?\s*2"), r"∥\1∥²₂"),
]

# Lines/pieces that are pure extraction junk and should never become answers.
_JUNK_LINE = re.compile(
    r"^\s*(?:"
    r"Image from .*|Figure:.*|"
    r"Instructor.*|.*Internal use.*|.*do NOT distribute.*|"
    r"\d+\s*/\s*\d+\s*|"
    r"(?:COURSE)\s*"
    r")\s*$",
    re.IGNORECASE,
)
_BULLET = re.compile(r"^\s*(?:▶|►|▪|◦|●|■|➢|→)\s*")
_EMPTY_DERIVATION = re.compile(r"^[\s\d\.()\-;:,]*$")


def strip_bullets(text: str) -> str:
    return "\n".join(_BULLET.sub("", line) for line in text.split("\n"))


def strip_running_lines(text: str) -> str:
    """Remove footers/headers (course codes, slide numbers, author lines)."""
    kept = [ln for ln in text.split("\n") if not _JUNK_LINE.match(ln)]
    return "\n".join(kept)


def normalise_math(text: str) -> str:
    out = text
    for pattern, replacement in _GLYPH_RULES:
        out = pattern.sub(replacement, out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out


def clean_span(text: str) -> str:
    """Full cleanup applied to generated answers and source spans."""
    return normalise_math(strip_bullets(strip_running_lines(text))).strip()


_DERIVATION_RESIDUE = re.compile(r"(?i)\bis\s+to\b")


def is_junk_answer(answer: str) -> bool:
    """True when an answer is empty, leftover scaffolding, or a clipped sentence.

    A short factual answer ("It mitigates overfitting.") must survive; only
    fragments such as "i=1 is to", "L := 1 ; i=1" or punctuation-only leftovers
    should be rejected.
    """
    stripped = clean_span(answer)
    if len(stripped) < 3:
        return True
    if _EMPTY_DERIVATION.match(stripped):
        return True
    # Derivation fragments: "... is to ...", "i=1 where xi in R^M and".
    if _DERIVATION_RESIDUE.search(stripped):
        return True
    if re.search(r"\bwhere\b.*\band\s*$", stripped) and len(stripped) < 80:
        return True
    # An answer that is mostly separators carries no content.
    alnum = sum(ch.isalnum() for ch in stripped)
    return alnum / max(len(stripped), 1) < 0.35


_SUBSCRIPT_MAP = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "ᵢ": " i ", "ⱼ": " j ", "ₙ": " n ", "₌": "=",
    "ᴺ": " N ", "ᵀ": " T ", "⁻": "-",
})
_GREEK = {
    "Σ": " sigma ",
    "∑": " sigma ",
    "∈": " in ",
    "∉": " notin ",
    "ω": " omega ",
    "θ": " theta ",
    "λ": " lambda ",
    "α": " alpha ",
    "β": " beta ",
    "∥": " norm ",
    "≤": " <= ",
    "≥": " >= ",
    "≈": " ~= ",
    "≃": " ~= ",
    "−": "-",
    "–": "-",
    "—": "-",
    "×": " * ",
    "·": " * ",
    "√": " sqrt ",
    "∂": " d ",
    "∇": " grad ",
    "∞": " inf ",
}


def to_ascii_math(text: str) -> str:
    """Reduce Unicode/typographic maths to plain ASCII tokens for comparison.

    `Σᵢ₌₁ᴺ (ωᵀxᵢ − yᵢ)²` and `sum from i=1 to N of (omegaT x i - y i)^2` should
    both reduce to roughly the same token bag so verification is spelling-insensitive.
    """
    out = text.translate(_SUBSCRIPT_MAP)
    # Separate concatenated letter runs left behind by subscript folding (xᵢ -> xi).
    out = re.sub(r"([^\x00-\x7f])", r" \1 ", out)
    for glyph, repl in _GREEK.items():
        out = out.replace(glyph, repl)
    # ωT, ω^T, ωᵀ, omegaT and omega^T must all compare equal.
    out = re.sub(r"omega\s*\^?\s*T(?=[A-Za-z]|\b)", "omegat", out)
    # `ωᵀx` vs `ωT x` must yield one token, not "omegat" + "x"/"omegatx".
    out = re.sub(r"\bomegat\s+(?=[A-Za-z])", "omegat", out)
    # `ωTxi` vs `ωᵀxᵢ` differ only in how the subscript index is spaced.
    out = re.sub(r"\bomegat([a-z])\s+(?=[a-z]\b)", r"omegat\1", out)
    # σ(x, 1) style is fine; kill stray spacing introduced above.
    return re.sub(r"\s+", " ", out)


def comparable(text: str) -> str:
    """Reduce text to alphanumeric tokens for similarity comparison."""
    normalised = to_ascii_math(normalise_math(text))
    return " ".join(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", normalised.lower()))
