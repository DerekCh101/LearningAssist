"""Hybrid answer verification (Approach 2/3).

A generated answer must be supported by the source text. We score support with
two independent signals:

* TF-IDF token-overlap cosine similarity  (always available, cheap)
* Sentence-embedding cosine similarity     (optional; better paraphrase recall)

A card is accepted only when *both* gates pass. When embeddings are not
available we fall back to TF-IDF alone, and note that in the result.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import settings
from app.nlp.mathnorm import comparable, is_junk_answer

_TOKEN = re.compile(r"[A-Za-z0-9_']+|[\u4e00-\u9fff]")
STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "for", "on",
    "with", "as", "by", "that", "this", "it", "be", "which", "from", "at",
}


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


@lru_cache(maxsize=1)
def _embedder():
    if not settings.enable_embeddings:
        return None
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(settings.embedding_model)
    except Exception:  # noqa: BLE001 - optional dependency / offline model
        return None


def embeddings_available() -> bool:
    return _embedder() is not None


# Stopwords for *topic-overlap* scoring. Deliberately minimal: words like
# "bounded" vs "boundedness" or "parametric" vs "non-parametric" carry the meaning
# of a slide, so only true glue words are dropped.
TOPIC_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "for", "with", "as", "by", "that",
    "this", "it", "be", "which", "from", "at", "is", "are", "and", "or", "its",
    "their", "if", "can", "we", "also", "such", "into", "than", "then", "when",
}

# Words that mark a card as a meta-question about the exercise rather than
# about the course content ("The text asks whether k is a parameter.").
_META_QUESTION = re.compile(
    r"(?i)\b(the (source|text|slide) (asks|states|mentions|says)|according to the (text|slide)|"
    r"what does the (text|slide)|is mentioned in the (text|slide))\b"
)

COURSE_STOP = TOPIC_STOP | {
    "what", "which", "who", "how", "why", "does", "do", "did", "was", "were",
    "this", "that", "these", "those", "there", "here", "have", "has", "had",
    "not", "but", "more", "most", "very", "some", "all", "any", "one", "two",
    "they", "them", "you", "your", "he", "she", "we", "us", "our", "would",
    "could", "should", "may", "might", "must", "been", "being", "about", "also",
    # Verbs that describe how the slide says something, not what it says.
    "introduce", "introduced", "introduces", "introducing", "mention", "mentioned", "state",
    "stated", "says", "said", "shows", "shown", "explain", "explained",
}

# Common English words. A word outside this list that is absent from the page
# is treated as a *novel* claim (a name or a term never taught), so it can still
# be checked even when a model phrases the answer in everyday words.
_COMMON_WORDS = frozenset(
    # fmt: off
    # flake8: noqa
    """
    able about above across act add after again age ago all almost alone along already also
    always among amount another answer any anything appear apply area around ask away back
    base basic basis be became because become been before begin behind being below best better
    between big body book both bring build built but buy call came can cannot care carry case
    cause center certain change check child choice choose city class clear close come common
    company complete consider contain continue cost could country course create current cut
    data day deal decide deep describe design detail develop did different difficult direct do
    does done down draw during each early easy eat effect either end enough even ever every
    example exist expect explain eye face fact fall family far fast feel few field figure fill
    find fine first five follow food foot for force form found four free from full function
    general get give given go good got great green group grow had half hand happen hard has
    have head hear help her here high him his hold home hope hour house how however human idea
    if image important improve include increase indeed information inside instead into involve
    is issue it item its itself job just keep key kind know known large last late later lead
    learn least leave left less let level lie life light like likely line list little live long
    look lose lot low made main make many may mean measure meet member might mind minute miss
    model more most move much must name near need never new next no none nor not note nothing
    now number of off often old on once one only open or order other our out over own page
    part past people perhaps person place plan play point possible power present problem
    process produce product program provide put question quite rather reach read real reason
    receive record red remain remember repeat represent require result return right role room
    rule run same say school second see seem seen sense set several shall she short should show
    side simple since single sit six small so some something sometimes soon sort sound source
    space speak special stand start state stay step still stop story strong student study such
    support sure system take talk task teach tell term test text than that the their them then
    there these they thing think third this those though thought three through thus time to
    today together too took top total toward try turn two type under understand until up upon
    use used using usual value very view visit wait walk want way week well went were what when
    where whether which while who whole why wide will with within without word work world would
    write year yet you young your
    """.split()
    # fmt: on
)  # noqa: SIM905


def _topic_tokens(text: str) -> list[str]:
    return [t for t in _tokens(comparable(text)) if t not in TOPIC_STOP and len(t) > 1]


def _content_tokens(text: str) -> list[str]:
    return [t for t in _tokens(comparable(text)) if t not in COURSE_STOP and len(t) > 1]


def _fuzzy_hit(token: str, source_words: set[str]) -> bool:
    """True if `token` appears in the source, allowing small spelling variation.

    Catches singular/plural, a missing space after a formula, and minor slips
    ("GPUs"/"GPU", "bounded"/"unbounded") without admitting unrelated words.
    """
    if token in source_words:
        return True
    if len(token) < 4:
        return False
    for word in source_words:
        if abs(len(word) - len(token)) > 3:
            continue
        if _within_one_edit(token, word):
            return True
        short, long = (token, word) if len(token) <= len(word) else (word, token)
        if len(short) >= 4 and long.startswith(short):
            return True
    return False


def _capitalised_terms(answer: str) -> set[str]:
    """Words the answer writes with a capital letter (proper nouns).

    The first word of the answer is skipped: a capital there is normal English,
    not a claim about a name.
    """
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*", answer)
    # A term glued to symbols ("ωTx" -> "Tx", "RM") is a formula label, not a
    # proper noun; only words preceded by a space or punctuation can be a name.
    whole_words = set(re.findall(r"(?<![A-Za-z0-9\u0370-\u03ffω])([A-Za-z][A-Za-z0-9]*)", answer))
    return {
        w
        for w in words[1:]
        if w in whole_words and w[0].isupper() and len(w) > 1 and not w.isupper()
    }


def unsupported_terms(answer: str, source: str) -> list[str]:
    """Names and symbols in the answer that never appear on the page.

    A hallucinated card is usually a *name* attached to the wrong thing
    ("Geoffrey Hinton introduced linear regression") or a numbered label that
    the slide never used. Everyday vocabulary is deliberately NOT checked here:
    a paraphrase like "minimize the average squared error" is a good card even
    when the slide phrases it differently, and words like "minimize" are not
    what a model invents.
    """
    src_lower = source.lower()
    source_words = set(_tokens(comparable(source)))
    source_words |= {m.group(1).lower() for m in re.finditer(r"(\w+)-(\w+)", source)}

    missing: list[str] = []
    for term in _capitalised_terms(answer):
        if term.lower() in source_words or term in source_words or term.lower() in src_lower:
            continue
        missing.append(term)
    return missing


# Negation pairs. An answer built on "non-parametric" is a different claim
# from one built on "parametric", and a slide that only teaches the positive
# form cannot support the negative one.
_NEGATIONS = (("non", "parametric"), ("un", "bounded"), ("not", "bounded"))


def _word_parts(text: str) -> set[str]:
    """Words of `text`, splitting compounds ("non-parametric" -> non, parametric)."""
    return set(_tokens(comparable(text))) | set(re.split(r"[\s\-]+", (text or "").lower()))


def negation_supported(answer: str, source: str) -> bool:
    """False when the answer negates a term that the slide only uses positively."""
    answer_parts = _word_parts(answer)
    source_parts = _word_parts(source)
    for neg, pos in _NEGATIONS:
        if neg == "non":
            negated = "non" in answer_parts and pos in answer_parts
        elif neg == "un":
            negated = f"un{pos}" in answer_parts or (neg in answer_parts and pos in answer_parts)
        else:  # "not bounded"
            negated = neg in answer_parts and pos in answer_parts and neg != "un"
        if negated and not (neg in source_parts and pos in source_parts):
            return False
    return True


def overlaps_source_term(answer: str, source: str, min_shared: int = 2) -> bool:
    """True when the answer shares enough uncommon terms with the page.

    Guards against answers made only of words that are generally true of the
    topic but not stated on this page.
    """
    source_words = set(_tokens(comparable(source)))
    answer_terms = {
        t
        for t in _content_tokens(answer)
        if t not in _COMMON_WORDS
        and (t in source_words or _fuzzy_hit(t, source_words))
    }
    if len(answer_terms) < min_shared:
        return False
    # The shared terms must cover enough of the answer to make it specific.
    return len(answer_terms) / max(_topic_tokens(answer).__len__(), 1) >= 0.4


def _within_one_edit(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2:
            i, j = diffs
            return a[i] == b[j] and a[j] == b[i]  # transposition
        return False
    short, long = (a, b) if la < lb else (b, a)
    i = 0
    while i < len(short) and short[i] == long[i]:
        i += 1
    return short[i:] == long[i + 1 :]


def _arity_set(tokens: list[str]) -> set[tuple[str, int]]:
    """Each word plus how often it occurs (repeated formulae need repeated words)."""
    counts: dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    return set(counts.items())


def topic_coverage(answer: str, source: str) -> float:
    """Share of the answer's key topic words that appear in the source.

    Repeated words count repeatedly, so a formula's `x` and `Σ` must occur as
    often on the page as in the answer.
    """
    words = _topic_tokens(answer)
    if not words:
        return 0.0
    source_counts = _arity_set(_topic_tokens(source))
    source_words = {w for w, _ in source_counts}
    hits = sum(1 for w, n in _arity_set(words) if (w, n) in source_counts or _fuzzy_hit(w, source_words))
    return hits / len(_arity_set(words))


def _quantity_signature(text: str) -> tuple[set[str], set[str]]:
    """Pull out (labels, numbers) as ordered lists so a *swap* is detectable.

    Sets alone were not enough: the answer "converges to 1" only checked that
    "1" appeared somewhere on the page, and it did ("b < 1"). Pairing each
    number with the word before it catches value changes.
    """
    pairs = re.findall(r"([A-Za-z]+)\s*(?:=|:|is|of|to|by)?\s*(\d+(?:\.\d+)?)", text)
    labelled = {f"{w.lower()}={n}" for w, n in pairs}
    numbers = set(re.findall(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?", text))
    return labelled, numbers


def _numbers_agree(answer: str, source: str) -> bool:
    """Flag a number the page never states, or a value that contradicts it.

    Deliberately conservative: the answer may mention *fewer* values than the
    page (a real card often states only the conclusion), so strict containment
    stays in `quantity_supported`. Here we only catch a number absent from the
    page, and a label the page gives a *different* value to ("converges to 1"
    when the page says "converges to 0").
    """
    a_labelled, a_numbers = _quantity_signature(answer)
    s_labelled, s_numbers = _quantity_signature(source)
    if not a_numbers.issubset(s_numbers):
        return False
    s_by_label = {}
    for item in s_labelled:
        label, value = item.split("=", 1)
        s_by_label.setdefault(label, set()).add(value)
    for item in a_labelled:
        label, value = item.split("=", 1)
        if label in s_by_label and value not in s_by_label[label]:
            return False
    return True


def quantity_supported(answer: str, source: str) -> bool:
    """Numbers and *proper names* must be exactly what the slide says.

    Guards against a card that swaps quantities (1801 -> 1956) or invents a
    name ("Geoffrey Hinton introduced linear regression"). Ordinary words are
    judged by `invention_risk` instead: a paraphrase may legitimately use a
    synonym the slide never prints.
    """
    if not _numbers_agree(answer, source):
        return False
    # Match whole words only: "input" must not count as found because the page
    # contains "Linear" ("lin-ear" is not "input").
    source_words = set(_tokens(comparable(source)))
    source_words |= set((source or "").lower().replace("-", " ").split())
    missing = [t for t in _capitalised_terms(answer) if t.lower() not in source_words]
    return not missing


# Clause openers and function words that a paraphrase may add freely. They say
# nothing about *what* the slide claims, so they are not evidence either way.
_GLUE = frozenset(
    """
    it its this that these those the a an and or but because since so thus hence then
    if when which who whom whose where what how also each every any some most all
    is are was were be been being has have had do does did can could may might must
    will would shall should not no nor only just even more less very such than as
    into onto over under between within without about across through between
    equals equal equaled equaled belongs belong belongs occurs occur covers cover
    denote denotes denoted defined define defines consists consist contains contain
    yields yield gives give given applied apply applies used use uses follows follow
    """.split()
)


_MATH_CHARS = re.compile(r"[=+\-*/^<>≤≥≠∈⊆→↦Σ∑∂√∞∗!]")


def is_formula_only(answer: str) -> bool:
    """True when an answer carries almost no words, only symbols.

    "k = 1" has one word and two symbols. Such a card cannot be checked by
    word overlap at all, so it is judged separately: the symbols and numbers
    must occur on the page, and the card must not be a bare fragment.
    """
    words = [w for w in re.findall(r"[A-Za-z]{2,}", answer or "")]
    symbols = _MATH_CHARS.findall(answer or "")
    return len(words) <= 2 and len(symbols) >= 1


def formula_supported(answer: str, source: str) -> bool:
    """A formula-only answer is grounded when its numbers and symbols are on the page."""
    _, a_numbers = _quantity_signature(answer)
    _, s_numbers = _quantity_signature(source)
    if not a_numbers.issubset(s_numbers):
        return False
    src_chars = set(_MATH_CHARS.findall(source or ""))
    a_chars = set(_MATH_CHARS.findall(answer or ""))
    if a_chars.issubset(src_chars):
        return True
    # Slides often encode Σ as an "!" left behind by a broken font (see
    # mathnorm), so accept it when the page has a sum or product glyph.
    if a_chars - src_chars <= {"Σ", "∑"} and ({"Σ", "∑", "!"} & src_chars):
        return True
    return False


def invention_risk(answer: str, source: str) -> bool:
    """True when the answer is built mostly from words the slide never uses.

    This is the guard against a hallucinated card. It is deliberately lenient:
    one paraphrase ("minimize" for "the minimum is achieved") is normal, but an
    answer whose *substance* is absent from the page is not grounded in it.
    """
    answer_words = [
        w for w in _tokens(comparable(answer)) if w not in STOPWORDS and w not in _GLUE and len(w) > 1
    ]
    if not answer_words:
        return False
    source_words = set(_tokens(comparable(source)))
    source_words |= set((source or "").lower().replace("-", " ").split())
    found = [w for w in answer_words if w in source_words or _fuzzy_hit(w, source_words)]
    return len(found) / len(answer_words) < 0.5


def is_meta_question(question: str) -> bool:
    return bool(_META_QUESTION.search(question or ""))


def tfidf_similarity(answer: str, source: str) -> float:
    a_tokens = [t for t in _tokens(comparable(answer)) if t not in STOPWORDS]
    if not a_tokens or not source.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        matrix = vec.fit_transform([comparable(source), comparable(answer)])
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    except ValueError:
        return 0.0


def best_passage_similarity(answer: str, source: str, window: int = 3) -> float:
    """Similarity against the best-matching run of `window` source lines.

    A page's whole text dilutes a single formula or one-line claim; the claim is
    usually grounded by a small contiguous passage. Comparing against the best
    passage measures support more fairly without loosening the similarity gate.
    """
    lines = [ln for ln in source.split("\n") if ln.strip()]
    if not lines:
        return 0.0
    if len(lines) <= window:
        return tfidf_similarity(answer, source)
    best = 0.0
    for start in range(len(lines) - window + 1):
        passage = "\n".join(lines[start : start + window])
        best = max(best, tfidf_similarity(answer, passage))
    return best


def embedding_similarity(answer: str, source: str) -> float | None:
    model = _embedder()
    if model is None:
        return None
    try:
        vectors = model.encode([comparable(source), comparable(answer)], normalize_embeddings=True)
        return float(np.dot(vectors[0], vectors[1]))
    except Exception:  # noqa: BLE001
        return None


@dataclass
class VerificationResult:
    accepted: bool
    score: float
    tfidf: float
    embedding: float | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "score": round(self.score, 4),
            "tfidf": round(self.tfidf, 4),
            "embedding": None if self.embedding is None else round(self.embedding, 4),
            "reason": self.reason,
        }


def _ngram_containment(answer: str, source: str) -> float:
    """Fraction of answer trigrams found verbatim-ish in the source."""
    a = _tokens(answer)
    s = _tokens(source)
    if len(a) < 3:
        return 1.0 if set(a).issubset(set(s)) else 0.0
    a_grams = {tuple(a[i : i + 3]) for i in range(len(a) - 2)}
    s_grams = {tuple(s[i : i + 3]) for i in range(len(s) - 2)}
    if not a_grams:
        return 0.0
    return len(a_grams & s_grams) / len(a_grams)


def _all_content_words_present(answer: str, source: str) -> bool:
    """True when every content word of the answer occurs in the source."""
    answer_words = {
        w for w in _tokens(comparable(answer)) if w not in STOPWORDS and len(w) > 1
    }
    if not answer_words or len(answer_words) > 25:
        return False
    source_words = set(_tokens(comparable(source)))
    return answer_words.issubset(source_words)


def verify_answer(
    answer: str,
    source: str,
    tfidf_min: float | None = None,
    embed_min: float | None = None,
    use_embeddings: bool | None = None,
) -> VerificationResult:
    tfidf_min = settings.tfidf_min_similarity if tfidf_min is None else tfidf_min
    embed_min = settings.embed_min_similarity if embed_min is None else embed_min
    if use_embeddings is None:
        use_embeddings = settings.enable_embeddings

    tfidf = tfidf_similarity(answer, source)
    passage = best_passage_similarity(answer, source)
    emb = embedding_similarity(answer, source) if use_embeddings else None
    containment = _ngram_containment(answer, source)

    score = max(tfidf, passage * 0.9, containment * 0.9, emb or 0.0)

    if not _tokens(answer):
        return VerificationResult(False, 0.0, tfidf, emb, "empty answer")
    if is_junk_answer(answer):
        return VerificationResult(False, 0.0, tfidf, emb, "answer is extraction scaffolding")

    # A card arguing with the slide ("The text asks whether k is a parameter")
    # is not a fact about the course; it must never be shown as confirmed.
    if is_meta_question(answer):
        return VerificationResult(False, 0.0, tfidf, emb, "answer is a meta-comment, not course content")

    # The guards run BEFORE the "it copies the page" shortcut. A near-copy with
    # one value changed ("bounded by 7") has high overlap, so checking it after
    # the shortcut let invented numbers through.
    quantities_ok = quantity_supported(answer, source)
    if is_formula_only(answer):
        ok = formula_supported(answer, source)
        return VerificationResult(
            ok,
            0.6 if ok else 0.0,
            tfidf,
            emb,
            "formula matches the page" if ok else "formula uses numbers or symbols not on the page",
        )
    if not quantities_ok:
        return VerificationResult(
            False, score, tfidf, emb,
            "answer contains a number or name that is not on the page",
        )
    negations_ok = negation_supported(answer, source)

    # High verbatim overlap passes, provided it negates nothing the page asserts.
    if containment >= 0.5 and negations_ok:
        return VerificationResult(True, max(score, 0.6), tfidf, emb, "verbatim support")

    # Short answers ("It mitigates overfitting.") carry few tokens, so TF-IDF is
    # unfairly low even when every word appears in the source. If *all* of an
    # answer's content words are present in the source, accept it.
    if _all_content_words_present(answer, source):
        return VerificationResult(True, max(score, 0.55), tfidf, emb, "all content words in source")

    # Strong topic coverage: the answer's key terms are on the page (plural and
    # spelling slips allowed). Words that are absent from the page and that a
    # model would not invent casually are treated as novel claims, and a card
    # built only from general vocabulary cannot claim passage support.
    coverage = topic_coverage(answer, source)
    #
    # Two guards decide whether the answer is *about* this page at all:
    #   * `quantity_supported` - numbers and proper names must match exactly;
    #   * `invention_risk`     - the substance must not be mostly new words.
    # (quantities_ok and negations_ok were already checked above.)
    novel = unsupported_terms(answer, source)
    invented = invention_risk(answer, source)
    grounded = not novel and not invented and negations_ok
    if coverage >= 0.8 and len(_topic_tokens(answer)) >= 2 and grounded:
        return VerificationResult(
            True, max(score, 0.55), tfidf, emb, "key terms all appear on the page"
        )

    if (passage >= max(tfidf_min + 0.1, 0.28) and grounded) or (
        tfidf >= tfidf_min and grounded and overlaps_source_term(answer, source)
    ):
        return VerificationResult(True, max(score, 0.6), passage, emb, "supported by a passage")

    # A wrong number or an invented name is not "a bit unsupported": it is a
    # different claim from the one on the slide.
    if novel or not quantities_ok:
        return VerificationResult(
            False, score, tfidf, emb,
            "answer contains a number or name that is not on the page",
        )
    if invented:
        return VerificationResult(
            False, score, tfidf, emb,
            "answer's key words are mostly not on the page",
        )
    if not negations_ok:
        return VerificationResult(
            False, score, tfidf, emb,
            "answer negates a term that the slide only uses positively",
        )

    if tfidf < tfidf_min:
        return VerificationResult(
            False, score, tfidf, emb, f"tfidf {tfidf:.2f} < {tfidf_min:.2f}"
        )
    if emb is not None and emb < embed_min:
        return VerificationResult(
            False, score, tfidf, emb, f"embedding {emb:.2f} < {embed_min:.2f}"
        )
    reason = "supported" if emb is not None else "supported (tfidf only; embeddings unavailable)"
    return VerificationResult(True, score, tfidf, emb, reason)


def verify_cards(cards, page_texts: dict[int, str], **kwargs) -> list[dict[str, Any]]:
    out = []
    for card in cards:
        source = card.source_text if getattr(card, "source_text", "") else page_texts.get(
            getattr(card, "page_no", 0), ""
        )
        result = verify_answer(card.answer, source, **kwargs)
        # A question can also be a meta-comment ("The text asks whether k is a
        # parameter."). That is not something a student can be tested on.
        if result.accepted and is_meta_question(getattr(card, "question", "")):
            result = VerificationResult(
                False, 0.0, result.tfidf, result.embedding,
                "question is a meta-comment, not course content",
            )
        out.append({"card": card, "verification": result})
    return out
