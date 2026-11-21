"""Prompt templates for grounded flashcard generation.

The LLM is only ever given the text of a single page/segment and must answer
from that text alone. The output is strict JSON so it can be parsed and
verified.
"""
from __future__ import annotations

SYSTEM_PROMPT = """You are a study assistant that turns lecture-slide text into flashcards.

STRICT RULES:
1. Use ONLY the provided SOURCE TEXT. Do not add outside knowledge.
2. Every answer must be directly supported by the source. If unsure, do not create a card.
3. Questions must be self-contained (a student should understand them without the slide).
4. Keep answers short and factual (a phrase or one or two sentences).
5. Prefer definitions, key formulas and worked examples. Skip titles, agendas, "thank you", page numbers.
6. If the text contains nothing worth testing, return an empty cards list.

Return ONLY valid JSON with this shape:
{"cards": [{"question": "...", "answer": "...", "kind": "definition|formula|example"}]}
"""

USER_TEMPLATE = """SOURCE TEXT (page {page_no}):
\"\"\"
{text}
\"\"\"

Create at most {max_cards} flashcards. Remember: only use the source text above.
Keep each answer grammatical and self-contained: never start with "with", "where", "and", "then" or a stray symbol, and never quote the author, course code or slide number."""

RETRY_SUFFIX = """

Your previous output could not be parsed as JSON. Return ONLY the JSON object,
with no markdown fences and no commentary."""

MULTI_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    '{"cards": [{"question": "...", "answer": "...", "kind": "definition|formula|example"}]}',
    '{"cards": [{"page": 1, "question": "...", "answer": "...", '
    '"kind": "definition|formula|example"}]}',
) + "\nEach card MUST include the `page` number of the source text it came from."

MULTI_USER_TEMPLATE = """You are given the source text of several pages, each preceded by
a PAGE marker. Create at most {max_cards} flashcards PER PAGE, only from that page's text.

{pages}

Cross-page questions are NOT allowed. Return the JSON object described in the system prompt."""
