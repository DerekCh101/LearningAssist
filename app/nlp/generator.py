"""OpenAI-compatible LLM client with strict JSON extraction.

Works with the university endpoint configured in `opencode.json`, with a local
Ollama server (`http://localhost:11434/v1`) or any other compatible API. The
client is optional: when no key/endpoint is available the app degrades to the
rule-based approach.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import settings
from app.nlp.cache import ResponseCache
from app.nlp.prompts import RETRY_SUFFIX, SYSTEM_PROMPT, USER_TEMPLATE


class LLMError(Exception):
    pass


@dataclass
class LLMCard:
    question: str
    answer: str
    kind: str = "definition"


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
_FENCES = re.compile(r"^```(?:json)?|```$", re.MULTILINE)


def parse_json_payload(content: str) -> dict[str, Any]:
    content = content.strip()
    if not content:
        raise ValueError("Empty LLM response")
    stripped = _FENCES.sub("", content).strip()
    for candidate in (stripped, content):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    match = _JSON_BLOCK.search(stripped)
    if match:
        return json.loads(match.group(0))
    raise ValueError("No JSON object found in response")


def _coerce_cards(payload: Any) -> list[LLMCard]:
    if isinstance(payload, dict):
        raw = payload.get("cards", payload.get("flashcards", []))
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = []
    cards: list[LLMCard] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question") or item.get("q") or "").strip()
        a = str(item.get("answer") or item.get("a") or "").strip()
        if not q or not a:
            continue
        kind = str(item.get("kind") or item.get("type") or "definition").lower().strip()
        if kind not in {"definition", "formula", "example"}:
            kind = "definition"
        cards.append(LLMCard(q, a, kind))
    return cards


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        cache: ResponseCache | None = None,
    ):
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.temperature = settings.llm_temperature if temperature is None else temperature
        self.timeout = settings.llm_timeout if timeout is None else timeout
        self.cache = cache if cache is not None else ResponseCache()
        self.cache_hits = 0

    @property
    def available(self) -> bool:
        return bool(self.base_url and self.model)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _cache_key(self, messages: list[dict[str, str]], json_mode: bool) -> str:
        return ResponseCache.make_key(
            {
                "base_url": self.base_url,
                "model": self.model,
                "temperature": self.temperature,
                "json_mode": json_mode,
                "messages": messages,
            }
        )

    def _chat(self, messages: list[dict[str, str]], json_mode: bool = True) -> str:
        key = self._cache_key(messages, json_mode)
        cached = self.cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            )
            if resp.status_code >= 400 and json_mode:
                # Some proxies reject response_format; retry without it.
                payload.pop("response_format", None)
                resp = httpx.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout,
                )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response shape: {data}") from exc
        self.cache.put(key, content, meta={"model": self.model})
        return content

    def generate_cards(self, text: str, page_no: int, max_cards: int = 3) -> list[LLMCard]:
        if not self.available:
            raise LLMError("No LLM endpoint/model configured.")
        user = USER_TEMPLATE.format(page_no=page_no, text=text[:6000], max_cards=max_cards)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        content = self._chat(messages)
        try:
            return _coerce_cards(parse_json_payload(content))
        except (ValueError, json.JSONDecodeError):
            retry = [*messages, {"role": "user", "content": RETRY_SUFFIX}]
            content = self._chat(retry)
            try:
                return _coerce_cards(parse_json_payload(content))
            except (ValueError, json.JSONDecodeError) as exc:
                raise LLMError(f"Could not parse LLM JSON: {content[:200]}") from exc

    def explain(self, question: str, answer: str, source_text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Explain this flashcard in 2-3 sentences, using only the source text.\n"
                    f"Question: {question}\nAnswer: {answer}\n\nSOURCE:\n{source_text[:4000]}"
                ),
            },
        ]
        return self._chat(messages, json_mode=False).strip()
