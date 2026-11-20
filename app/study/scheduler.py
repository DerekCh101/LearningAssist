"""Spaced repetition scheduling (SM-2 lite).

Grades: 'again', 'hard', 'good', 'easy'.
Intervals are in days, `due_at` is a unix timestamp.
"""
from __future__ import annotations

import time
from typing import Any, Literal

Grade = Literal["again", "hard", "good", "easy"]

_QUALITY = {"again": 1, "hard": 3, "good": 4, "easy": 5}
MIN_EASE = 1.3
DAY = 86400.0


def initial_state(now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    return {
        "ease": 2.5,
        "interval_days": 0.0,
        "repetitions": 0,
        "due_at": now,
        "last_reviewed": 0.0,
        "lapses": 0,
    }


def review(state: dict[str, Any] | None, grade: Grade, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    state = dict(state or initial_state(now))
    q = _QUALITY[grade]
    ease = max(MIN_EASE, state["ease"] + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)))
    reps = int(state["repetitions"])
    interval = float(state["interval_days"])
    lapses = int(state.get("lapses", 0))

    if grade == "again":
        reps = 0
        interval = 10.0 / (60 * 24)  # 10 minutes
        lapses += 1
    else:
        if reps == 0:
            interval = {"hard": 0.5, "good": 1.0, "easy": 2.0}[grade]
        elif reps == 1:
            interval = {"hard": 1.0, "good": 3.0, "easy": 5.0}[grade]
        else:
            base = {"hard": 1.2, "good": ease, "easy": ease * 1.3}[grade]
            interval = max(interval + 1, interval * base)
        interval = min(interval, 365.0)
        reps += 1

    return {
        "ease": round(ease, 3),
        "interval_days": round(interval, 4),
        "repetitions": reps,
        "due_at": now + interval * DAY,
        "last_reviewed": now,
        "lapses": lapses,
    }


def is_due(state: dict[str, Any] | None, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    if not state:
        return True
    return float(state.get("due_at", 0)) <= now
