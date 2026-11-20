import time

from app.study.scheduler import initial_state, is_due, review


def test_new_card_is_due():
    state = initial_state()
    assert is_due(state)


def test_good_increases_interval_and_ease():
    now = time.time()
    state = initial_state(now)
    state = review(state, "good", now)
    assert state["repetitions"] == 1
    assert state["interval_days"] >= 1
    assert state["due_at"] > now


def test_again_resets_and_records_lapse():
    now = time.time()
    state = review(initial_state(now), "good", now)
    state = review(state, "again", now + 86400)
    assert state["repetitions"] == 0
    assert state["lapses"] == 1
    assert state["interval_days"] < 1


def test_easy_longer_than_hard():
    now = time.time()
    s0 = review(initial_state(now), "good", now)
    hard = review(s0, "hard", now + 86400)
    easy = review(s0, "easy", now + 86400)
    assert easy["interval_days"] > hard["interval_days"]


def test_ease_floor():
    now = time.time()
    state = initial_state(now)
    for _ in range(10):
        state = review(state, "again", now)
    assert state["ease"] >= 1.3
