from app.ingestion.extract import SlidePage
from app.nlp.approaches import run_approach
from app.nlp.generator import LLMCard


class FakeLLM:
    """Stand-in for LLMClient used to test orchestration without network."""

    def __init__(self, per_page=1):
        self.available = True
        self.cache_hits = 0
        self.per_page = per_page
        self.calls: list[list[int]] = []
        self.single_calls = 0

    def generate_cards(self, text, page_no, max_cards=3):  # noqa: D401
        self.single_calls += 1
        return [LLMCard(f"Q{page_no}", text.split(".")[0])]

    def generate_cards_multi(self, page_texts, max_cards=3):
        self.calls.append(sorted(page_texts))
        out = []
        for page_no, text in sorted(page_texts.items()):
            for _ in range(self.per_page):
                # answer copied from the page so verification passes
                out.append((page_no, LLMCard(f"Q{page_no}", text)))
        return out


PAGES = [
    SlidePage(1, "A classifier is a model that assigns inputs to discrete labels."),
    SlidePage(2, "Supervised learning maps inputs to outputs using labelled examples."),
    SlidePage(3, "Gradient descent walks in the direction of steepest descent."),
]


def test_batching_makes_single_llm_call(monkeypatch):
    import app.nlp.approaches as approaches

    monkeypatch.setattr(approaches.settings, "llm_batch_pages", 3)
    llm = FakeLLM()
    cards, report = run_approach(PAGES, "approach2", 1, llm=llm)
    assert len(llm.calls) == 1
    assert report.llm_calls == 1
    assert {c.page_no for c in cards} == {1, 2, 3}


def test_single_page_uses_simple_path(monkeypatch):
    import app.nlp.approaches as approaches

    monkeypatch.setattr(approaches.settings, "llm_batch_pages", 1)
    llm = FakeLLM()
    cards, _ = run_approach(PAGES[:1], "approach2", 1, llm=llm)
    assert len(llm.calls) == 1
    assert {c.page_no for c in cards} == {1}


def test_unknown_page_cards_are_dropped():
    from app.nlp.generator import LLMClient

    class BadLLM(LLMClient):
        available = True

        def __init__(self):  # noqa: D401 - bypass the real client init
            self.cache_hits = 0

        def _chat(self, messages, json_mode=True):
            return '{"cards":[{"page":1,"question":"Q","answer":"A"},' \
                   '{"page":99,"question":"Q2","answer":"B"}]}'

    out = BadLLM().generate_cards_multi({1: "some text", 2: "more text"}, max_cards=2)
    assert [p for p, _ in out] == [1]
