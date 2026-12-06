import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.evaluate import evaluate, evaluate_answers, first_hit_rank, load_questions  # noqa: E402
from papertrail.index import SearchHit  # noqa: E402
from papertrail.ingest import Chunk  # noqa: E402


def hit(rank, doc, page, score):
    return SearchHit(rank=rank, score=score, chunk=Chunk(doc, page, rank, "text"))


def test_first_hit_rank_needs_right_doc_and_page():
    hits = [hit(1, "a.pdf", 3, 0.9), hit(2, "b.pdf", 5, 0.8), hit(3, "a.pdf", 5, 0.7)]
    assert first_hit_rank(hits, "a.pdf", [5]) == 3
    assert first_hit_rank(hits, "b.pdf", [5, 6]) == 2
    assert first_hit_rank(hits, "a.pdf", [99]) is None


def test_first_hit_rank_accepts_alternative_answers():
    hits = [hit(1, "b.pdf", 2, 0.9), hit(2, "a.pdf", 7, 0.8)]
    assert first_hit_rank(hits, "a.pdf", [7]) == 2
    assert first_hit_rank(hits, "a.pdf", [7], also=[{"doc": "b.pdf", "pages": [2]}]) == 1


QUESTIONS = [
    {"question": "q1", "doc": "a.pdf", "pages": [1], "answerable": True},
    {"question": "q2", "doc": "a.pdf", "pages": [2], "answerable": True},
    {"question": "q3", "doc": "a.pdf", "pages": [9], "answerable": True},
    {"question": "off topic", "answerable": False},
]

SEARCH = {
    "q1": [hit(1, "a.pdf", 1, 0.6)],                                  # rank 1
    "q2": [hit(1, "b.pdf", 1, 0.5), hit(2, "a.pdf", 2, 0.4)],        # rank 2
    "q3": [hit(1, "b.pdf", 1, 0.3)],                                  # miss
    "off topic": [hit(1, "b.pdf", 1, 0.2)],
}


def test_evaluate_computes_hit_rate_mrr_and_sweep():
    result = evaluate(QUESTIONS, lambda q: SEARCH[q], ks=(1, 3), thresholds=(0.25, 0.45))
    assert result["n_answerable"] == 3 and result["n_unanswerable"] == 1
    assert result["hit_rate"][1] == pytest.approx(1 / 3)
    assert result["hit_rate"][3] == pytest.approx(2 / 3)
    assert result["mrr"] == pytest.approx((1 + 0.5) / 3)
    low, high = result["sweep"]
    assert low["answerable_kept"] == pytest.approx(1.0) and low["unanswerable_refused"] == pytest.approx(1.0)
    assert high["answerable_kept"] == pytest.approx(2 / 3)


def test_load_questions_validates(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([{"question": "x", "answerable": True}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(str(path))
    path.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    assert len(load_questions(str(path))) == 4


def test_evaluate_answers_scores_answers_citations_and_refusals():
    from papertrail.generate import Answer, Citation

    def fake(question):
        if question == "q1":   # answered with a correct citation
            return Answer(question, "x", [], [Citation(1, "a.pdf", 1)], [], True)
        if question == "q2":   # answered but cites the wrong page
            return Answer(question, "x", [], [Citation(1, "a.pdf", 5)], [], True)
        if question == "q3":   # wrongly refused
            return Answer(question, "nope", [], [], [], False)
        return Answer(question, "I could not find this.", [], [], [], False)  # correct refusal

    result = evaluate_answers(QUESTIONS, fake)
    assert result["answer_rate"] == pytest.approx(2 / 3)
    assert result["citation_correct_rate"] == pytest.approx(1 / 3)
    assert result["refusal_rate"] == 1.0


def test_evaluate_answers_skips_questions_that_error():
    from papertrail.generate import Answer, Citation

    def flaky(question):
        if question == "q2":
            raise RuntimeError("Ollama stopped")
        if question == "q1":
            return Answer(question, "x", [], [Citation(1, "a.pdf", 1)], [], True)
        return Answer(question, "I could not find this.", [], [], [], False)

    result = evaluate_answers(QUESTIONS, flaky)
    assert [e["question"] for e in result["errors"]] == ["q2"]
    assert result["n_answerable"] == 2   # q1 and q3; q2 is excluded
    assert result["answer_rate"] == pytest.approx(1 / 2)


def test_contains_facts_ignores_case_hyphens_and_spaces_and_allows_variants():
    from papertrail.evaluate import contains_facts

    assert contains_facts("Five fold cross-validation was used.", ["five-fold|5-fold"])
    assert contains_facts("accuracy 90.96% and 91.53%", ["90.96", "91.53"])
    assert not contains_facts("Random Forest reached 91.67%.", ["90.96"])


def test_contains_facts_ignores_thousands_commas():
    from papertrail.evaluate import contains_facts

    assert contains_facts("It uses 2,056 input dimensions.", ["2056"])
