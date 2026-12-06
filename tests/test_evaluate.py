import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.evaluate import evaluate, first_hit_rank, load_questions  # noqa: E402
from papertrail.index import SearchHit  # noqa: E402
from papertrail.ingest import Chunk  # noqa: E402


def hit(rank, doc, page, score):
    return SearchHit(rank=rank, score=score, chunk=Chunk(doc, page, rank, "text"))


def test_first_hit_rank_needs_right_doc_and_page():
    hits = [hit(1, "a.pdf", 3, 0.9), hit(2, "b.pdf", 5, 0.8), hit(3, "a.pdf", 5, 0.7)]
    assert first_hit_rank(hits, "a.pdf", [5]) == 3
    assert first_hit_rank(hits, "b.pdf", [5, 6]) == 2
    assert first_hit_rank(hits, "a.pdf", [99]) is None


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
