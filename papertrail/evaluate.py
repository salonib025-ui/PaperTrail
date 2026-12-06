"""
Day 4: measure retrieval quality on a hand-written question set (no LLM involved, so it runs in seconds).

questions.json is a list of objects:
  answerable:   {"question": "...", "doc": "paper.pdf", "pages": [12, 13], "answerable": true}
  unanswerable: {"question": "...", "answerable": false}      (the papers do not contain the answer)

Hit Rate@K  = share of answerable questions where a correct passage (right doc AND right page)
              is among the top K results.
MRR         = mean of 1/rank of the first correct passage (0 if it is not in the results).
Threshold sweep shows, for several min_score values, how many answerable questions would still
reach the LLM and how many unanswerable ones would be correctly refused.
"""

import json
from typing import Callable, Dict, List, Optional, Sequence

from papertrail.index import SearchHit

THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40)


def load_questions(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as handle:
        questions = json.load(handle)
    for number, item in enumerate(questions, start=1):
        if not item.get("question"):
            raise ValueError(f"Question {number}: missing 'question'")
        if "answerable" not in item:
            raise ValueError(f"Question {number}: missing 'answerable' (true or false)")
        if item["answerable"] and (not item.get("doc") or not item.get("pages")):
            raise ValueError(f"Question {number}: answerable questions need 'doc' and a non-empty 'pages' list")
    return questions


def first_hit_rank(hits: Sequence[SearchHit], doc: str, pages: Sequence[int]) -> Optional[int]:
    """1-based rank of the first hit from the right document and a right page, or None."""
    for position, hit in enumerate(hits, start=1):
        if hit.chunk.doc == doc and hit.chunk.page in pages:
            return position
    return None


def evaluate(
    questions: Sequence[dict],
    search: Callable[[str], List[SearchHit]],
    ks: Sequence[int] = (1, 3, 5),
    thresholds: Sequence[float] = THRESHOLDS,
) -> Dict:
    records = []
    for item in questions:
        hits = search(item["question"])
        rank = first_hit_rank(hits, item["doc"], item["pages"]) if item["answerable"] else None
        records.append({
            "question": item["question"],
            "answerable": item["answerable"],
            "rank": rank,
            "top_score": hits[0].score if hits else 0.0,
        })

    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    def share(count: int, total: int) -> Optional[float]:
        return count / total if total else None

    hit_rate = {k: share(sum(1 for r in answerable if r["rank"] and r["rank"] <= k), len(answerable)) for k in ks}
    mrr = share(sum(1 / r["rank"] for r in answerable if r["rank"]), len(answerable))
    sweep = [
        {
            "threshold": t,
            "answerable_kept": share(sum(1 for r in answerable if r["top_score"] >= t), len(answerable)),
            "unanswerable_refused": share(sum(1 for r in unanswerable if r["top_score"] < t), len(unanswerable)),
        }
        for t in thresholds
    ]
    return {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "hit_rate": hit_rate,
        "mrr": mrr,
        "sweep": sweep,
        "records": records,
    }
