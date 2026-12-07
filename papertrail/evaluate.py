"""
Day 4: measure retrieval quality on a hand-written question set (no LLM involved, so it runs in seconds).

questions.json is a list of objects:
  answerable:   {"question": "...", "doc": "paper.pdf", "pages": [12, 13], "answerable": true}
  optional "expect": ["90.96", "five-fold|5-fold"] key facts a correct answer must contain ("|" = alternatives)
  optional "also": [{"doc": "other.pdf", "pages": [2]}] when another paper answers it equally well
  unanswerable: {"question": "...", "answerable": false}      (the papers do not contain the answer)

Hit Rate@K  = share of answerable questions where a correct passage (right doc AND right page)
              is among the top K results.
MRR         = mean of 1/rank of the first correct passage (0 if it is not in the results).
Threshold sweep shows, for several min_score values, how many answerable questions would still
reach the LLM and how many unanswerable ones would be correctly refused.
"""

import json
import re
from typing import Callable, Dict, List, Optional, Sequence

from papertrail.generate import Answer  # noqa: F401  (used in type hints)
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


def first_hit_rank(
    hits: Sequence[SearchHit], doc: str, pages: Sequence[int], also: Sequence[dict] = ()
) -> Optional[int]:
    """
    1-based rank of the first hit from a correct document and page, or None.
    `also` lists other places that answer the question equally well: [{"doc": ..., "pages": [...]}].
    """
    correct = [(doc, list(pages))] + [(a["doc"], list(a["pages"])) for a in also]
    for position, hit in enumerate(hits, start=1):
        if any(hit.chunk.doc == d and hit.chunk.page in p for d, p in correct):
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
        rank = first_hit_rank(hits, item["doc"], item["pages"], item.get("also", ())) if item["answerable"] else None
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


def _normalise(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())  # 2,056 -> 2056
    return re.sub(r"[\s\-]+", "", text)


def contains_facts(text: str, expect: Sequence[str]) -> bool:
    """Every fact must appear in the answer. A fact can list variants: "five-fold|5-fold". Hyphens and spaces are ignored."""
    body = _normalise(text)
    return all(any(_normalise(v) in body for v in fact.split("|")) for fact in expect)


def evaluate_answers(questions: Sequence[dict], answer: Callable[[str], "Answer"]) -> Dict:
    """
    End-to-end check with the LLM in the loop. `answer(question)` returns a generate.Answer.

    answerable questions:   answered?  and did the answer cite at least one correct (doc, page)?
    unanswerable questions: was the question refused?
    Note: "cites a correct page" shows where the answer points, not that every claim is supported.
    """
    records = []
    for item in questions:
        try:
            result = answer(item["question"])
        except RuntimeError as error:  # e.g. Ollama stopped: record it and keep going
            records.append({"question": item["question"], "answerable": item["answerable"], "error": str(error)})
            continue
        cited = {(c.doc, c.page) for c in result.citations}
        if item["answerable"]:
            correct = [(item["doc"], list(item["pages"]))] + [(a["doc"], list(a["pages"])) for a in item.get("also", ())]
            cites_correct = any(doc == d and page in pages for doc, page in cited for d, pages in correct)
        else:
            cites_correct = None
        records.append({
            "question": item["question"],
            "answerable": item["answerable"],
            "answered": result.answered,
            "cites_correct": cites_correct,
            "has_facts": contains_facts(result.text, item["expect"]) if item.get("expect") and result.answered else (False if item.get("expect") else None),
            "withheld": bool(result.ungrounded),
            "ungrounded": list(result.ungrounded),
            "invalid_citations": list(result.invalid_citations),
            "miscited": list(getattr(result, "miscited", [])),
            "text": result.text,
        })

    errors = [r for r in records if "error" in r]
    records = [r for r in records if "error" not in r]  # questions that errored are not scored
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    def share(count: int, total: int) -> Optional[float]:
        return count / total if total else None

    with_facts = [r for r in answerable if r["has_facts"] is not None]
    return {
        "errors": errors,
        "n_withheld": sum(r["withheld"] for r in records),
        "n_miscited": sum(bool(r["miscited"]) for r in records),
        "n_fact_checked": len(with_facts),
        "facts_rate": share(sum(bool(r["has_facts"]) for r in with_facts), len(with_facts)),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "answer_rate": share(sum(r["answered"] for r in answerable), len(answerable)),
        "citation_correct_rate": share(sum(bool(r["answered"] and r["cites_correct"]) for r in answerable), len(answerable)),
        "refusal_rate": share(sum(not r["answered"] for r in unanswerable), len(unanswerable)),
        "records": records,
    }
