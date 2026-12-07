"""
End-to-end evaluation: retrieval + LLM answer + citations, over eval/questions.json.
Needs the Ollama app running. Takes a few minutes (one LLM call per question).

    python scripts/evaluate_answers.py --model gemma3:4b
    python scripts/evaluate_answers.py --mode rerank --min-score 0.30
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.evaluate import evaluate_answers, load_questions  # noqa: E402
from papertrail.generate import DEFAULT_LLM, Answer, Citation, OllamaClient, ask  # noqa: E402
from papertrail.index import PaperIndex, SentenceTransformerEmbedder  # noqa: E402
from papertrail.retrieve import CrossEncoderReranker, HybridRetriever  # noqa: E402


def pct(value):
    return "n/a" if value is None else f"{value * 100:.0f}%"


def main():
    parser = argparse.ArgumentParser(description="End-to-end evaluation of PaperTrail")
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--index", default="data/index")
    parser.add_argument("--model", default=DEFAULT_LLM)
    parser.add_argument("--mode", choices=["dense", "hybrid", "rerank"], default="hybrid")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.25)
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for one LLM answer")
    parser.add_argument("--cache", default="eval/.answers_cache.json",
                        help="finished answers are saved here so an interrupted run can resume")
    parser.add_argument("--fresh", action="store_true", help="ignore and overwrite the cache (use after code changes)")
    args = parser.parse_args()

    try:
        questions = load_questions(args.questions)
        index = PaperIndex.load(args.index, SentenceTransformerEmbedder())
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))

    searcher = index
    if args.mode != "dense":
        searcher = HybridRetriever(index, reranker=CrossEncoderReranker() if args.mode == "rerank" else None)
    llm = OllamaClient(model=args.model, timeout=args.timeout)

    cache_path = Path(args.cache)
    cache = {}
    if cache_path.exists() and not args.fresh:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    settings = f"{args.model}|{args.mode}|{args.k}|{args.min_score}"

    done = [0]

    def answer(question):
        done[0] += 1
        key = f"{settings}|{question}"
        if key in cache:
            print(f"[{done[0]}/{len(questions)}] (cached) {question}", flush=True)
            saved = cache[key]
            return Answer(question, saved["text"], [], [Citation(**c) for c in saved["citations"]],
                          saved["invalid"], saved["answered"],
                          saved.get("ungrounded", []), saved.get("withheld", ""), saved.get("miscited", []))
        print(f"[{done[0]}/{len(questions)}] {question}", flush=True)
        result = ask(question, searcher, llm, k=args.k, min_score=args.min_score)
        cache[key] = {
            "text": result.text, "answered": result.answered, "invalid": result.invalid_citations,
            "ungrounded": result.ungrounded, "withheld": result.withheld, "miscited": result.miscited,
            "citations": [{"number": c.number, "doc": c.doc, "page": c.page} for c in result.citations],
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        return result

    def answer_with_retry(question):
        try:
            return answer(question)
        except RuntimeError as error:
            print(f"    problem: {error}\n    retrying once in 10 seconds...", flush=True)
            time.sleep(10)
            done[0] -= 1
            return answer(question)

    start = time.time()
    result = evaluate_answers(questions, answer_with_retry)
    seconds = time.time() - start

    print(f"\nMode: {args.mode}   Model: {args.model}   min_score: {args.min_score}   ({seconds / len(questions):.1f}s per question)")
    print(f"Answerable: {result['n_answerable']}   Unanswerable: {result['n_unanswerable']}\n")
    print(f"Answered (answerable questions)          {pct(result['answer_rate'])}")
    print(f"Answered AND cited a correct page        {pct(result['citation_correct_rate'])}")
    print(f"Contained the expected facts ({result['n_fact_checked']} checked) {pct(result['facts_rate'])}")
    print(f"Answers withheld for ungrounded figures   {result['n_withheld']} of {len(result['records'])}")
    print(f"Refused (unanswerable questions)         {pct(result['refusal_rate'])}")
    print(f"Answers with a figure cited to the wrong passage  {result['n_miscited']} of {len(result['records'])}")

    if result["errors"]:
        print(f"\n{len(result['errors'])} question(s) failed twice and are NOT counted above:")
        for r in result["errors"]:
            print(f"  [error] {r['question']}\n      {r['error']}")

    print("\nTo inspect:")
    for r in result["records"]:
        if r["answerable"] and not r["answered"]:
            print(f"  [wrongly refused] {r['question']}")
        elif r["answerable"] and not r["cites_correct"]:
            print(f"  [no correct citation] {r['question']}\n      -> {r['text'][:200]}")
        elif r["answerable"] and r["has_facts"] is False:
            print(f"  [expected facts missing] {r['question']}\n      -> {r['text'][:200]}")
        elif not r["answerable"] and r["answered"]:
            print(f"  [should have refused] {r['question']}\n      -> {r['text'][:200]}")
        if r["withheld"]:
            print(f"  [withheld: figures not in passages {r['ungrounded']}] {r['question']}")
        if r["miscited"]:
            print(f"  [figure not in cited passage {r['miscited']}] {r['question']}")
        if r["invalid_citations"]:
            print(f"  [invalid citations {r['invalid_citations']}] {r['question']}")


if __name__ == "__main__":
    main()
