"""
Run the retrieval evaluation.

    python scripts/evaluate.py
    python scripts/evaluate.py --questions eval/questions.json --k 10
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.evaluate import evaluate, load_questions  # noqa: E402
from papertrail.index import PaperIndex, SentenceTransformerEmbedder  # noqa: E402


def pct(value):
    return "n/a" if value is None else f"{value * 100:.0f}%"


def main():
    parser = argparse.ArgumentParser(description="Evaluate PaperTrail retrieval")
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--index", default="data/index")
    parser.add_argument("--k", type=int, default=10, help="how many results to retrieve per question")
    args = parser.parse_args()

    try:
        questions = load_questions(args.questions)
        index = PaperIndex.load(args.index, SentenceTransformerEmbedder())
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))

    ks = tuple(k for k in (1, 3, 5, 10) if k <= args.k)
    result = evaluate(questions, lambda q: index.search(q, k=args.k), ks=ks)

    print(f"\nAnswerable questions: {result['n_answerable']}   Unanswerable: {result['n_unanswerable']}\n")
    for k in ks:
        print(f"Hit Rate@{k:<2} {pct(result['hit_rate'][k])}")
    print(f"MRR         {result['mrr']:.3f}" if result["mrr"] is not None else "MRR         n/a")

    print("\nmin_score   answerable kept   unanswerable refused")
    for row in result["sweep"]:
        print(f"  {row['threshold']:.2f}        {pct(row['answerable_kept']):>6}            {pct(row['unanswerable_refused']):>6}")

    print("\nMisses (answerable questions whose right page was not in the results):")
    misses = [r for r in result["records"] if r["answerable"] and r["rank"] is None]
    for record in misses:
        print(f"  - {record['question']}")
    if not misses:
        print("  none")


if __name__ == "__main__":
    main()
