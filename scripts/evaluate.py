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
from papertrail.retrieve import CrossEncoderReranker, HybridRetriever  # noqa: E402


def pct(value):
    return "n/a" if value is None else f"{value * 100:.0f}%"


def main():
    parser = argparse.ArgumentParser(description="Evaluate PaperTrail retrieval")
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--index", default="data/index")
    parser.add_argument("--k", type=int, default=10, help="how many results to retrieve per question")
    parser.add_argument("--mode", choices=["dense", "hybrid", "rerank"], default="dense",
                        help="dense = embeddings only; hybrid = + BM25 keywords; rerank = hybrid + cross-encoder")
    parser.add_argument("--per-question", action="store_true", help="print the rank of the right page for every question")
    parser.add_argument("--show-misses", action="store_true", help="print what was retrieved for each miss")
    args = parser.parse_args()

    try:
        questions = load_questions(args.questions)
        index = PaperIndex.load(args.index, SentenceTransformerEmbedder())
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))

    if args.mode == "dense":
        search = lambda q: index.search(q, k=args.k)  # noqa: E731
    else:
        reranker = CrossEncoderReranker() if args.mode == "rerank" else None
        retriever = HybridRetriever(index, reranker=reranker)
        search = lambda q: retriever.search(q, k=args.k)  # noqa: E731
    print(f"Mode: {args.mode}")

    ks = tuple(k for k in (1, 3, 5, 10) if k <= args.k)
    result = evaluate(questions, search, ks=ks)

    print(f"\nAnswerable questions: {result['n_answerable']}   Unanswerable: {result['n_unanswerable']}\n")
    for k in ks:
        print(f"Hit Rate@{k:<2} {pct(result['hit_rate'][k])}")
    print(f"MRR         {result['mrr']:.3f}" if result["mrr"] is not None else "MRR         n/a")

    print("\nmin_score   answerable kept   unanswerable refused")
    for row in result["sweep"]:
        print(f"  {row['threshold']:.2f}        {pct(row['answerable_kept']):>6}            {pct(row['unanswerable_refused']):>6}")

    if args.per_question:
        print("\nRank of the first correct passage for each answerable question:")
        for record in result["records"]:
            if record["answerable"]:
                rank = record["rank"] if record["rank"] else "-"
                print(f"  {str(rank):>2}  {record['question']}")

    print("\nMisses (answerable questions whose right page was not in the results):")
    misses = [r for r in result["records"] if r["answerable"] and r["rank"] is None]
    for record in misses:
        print(f"  - {record['question']}")
        if args.show_misses:
            for hit in search(record["question"])[:3]:
                print(f"      got {hit.chunk.doc}, page {hit.chunk.page} (cosine {hit.score:.2f})")
    if not misses:
        print("  none")


if __name__ == "__main__":
    main()
