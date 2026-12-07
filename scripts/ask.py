"""
Ask a question and get an answer with page citations.

Run from the project root, with the Ollama app running:
    python scripts/ask.py "What accuracy did the Random Forest reach?"
    python scripts/ask.py "How was the data split?" --model gemma3:1b --k 4 --show-passages
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.generate import DEFAULT_LLM, OllamaClient, ask  # noqa: E402
from papertrail.index import PaperIndex, SentenceTransformerEmbedder  # noqa: E402
from papertrail.retrieve import CrossEncoderReranker, HybridRetriever  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Ask PaperTrail a question")
    parser.add_argument("question", help="your question, in quotes")
    parser.add_argument("--k", type=int, default=5, help="how many passages to retrieve")
    parser.add_argument("--model", default=DEFAULT_LLM, help="Ollama model name")
    parser.add_argument("--min-score", type=float, default=0.25, help="below this best-match score, answer 'not found'")
    parser.add_argument("--index", default="data/index", help="folder created by build_index.py")
    parser.add_argument("--mode", choices=["dense", "hybrid", "rerank"], default="hybrid", help="retrieval mode")
    parser.add_argument("--db", default=os.environ.get("DATABASE_URL"),
                        help="PostgreSQL URL: if given (or DATABASE_URL is set), the question and answer are logged")
    parser.add_argument("--show-passages", action="store_true", help="also print the retrieved passages")
    args = parser.parse_args()

    try:
        index = PaperIndex.load(args.index, SentenceTransformerEmbedder())
        searcher = index
        if args.mode != "dense":
            searcher = HybridRetriever(index, reranker=CrossEncoderReranker() if args.mode == "rerank" else None)
        started = time.time()
        result = ask(args.question, searcher, OllamaClient(model=args.model), k=args.k, min_score=args.min_score)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        sys.exit(str(error))

    if args.db:
        try:
            from papertrail.store import Store

            Store(args.db).log_query(result, args.mode, args.model, int((time.time() - started) * 1000))
        except Exception as error:  # logging must never break answering
            print(f"(could not log to the database: {error})", file=sys.stderr)

    print(f"\n{result.text}\n")
    if result.ungrounded:
        print(f"(unsupported figures: {', '.join(result.ungrounded)})")
        print(f"Withheld reply: {result.withheld}\n")

    if not result.answered:
        if result.hits and result.hits[0].score < args.min_score:
            print(f"(best match score was {result.hits[0].score:.3f}, below the threshold of {args.min_score})")
        return

    if result.citations:
        print("Sources:")
        for citation in result.citations:
            print(f"  [S{citation.number}] {citation.doc}, page {citation.page}")
    else:
        print("Warning: the answer cites no passage, so treat it with caution.")
    if result.miscited:
        print(f"Warning: these figures are not in the passage cited next to them: {', '.join(result.miscited)}")
    if result.invalid_citations:
        print(f"Warning: the answer cites passages that do not exist: {result.invalid_citations}")

    if args.show_passages:
        for number, hit in enumerate(result.hits, start=1):
            print(f"\n[S{number}] score {hit.score:.3f} | {hit.chunk.doc}, page {hit.chunk.page}")
            print(hit.chunk.text[:300] + (" ..." if len(hit.chunk.text) > 300 else ""))


if __name__ == "__main__":
    main()
