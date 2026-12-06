"""
Search the index from the command line.

Run from the project root:
    python scripts/search.py "Why was a scaffold split used?"
    python scripts/search.py "What does SHAP show?" --k 3
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.index import PaperIndex, SentenceTransformerEmbedder  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Search the PaperTrail index")
    parser.add_argument("query", help="your question, in quotes")
    parser.add_argument("--k", type=int, default=5, help="how many results to show")
    parser.add_argument("--index", default="data/index", help="folder created by build_index.py")
    args = parser.parse_args()

    try:
        index = PaperIndex.load(args.index, SentenceTransformerEmbedder())
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))

    for hit in index.search(args.query, k=args.k):
        snippet = hit.chunk.text[:300] + (" ..." if len(hit.chunk.text) > 300 else "")
        print(f"\n#{hit.rank}  score {hit.score:.3f}  |  {hit.chunk.doc}, page {hit.chunk.page}")
        print(snippet)


if __name__ == "__main__":
    main()
