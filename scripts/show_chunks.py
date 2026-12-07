"""
Print how a PDF is split into page-tagged chunks.

Run from the project root:
    python scripts/show_chunks.py data/papers/my_paper.pdf
    python scripts/show_chunks.py data/papers/my_paper.pdf --size 150 --overlap 30 --show 5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.ingest import extract_pages, chunk_pages  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Show page-tagged chunks for a PDF")
    parser.add_argument("pdf", help="path to a PDF file")
    parser.add_argument("--size", type=int, default=200, help="words per chunk")
    parser.add_argument("--overlap", type=int, default=40, help="words shared between neighbouring chunks")
    parser.add_argument("--show", type=int, default=3, help="how many chunks to print")
    parser.add_argument("--page", type=int, default=None, help="only show chunks from this page")
    parser.add_argument("--no-tables", action="store_true", help="read tables as plain flattened text (the old behaviour)")
    args = parser.parse_args()

    path = Path(args.pdf)
    if not path.exists():
        sys.exit(f"File not found: {path}")

    pages = extract_pages(path, tables=not args.no_tables)
    chunks = chunk_pages(pages, doc_name=path.name, size=args.size, overlap=args.overlap)

    print(f"{path.name}: {len(pages)} pages with text, {len(chunks)} chunks "
          f"(size={args.size}, overlap={args.overlap})")
    if not chunks:
        print("No text found. The PDF may be a scan (images only); this version cannot read those.")
        return

    shown = [c for c in chunks if args.page is None or c.page == args.page]
    for chunk in shown[:args.show]:
        words = len(chunk.text.split())
        print(f"\n--- chunk {chunk.index} | page {chunk.page} | {words} words ---")
        print(chunk.text[:600] + (" ..." if len(chunk.text) > 600 else ""))


if __name__ == "__main__":
    main()
