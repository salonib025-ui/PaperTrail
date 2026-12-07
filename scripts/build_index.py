"""
Build the search index from PDFs.

Run from the project root:
    python scripts/build_index.py                                  # every PDF in data/papers
    python scripts/build_index.py data/papers/a.pdf data/papers/b.pdf
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.index import PaperIndex, SentenceTransformerEmbedder  # noqa: E402
from papertrail.ingest import ingest_pdf  # noqa: E402


def collect_pdfs(paths):
    found = []
    for item in map(Path, paths):
        if item.is_dir():
            found.extend(sorted(item.glob("*.pdf")))
        elif item.suffix.lower() == ".pdf" and item.exists():
            found.append(item)
        else:
            print(f"Skipping {item}: not a PDF or not found")
    return found


def main():
    parser = argparse.ArgumentParser(description="Build the PaperTrail search index")
    parser.add_argument("paths", nargs="*", default=["data/papers"], help="PDF files or folders")
    parser.add_argument("--out", default="data/index", help="where to save the index")
    parser.add_argument("--size", type=int, default=200, help="words per chunk")
    parser.add_argument("--no-tables", action="store_true",
                        help="read tables as plain flattened text (to compare against table-aware ingestion)")
    parser.add_argument("--overlap", type=int, default=40, help="words shared between neighbouring chunks")
    args = parser.parse_args()

    pdfs = collect_pdfs(args.paths)
    if not pdfs:
        sys.exit("No PDFs found. Put some papers in data/papers/ first.")

    chunks = []
    for pdf in pdfs:
        doc_chunks = ingest_pdf(pdf, size=args.size, overlap=args.overlap, tables=not args.no_tables)
        print(f"{pdf.name}: {len(doc_chunks)} chunks")
        chunks.extend(doc_chunks)
    if not chunks:
        sys.exit("No text could be extracted. The PDFs may be scans (images only).")

    print("Loading the embedding model (the first run downloads about 90 MB)...")
    index = PaperIndex(SentenceTransformerEmbedder())

    start = time.time()
    index.build(chunks)
    index.save(args.out)
    print(f"Indexed {len(chunks)} chunks from {len(pdfs)} PDF(s) in {time.time() - start:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
