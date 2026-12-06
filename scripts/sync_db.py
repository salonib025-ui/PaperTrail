"""
Copy the chunk records of the current FAISS index into PostgreSQL (creates the tables if needed).

    $env:DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/papertrail"
    python scripts/sync_db.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.ingest import Chunk  # noqa: E402
from papertrail.store import Store  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Sync index chunks into PostgreSQL")
    parser.add_argument("--index", default="data/index", help="folder created by build_index.py")
    parser.add_argument("--db", default=os.environ.get("DATABASE_URL"), help="PostgreSQL URL (or set DATABASE_URL)")
    args = parser.parse_args()
    if not args.db:
        sys.exit("No database given. Set DATABASE_URL or pass --db postgresql://user:password@localhost:5432/papertrail")

    chunks_file = Path(args.index) / "chunks.json"
    if not chunks_file.exists():
        sys.exit(f"No index found in {args.index}. Run scripts/build_index.py first.")
    chunks = [Chunk(**item) for item in json.loads(chunks_file.read_text(encoding="utf-8"))]

    try:
        store = Store(args.db)
        store.init_schema()
        counts = store.sync_chunks(chunks)
        rows = store.document_stats()
    except Exception as error:  # connection problems, bad password, missing driver
        sys.exit(f"Database error: {error}")

    print(f"Synced {counts['chunks']} chunks from {counts['documents']} documents.\n")
    for row in rows:
        print(f"  {row['name']:<45} {row['n_chunks']:>4} chunks, up to page {row['last_page']}")


if __name__ == "__main__":
    main()
