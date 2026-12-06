"""
Show what PaperTrail has stored: documents, usage summary, most-cited pages, recent questions.

    python scripts/db_report.py
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.store import Store  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="PaperTrail database report")
    parser.add_argument("--db", default=os.environ.get("DATABASE_URL"))
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if not args.db:
        sys.exit("No database given. Set DATABASE_URL or pass --db.")

    try:
        store = Store(args.db)
        documents = store.document_stats()
        summary = store.usage_summary()
        pages = store.top_cited_pages(args.limit)
        recent = store.recent_queries(args.limit)
    except Exception as error:
        sys.exit(f"Database error: {error}")

    print("Documents")
    for row in documents:
        print(f"  {row['name']:<45} {row['n_chunks']:>4} chunks")
    print(f"\nQuestions asked: {summary['total']}   answered: {summary['answered']}   "
          f"withheld (ungrounded figures): {summary['withheld']}   average time: {summary['avg_ms']} ms")
    print("\nMost cited pages")
    for row in pages:
        print(f"  {row['times_cited']:>3}x  {row['doc']}, page {row['page']}")
    print("\nRecent questions")
    for row in recent:
        status = "answered" if row["answered"] else "no answer"
        print(f"  #{row['id']} [{status}] {row['question']}")


if __name__ == "__main__":
    main()
