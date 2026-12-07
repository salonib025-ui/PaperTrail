"""
Show which tables PyMuPDF detects on a page, and what each row looks like.

    python scripts/show_tables.py data/papers/research_paper.pdf 17
    python scripts/show_tables.py data/papers/research_paper.pdf          (every page)
"""

import sys
from pathlib import Path

try:
    import pymupdf
except ImportError:  # older PyMuPDF
    import fitz as pymupdf


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python scripts/show_tables.py file.pdf [page_number]")
    path = Path(sys.argv[1])
    if not path.exists():
        sys.exit(f"File not found: {path}")
    only_page = int(sys.argv[2]) if len(sys.argv) > 2 else None

    print(f"PyMuPDF version: {pymupdf.__version__}")
    doc = pymupdf.open(str(path))
    total = 0
    for number, page in enumerate(doc, start=1):
        if only_page is not None and number != only_page:
            continue
        if not hasattr(page, "find_tables"):
            sys.exit("This PyMuPDF version has no find_tables(); run: pip install -U pymupdf")
        finder = page.find_tables()
        for table_number, table in enumerate(finder.tables, start=1):
            total += 1
            rows = table.extract()
            print(f"\nPage {number}, table {table_number}: {len(rows)} rows x {len(rows[0]) if rows else 0} columns")
            for row in rows[:12]:
                print("  | " + " | ".join((cell or "").replace("\n", " ") for cell in row))
    print(f"\n{total} table(s) detected.")


if __name__ == "__main__":
    main()
