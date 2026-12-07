"""
Day 1: read a PDF page by page and split it into chunks that remember their page number.

Every chunk comes from exactly one page, so a citation like "page 4" is always accurate.
Known trade-off: a sentence that runs over a page break is cut in two. The evaluation
(day 6) will show whether that matters.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, matches the page numbers a reader sees in a PDF viewer
    text: str
    tables: Tuple[str, ...] = ()  # tables found on the page, each rendered as labelled rows (see render_table)


@dataclass(frozen=True)
class Chunk:
    doc: str     # file name of the source paper
    page: int    # 1-based page number
    index: int   # position of the chunk within the document
    text: str


def clean_text(text: str) -> str:
    """Tidy raw PDF text: join words split by a line-break hyphen and collapse whitespace."""
    text = text.replace("­", "")              # soft hyphens
    text = re.sub(r"-\n(?=[a-z])", "", text)       # "recep-\ntor" -> "receptor"
    text = re.sub(r"\s*\n\s*", " ", text)          # line breaks -> spaces
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _import_pymupdf():
    try:
        import pymupdf  # current name of the library
    except ImportError:
        import fitz as pymupdf  # older releases
    return pymupdf


def _cell(value: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (value or "").replace("\u00ad", "")).strip()


def render_table(rows: Sequence[Sequence[Optional[str]]], page_number: int) -> str:
    """
    Turns table rows into text where every number is labelled with its column, because a flattened table
    ("Random Forest 90.96% 91.67% Gradient Boosting 91.53% ...") makes it easy to attach a number to the
    wrong column or model:

        Table on page 17. Columns: Model, Accuracy, Precision.
        Model: Random Forest [7]; Accuracy: 90.96%; Precision: 91.67%.

    The header is the first row (of the first three) with no empty cells; rows above it, such as a merged
    super-header, are kept as a note line. Returns "" when there is nothing table-like to render.
    """
    grid = [[_cell(c) for c in row] for row in rows]
    grid = [row for row in grid if any(row)]
    if len(grid) < 2:
        return ""

    header_at = next((i for i, row in enumerate(grid[:3]) if all(row)), 0)
    names: List[str] = []
    for position, name in enumerate(grid[header_at], start=1):
        name = name or f"column {position}"
        names.append(f"{name} ({names.count(name) + 1})" if name in names else name)

    lines = [f"Table on page {page_number}. Columns: {', '.join(names)}."]
    for row in grid[:header_at]:
        lines.append(" / ".join(cell for cell in row if cell) + ".")
    for row in grid[header_at + 1:]:
        pairs = [f"{name}: {value}" for name, value in zip(names, row) if value]
        if pairs:
            lines.append("; ".join(pairs) + ".")
    return "\n".join(lines) if len(lines) > 1 else ""


def split_table(text: str, max_words: int = 160) -> List[str]:
    """Long tables become several chunks; each repeats the first (column) line so rows stay labelled."""
    lines = text.split("\n")
    head, body = lines[0], lines[1:]
    head_words = len(head.split())
    groups: List[List[str]] = []
    current: List[str] = []
    count = head_words
    for line in body:
        n = len(line.split())
        if current and count + n > max_words:
            groups.append(current)
            current, count = [], head_words
        current.append(line)
        count += n
    if current:
        groups.append(current)
    return ["\n".join([head] + group) for group in groups]


def _overlap_ratio(box: Sequence[float], other: Sequence[float]) -> float:
    """Share of `box` that lies inside `other` (both are x0, y0, x1, y1)."""
    width = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    height = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return (width * height / area) if area > 0 else 0.0


def _split_out_tables(page, full_text: str, page_number: int) -> Tuple[str, List[str]]:
    """Returns (page text without the tables' own text, the tables rendered as labelled rows)."""
    rendered: List[str] = []
    boxes = []
    for table in page.find_tables().tables:
        text = render_table(table.extract(), page_number)
        if text:
            rendered.append(text)
            boxes.append(tuple(table.bbox))
    if not boxes:
        return full_text, []
    kept = [
        block[4]
        for block in page.get_text("blocks")
        if block[6] == 0 and all(_overlap_ratio(block[:4], box) <= 0.5 for box in boxes)
    ]
    return "\n".join(kept), rendered


def extract_pages(pdf_path: Union[str, Path], tables: bool = True) -> List[Page]:
    """
    Returns one Page per PDF page that has text. Pages with no text (scans, blank) are skipped.
    With tables=True, detected tables are separated from the running text and rendered with labelled
    columns. Table detection is a bonus: if it fails on a page, that page falls back to plain text.
    """
    pymupdf = _import_pymupdf()  # imported here so the chunking code can be tested without it

    pages: List[Page] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for number, page in enumerate(doc, start=1):
            raw = page.get_text("text")
            rendered: List[str] = []
            if tables:
                try:
                    raw, rendered = _split_out_tables(page, raw, number)
                except Exception:
                    rendered = []
            text = clean_text(raw)
            if text or rendered:
                pages.append(Page(number=number, text=text, tables=tuple(rendered)))
    return pages


def chunk_pages(
    pages: List[Page],
    doc_name: str,
    size: int = 200,
    overlap: int = 40,
) -> List[Chunk]:
    """
    Splits each page into overlapping windows of `size` words.
    Consecutive chunks share `overlap` words so an answer near a boundary is not lost.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    step = size - overlap
    chunks: List[Chunk] = []
    for page in pages:
        words = page.text.split()
        for start in range(0, len(words), step):
            piece = words[start:start + size]
            if not piece:
                break
            chunks.append(Chunk(doc=doc_name, page=page.number, index=len(chunks), text=" ".join(piece)))
            if start + size >= len(words):  # window reached the end of the page: no tiny tail chunk
                break
        for table in page.tables:  # each table is its own chunk(s), tagged with the page it is on
            for piece in split_table(table):
                chunks.append(Chunk(doc=doc_name, page=page.number, index=len(chunks), text=piece))
    return chunks


def ingest_pdf(pdf_path: Union[str, Path], size: int = 200, overlap: int = 40, tables: bool = True) -> List[Chunk]:
    """Convenience wrapper: PDF file in, list of page-tagged chunks out."""
    path = Path(pdf_path)
    return chunk_pages(extract_pages(path, tables=tables), doc_name=path.name, size=size, overlap=overlap)
