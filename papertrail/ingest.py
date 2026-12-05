"""
Day 1: read a PDF page by page and split it into chunks that remember their page number.

Every chunk comes from exactly one page, so a citation like "page 4" is always accurate.
Known trade-off: a sentence that runs over a page break is cut in two. The evaluation
(day 6) will show whether that matters.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, matches the page numbers a reader sees in a PDF viewer
    text: str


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


def extract_pages(pdf_path: Union[str, Path]) -> List[Page]:
    """Returns one Page per PDF page that has text. Pages with no text (scans, blank) are skipped."""
    try:
        import pymupdf
    except ImportError:  # older PyMuPDF versions
        import fitz as pymupdf
        
    pages: List[Page] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for number, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append(Page(number=number, text=text))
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
    return chunks


def ingest_pdf(pdf_path: Union[str, Path], size: int = 200, overlap: int = 40) -> List[Chunk]:
    """Convenience wrapper: PDF file in, list of page-tagged chunks out."""
    path = Path(pdf_path)
    return chunk_pages(extract_pages(path), doc_name=path.name, size=size, overlap=overlap)
