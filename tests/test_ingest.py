import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.ingest import Page, chunk_pages, clean_text, extract_pages, ingest_pdf  # noqa: E402


def make_page(number, n_words):
    return Page(number=number, text=" ".join(f"w{number}_{i}" for i in range(n_words)))


# ---------- clean_text ----------

def test_clean_text_joins_hyphenated_line_breaks():
    assert clean_text("the recep-\ntor binds") == "the receptor binds"


def test_clean_text_keeps_real_hyphens_before_capitals_and_digits():
    assert clean_text("EGFR-\nTKI") == "EGFR- TKI"


def test_clean_text_collapses_whitespace():
    assert clean_text("a   b\n\n  c\t d ") == "a b c d"


def test_clean_text_removes_soft_hyphens():
    assert clean_text("recep­tor") == "receptor"


# ---------- chunk_pages ----------

def test_chunks_keep_page_numbers_and_doc_name():
    pages = [make_page(3, 50), make_page(7, 50)]
    chunks = chunk_pages(pages, doc_name="paper.pdf", size=200, overlap=40)
    assert [c.page for c in chunks] == [3, 7]
    assert all(c.doc == "paper.pdf" for c in chunks)


def test_chunk_indexes_are_sequential_across_pages():
    chunks = chunk_pages([make_page(1, 500), make_page(2, 500)], "p.pdf", size=100, overlap=20)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_never_cross_pages():
    chunks = chunk_pages([make_page(1, 300), make_page(2, 300)], "p.pdf", size=100, overlap=20)
    for chunk in chunks:
        assert all(w.startswith(f"w{chunk.page}_") for w in chunk.text.split())


def test_chunk_size_and_overlap():
    chunks = chunk_pages([make_page(1, 250)], "p.pdf", size=100, overlap=20)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert len(first) == 100
    assert first[-20:] == second[:20]


def test_every_word_is_covered():
    page = make_page(1, 437)
    chunks = chunk_pages([page], "p.pdf", size=100, overlap=20)
    covered = set()
    for chunk in chunks:
        covered.update(chunk.text.split())
    assert covered == set(page.text.split())


def test_no_tiny_tail_chunk():
    # 250 words, size 200, overlap 40: second window (words 160-250) reaches the end, so exactly 2 chunks
    chunks = chunk_pages([make_page(1, 250)], "p.pdf", size=200, overlap=40)
    assert len(chunks) == 2
    assert len(chunks[1].text.split()) == 90


def test_short_page_gives_one_chunk():
    chunks = chunk_pages([make_page(1, 30)], "p.pdf", size=200, overlap=40)
    assert len(chunks) == 1
    assert len(chunks[0].text.split()) == 30


def test_empty_input_gives_no_chunks():
    assert chunk_pages([], "p.pdf") == []
    assert chunk_pages([Page(1, "")], "p.pdf") == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (-5, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([make_page(1, 10)], "p.pdf", size=size, overlap=overlap)


# ---------- PDF extraction (needs PyMuPDF) ----------

@pytest.fixture
def sample_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Page one talks about EGFR kinase inhibitors.")
    doc.new_page()  # blank page: should be skipped
    doc.new_page().insert_text((72, 72), "Page three talks about SHAP explanations.")
    doc.save(str(path))
    doc.close()
    return path


def test_extract_pages_numbers_and_skips_blank(sample_pdf):
    pages = extract_pages(sample_pdf)
    assert [p.number for p in pages] == [1, 3]
    assert "EGFR" in pages[0].text
    assert "SHAP" in pages[1].text


def test_ingest_pdf_end_to_end(sample_pdf):
    chunks = ingest_pdf(sample_pdf, size=50, overlap=10)
    assert [c.page for c in chunks] == [1, 3]
    assert all(c.doc == "sample.pdf" for c in chunks)
