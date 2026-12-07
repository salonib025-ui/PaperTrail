"""Tests for table handling in ingestion. These use plain data, so they need no PDF library."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.ingest import Page, _overlap_ratio, chunk_pages, render_table, split_table  # noqa: E402

TABLE_VI = [
    ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
    ["Random Forest [7]", "90.96%", "91.67%", "91.67%", "0.9167", "0.9778"],
    ["Gradient Boosting [8]", "91.53%", "93.55%", "90.62%", "0.9206", "0.9675"],
]


def test_every_number_is_labelled_with_its_column_and_row():
    text = render_table(TABLE_VI, page_number=17)
    lines = text.split("\n")
    assert lines[0] == "Table on page 17. Columns: Model, Accuracy, Precision, Recall, F1, ROC-AUC."
    assert lines[1].startswith("Model: Random Forest [7]; Accuracy: 90.96%; Precision: 91.67%")
    assert "Model: Gradient Boosting [8]; Accuracy: 91.53%" in lines[2]
    assert "Gradient Boosting [8]; Accuracy: 90.96%" not in text  # the original mix-up cannot happen


def test_a_merged_super_header_becomes_a_note_and_the_real_header_is_found():
    rows = [
        ["Best 10 positive", "", "Best 10 negative", ""],
        ["Fingerprint", "Freq", "Fingerprint", "Freq"],
        ["380", "71.85", "698", "21.26"],
    ]
    text = render_table(rows, 4)
    assert "Columns: Fingerprint, Freq, Fingerprint (2), Freq (2)." in text
    assert "Best 10 positive / Best 10 negative." in text
    assert "Fingerprint: 380; Freq: 71.85; Fingerprint (2): 698; Freq (2): 21.26." in text


def test_empty_cells_and_newlines_are_handled():
    rows = [["Model", "Score"], ["Random\nForest", ""], ["", ""], ["SVM", "0.5"]]
    text = render_table(rows, 1)
    assert "Model: Random Forest." in text and "Model: SVM; Score: 0.5." in text


def test_things_that_are_not_tables_render_to_nothing():
    assert render_table([], 1) == ""
    assert render_table([["only", "one", "row"]], 1) == ""
    assert render_table([["a", "b"], ["", ""]], 1) == ""


def test_long_tables_are_split_and_every_piece_repeats_the_column_line():
    rows = [["Name", "Value"]] + [[f"item{i}", str(i)] for i in range(120)]
    pieces = split_table(render_table(rows, 3), max_words=60)
    assert len(pieces) > 1
    assert all(p.startswith("Table on page 3. Columns: Name, Value.") for p in pieces)
    assert sum(p.count("Name: item") for p in pieces) == 120


def test_chunks_include_tables_with_their_page_and_continue_the_numbering():
    pages = [Page(1, "word " * 10), Page(2, "intro text", tables=(render_table(TABLE_VI, 2),))]
    chunks = chunk_pages(pages, doc_name="p.pdf")
    assert [c.index for c in chunks] == [0, 1, 2]
    assert chunks[2].page == 2 and "Accuracy: 90.96%" in chunks[2].text


def test_a_page_with_only_a_table_still_produces_chunks():
    chunks = chunk_pages([Page(5, "", tables=(render_table(TABLE_VI, 5),))], doc_name="p.pdf")
    assert len(chunks) == 1 and chunks[0].page == 5


def test_overlap_ratio():
    assert _overlap_ratio((0, 0, 10, 10), (0, 0, 100, 100)) == 1.0
    assert _overlap_ratio((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert _overlap_ratio((0, 0, 10, 10), (5, 0, 100, 100)) == 0.5
    assert _overlap_ratio((0, 0, 0, 0), (0, 0, 1, 1)) == 0.0
