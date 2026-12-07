"""
Tests for papertrail/generate.py. A fake embedder and a fake LLM are used, so no model,
download or Ollama server is needed. The index tests need faiss-cpu installed.
"""

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.generate import EMPTY_REPLY, NOT_FOUND, OllamaClient, ask, build_messages, extract_citations, has_content  # noqa: E402
from papertrail.index import PaperIndex, SearchHit  # noqa: E402
from papertrail.ingest import Chunk  # noqa: E402

DIM = 256


def fake_embedder(texts):
    vectors = np.zeros((len(texts), DIM), dtype="float32")
    for row, text in enumerate(texts):
        for word in text.lower().split():
            vectors[row, zlib.crc32(word.encode()) % DIM] += 1.0
    return vectors


CHUNKS = [
    Chunk("a.pdf", 1, 0, "kinase inhibitors block EGFR signalling in lung cancer cells"),
    Chunk("a.pdf", 2, 1, "random forest classifiers were trained on molecular fingerprints"),
    Chunk("b.pdf", 5, 2, "scaffold splitting prevents leakage between close analogs"),
]


def hits_for(chunks):
    return [SearchHit(rank=i, score=1.0 - i / 10, chunk=c) for i, c in enumerate(chunks, start=1)]


@pytest.fixture
def index():
    pytest.importorskip("faiss")
    idx = PaperIndex(fake_embedder)
    idx.build(CHUNKS)
    return idx


# ---------- prompt ----------

def test_build_messages_numbers_passages_with_doc_and_page():
    messages = build_messages("What is EGFR?", hits_for(CHUNKS))
    assert messages[0]["role"] == "system"
    user = messages[1]["content"]
    assert "Passage S1 (a.pdf, page 1):" in user
    assert "Passage S3 (b.pdf, page 5):" in user
    assert "Question: What is EGFR?" in user
    assert NOT_FOUND in messages[0]["content"]


# ---------- citations ----------

def test_extract_citations_maps_numbers_to_doc_and_page():
    citations, invalid = extract_citations("Uses RF [S2] and a scaffold split [S3].", hits_for(CHUNKS))
    assert [(c.number, c.doc, c.page) for c in citations] == [(2, "a.pdf", 2), (3, "b.pdf", 5)]
    assert invalid == []


def test_extract_citations_flags_numbers_that_do_not_exist():
    citations, invalid = extract_citations("Claim [S1] and another [S9][S0].", hits_for(CHUNKS))
    assert [c.number for c in citations] == [1]
    assert invalid == [0, 9]


def test_extract_citations_handles_comma_lists_and_no_markers():
    citations, _ = extract_citations("Both agree [S1, S2].", hits_for(CHUNKS))
    assert [c.number for c in citations] == [1, 2]
    assert extract_citations("No sources here.", hits_for(CHUNKS)) == ([], [])


def test_paper_reference_numbers_are_not_mistaken_for_citations():
    citations, invalid = extract_citations("Random Forest [7] and Gradient Boosting [8] scored well [S2].", hits_for(CHUNKS))
    assert [c.number for c in citations] == [2]
    assert invalid == []


# ---------- ask() ----------

def test_weak_match_returns_not_found_without_calling_the_llm(index):
    def llm_must_not_run(messages):
        raise AssertionError("the LLM should not be called for a weak match")

    result = ask("kinase inhibitors EGFR", index, llm_must_not_run, min_score=1.1)
    assert result.text == NOT_FOUND
    assert result.answered is False
    assert result.citations == []


def test_strong_match_calls_the_llm_and_returns_citations(index):
    seen = {}

    def fake_llm(messages):
        seen["messages"] = messages
        return "EGFR inhibitors block signalling [S1]."

    result = ask("which kinase inhibitors block EGFR signalling", index, fake_llm, k=3, min_score=0.1)
    assert result.answered is True
    assert [(c.doc, c.page) for c in result.citations] == [("a.pdf", 1)]
    assert "kinase inhibitors block EGFR" in seen["messages"][1]["content"]


def test_answer_with_an_invalid_citation_is_flagged(index):
    result = ask("kinase inhibitors EGFR", index, lambda m: "The paper reports this result clearly [S7].", k=3, min_score=0.1)
    assert result.invalid_citations == [7]
    assert result.citations == []


def test_llm_not_found_reply_is_marked_unanswered(index):
    result = ask("kinase inhibitors EGFR", index, lambda m: NOT_FOUND, k=3, min_score=0.1)
    assert result.answered is False


def test_has_content_rejects_label_only_replies():
    assert not has_content("[S1] [S2] [S3]")
    assert not has_content("[S1] (main.pdf, page 7)")
    assert has_content("Resistance arises from C797S mutations [S1].")


def test_label_only_reply_is_retried_once(index):
    replies = iter(["[S1] [S2]", "Resistance comes from EGFR mutations [S1]."])
    result = ask("kinase inhibitors EGFR", index, lambda m: next(replies), k=3, min_score=0.1)
    assert result.answered is True
    assert [c.number for c in result.citations] == [1]


def test_label_only_reply_twice_is_reported_as_unusable(index):
    result = ask("kinase inhibitors EGFR", index, lambda m: "[S1]", k=3, min_score=0.1)
    assert result.text == EMPTY_REPLY
    assert result.answered is False


# ---------- Ollama client ----------

def test_unreachable_ollama_gives_a_helpful_error():
    client = OllamaClient(host="http://127.0.0.1:9", timeout=2)
    with pytest.raises(RuntimeError) as error:
        client([{"role": "user", "content": "hi"}])
    assert "Ollama" in str(error.value)


# ---------- groundedness ----------

from papertrail.generate import UNSUPPORTED, ungrounded_figures  # noqa: E402


def test_figures_found_in_the_passages_are_supported():
    hits = hits_for([Chunk("a.pdf", 1, 0, "The model has 2056 input variables and reached 90.96% accuracy with 500 trees.")])
    assert ungrounded_figures("It uses 2,056 inputs, 500 trees and 90.96% accuracy [S1].", hits) == []


def test_invented_figures_and_units_are_flagged():
    hits = hits_for([Chunk("a.pdf", 1, 0, "Osimertinib was tested at 10 nM in cells for 3 days.")])
    assert ungrounded_figures("Its half-life is 10 days [S1].", hits) == ["10 days"]   # 10 exists, but not as days
    assert ungrounded_figures("The dose is 400 mg [S1].", hits) == ["400 mg"]
    assert ungrounded_figures("There are 3 reasons [S1].", hits) == []             # single digit, no unit


def test_ask_withholds_an_answer_with_invented_figures(index):
    result = ask("kinase inhibitors EGFR", index, lambda m: "The dose is 400 mg [S1].", k=3, min_score=0.1)
    assert result.answered is False
    assert result.text == UNSUPPORTED
    assert result.ungrounded == ["400 mg"]
    assert "400 mg" in result.withheld


def test_plain_words_citation_form_is_understood_but_table_and_figure_labels_are_not():
    hits = hits_for(CHUNKS)
    citations, invalid = extract_citations("Found in Passage S2. See also Passages S1 and S3.", hits)
    assert [c.number for c in citations] == [1, 2, 3]
    citations, invalid = extract_citations("Shown in Supplementary Figure S2 and Table S1.", hits)
    assert citations == [] and invalid == []


# ---------- figures cited to the wrong passage ----------

from papertrail.generate import miscited_figures  # noqa: E402


def test_figure_in_another_passage_than_the_cited_one_is_flagged():
    hits = hits_for([
        Chunk("a.pdf", 1, 0, "The isolation forest used 500 trees."),
        Chunk("a.pdf", 2, 1, "A random forest builds 100 decision trees."),
    ])
    assert miscited_figures("It used 500 trees [S2].", hits) == ["500 [S2]"]
    assert miscited_figures("It used 500 trees [S1].", hits) == []
    assert miscited_figures("It used 500 trees [S1, S2].", hits) == []   # one of the cited passages has it
    assert miscited_figures("It used 500 trees.", hits) == []            # no citation: nothing to check


def test_leading_markers_and_sentences_are_checked_separately():
    hits = hits_for([
        Chunk("a.pdf", 1, 0, "The isolation forest used 500 trees."),
        Chunk("a.pdf", 2, 1, "A random forest builds 100 decision trees."),
    ])
    assert miscited_figures("[S1] It used 500 trees. [S2] It used 100 trees.", hits) == []
    assert miscited_figures("[S1] It used 100 trees. [S2] It used 500 trees.", hits) == ["100 [S1]", "500 [S2]"]


def test_ask_reports_miscited_figures_without_withholding(index):
    result = ask("kinase inhibitors EGFR", index, lambda m: "Osimertinib is mentioned [S1].", k=3, min_score=0.1)
    assert result.answered and result.miscited == []


def test_miscited_check_ignores_mutation_names_ids_and_years():
    hits = hits_for([
        Chunk("a.pdf", 1, 0, "Mutations were found in 93 patients."),
        Chunk("a.pdf", 2, 1, "L792H and G796R were reported (Kuhn, 2022) in NCT02296125a."),
    ])
    assert miscited_figures("L792H and G796R were reported in 2022 [S1].", hits) == []
    assert miscited_figures("It covered 93 patients [S2].", hits) == ["93 [S2]"]   # real figures are still checked
