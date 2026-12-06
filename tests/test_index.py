"""
Tests for papertrail/index.py. They use a tiny fake embedder (word counts), so they run
instantly and need no model download. They do need faiss-cpu installed.
"""

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("faiss")

from papertrail.index import PaperIndex  # noqa: E402
from papertrail.ingest import Chunk  # noqa: E402

DIM = 256


def fake_embedder(texts):
    """Counts words into 256 buckets. Texts that share words get similar vectors."""
    vectors = np.zeros((len(texts), DIM), dtype="float32")
    for row, text in enumerate(texts):
        for word in text.lower().split():
            vectors[row, zlib.crc32(word.encode()) % DIM] += 1.0
    return vectors


class NamedEmbedder:
    model_name = "some-other-model"

    def __call__(self, texts):
        return fake_embedder(texts)


CHUNKS = [
    Chunk("a.pdf", 1, 0, "kinase inhibitors block EGFR signalling in lung cancer cells"),
    Chunk("a.pdf", 2, 1, "random forest classifiers were trained on molecular fingerprints"),
    Chunk("b.pdf", 5, 2, "scaffold splitting prevents leakage between close analogs"),
]


@pytest.fixture
def index():
    idx = PaperIndex(fake_embedder)
    idx.build(CHUNKS)
    return idx


def test_best_hit_is_the_matching_chunk_with_its_page(index):
    hit = index.search("which kinase inhibitors target EGFR", k=1)[0]
    assert hit.chunk.doc == "a.pdf"
    assert hit.chunk.page == 1
    assert hit.rank == 1


def test_search_finds_chunks_in_other_documents(index):
    hit = index.search("scaffold leakage analogs", k=1)[0]
    assert (hit.chunk.doc, hit.chunk.page) == ("b.pdf", 5)


def test_scores_are_sorted_and_ranks_start_at_one(index):
    hits = index.search("random forest fingerprints", k=3)
    assert [h.rank for h in hits] == [1, 2, 3]
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_k_larger_than_index_returns_everything(index):
    assert len(index.search("kinase", k=50)) == len(CHUNKS)


def test_search_before_build_raises():
    with pytest.raises(RuntimeError):
        PaperIndex(fake_embedder).search("anything")


def test_empty_query_raises(index):
    with pytest.raises(ValueError):
        index.search("   ")


def test_build_rejects_empty_input():
    with pytest.raises(ValueError):
        PaperIndex(fake_embedder).build([])


def test_save_and_load_roundtrip(index, tmp_path):
    index.save(tmp_path / "idx")
    loaded = PaperIndex.load(tmp_path / "idx", fake_embedder)
    before = index.search("kinase inhibitors EGFR", k=3)
    after = loaded.search("kinase inhibitors EGFR", k=3)
    assert [(h.chunk, round(h.score, 5)) for h in before] == [(h.chunk, round(h.score, 5)) for h in after]


def test_load_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PaperIndex.load(tmp_path / "nothing_here", fake_embedder)


def test_load_rejects_a_different_embedding_model(index, tmp_path):
    index.save(tmp_path / "idx")
    with pytest.raises(ValueError):
        PaperIndex.load(tmp_path / "idx", NamedEmbedder())
