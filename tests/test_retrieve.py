import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.index import PaperIndex  # noqa: E402
from papertrail.ingest import Chunk  # noqa: E402
from papertrail.retrieve import BM25, HybridRetriever, tokenize  # noqa: E402


def test_tokenize_lowercases_keeps_mutation_names_and_drops_stopwords():
    assert tokenize("What is the C797S mutation?") == ["c797s", "mutation"]


def test_bm25_ranks_the_passage_with_the_rare_term_first():
    docs = ["EGFR signalling in cells", "the C797S mutation blocks binding", "cells and signalling pathways"]
    scores = BM25(docs).scores("C797S")
    assert scores[1] > 0 and scores[0] == 0 and scores[2] == 0


def test_bm25_ignores_unknown_query_terms():
    assert BM25(["alpha beta"]).scores("zzz") == [0.0]


def noisy_embedder(texts):
    """Vectors unrelated to meaning, so only the keyword side can find the right passage."""
    vectors = np.zeros((len(texts), 64), dtype="float32")
    for row, text in enumerate(texts):
        rng = np.random.default_rng(zlib.crc32(text.encode()))
        vectors[row] = rng.normal(size=64)
    return vectors


CHUNKS = [
    Chunk("a.pdf", 1, 0, "general background about lung cancer treatment"),
    Chunk("a.pdf", 2, 1, "the C797S mutation prevents covalent binding of osimertinib"),
    Chunk("b.pdf", 3, 2, "fingerprints encode molecular substructures as bits"),
    Chunk("b.pdf", 4, 3, "scaffold splits keep related molecules together"),
]


@pytest.fixture
def index():
    pytest.importorskip("faiss")
    idx = PaperIndex(noisy_embedder)
    idx.build(CHUNKS)
    return idx


def test_hybrid_finds_the_keyword_match_that_dense_search_misses(index):
    hits = HybridRetriever(index).search("C797S", k=2)
    assert hits[0].chunk.page == 2


def test_hits_keep_cosine_scores_and_ranks(index):
    hits = HybridRetriever(index).search("C797S", k=3)
    assert [h.rank for h in hits] == [1, 2, 3]
    assert all(-1.0 <= h.score <= 1.0001 for h in hits)


def test_reranker_has_the_final_say(index):
    def prefers_scaffold(query, passages):
        return [10.0 if "scaffold" in p else 0.0 for p in passages]

    hits = HybridRetriever(index, reranker=prefers_scaffold).search("C797S", k=2)
    assert hits[0].chunk.page == 4
