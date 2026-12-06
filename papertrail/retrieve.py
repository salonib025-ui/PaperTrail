"""
Day 5: better retrieval than embeddings alone.

1. Dense search (embeddings) finds passages that mean the same thing as the question.
2. BM25 keyword search finds passages that contain the question's rare words
   (gene and mutation names such as C797S or EGFR10 are things embeddings often blur).
3. Reciprocal rank fusion (RRF) merges the two rankings.
4. An optional cross-encoder reranker reads the question and each candidate together and
   re-orders the best candidates; it is slower but more precise.

Every hit keeps its cosine similarity as `score`, so the "not found" threshold keeps its meaning.
"""

import math
import re
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence

from papertrail.index import PaperIndex, SearchHit

STOPWORDS = frozenset(
    "a an and are as at be by for from how in is it of on or that the this to was were what when which who why with".split()
)

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# A reranker takes (question, passages) and returns one relevance score per passage.
Reranker = Callable[[str, Sequence[str]], Sequence[float]]


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    """Classic BM25 keyword scoring. Small enough to write ourselves, so there is no extra dependency."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tokens = [tokenize(d) for d in documents]
        self.counts = [Counter(t) for t in self.tokens]
        self.lengths = [len(t) for t in self.tokens]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        doc_freq: Counter = Counter()
        for counts in self.counts:
            doc_freq.update(counts.keys())
        n = len(self.tokens)
        self.idf: Dict[str, float] = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def scores(self, query: str) -> List[float]:
        terms = [t for t in tokenize(query) if t in self.idf]
        result = []
        for counts, length in zip(self.counts, self.lengths):
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1.0))
                    score += self.idf[term] * tf * (self.k1 + 1) / norm
            result.append(score)
        return result


class CrossEncoderReranker:
    """Local cross-encoder (the first use downloads about 90 MB)."""

    def __init__(self, model_name: str = DEFAULT_RERANKER):
        from sentence_transformers import CrossEncoder  # heavy import, kept lazy

        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def __call__(self, query: str, passages: Sequence[str]) -> List[float]:
        pairs = [(query, passage) for passage in passages]
        return [float(s) for s in self._model.predict(pairs)]


class HybridRetriever:
    def __init__(
        self,
        index: PaperIndex,
        reranker: Optional[Reranker] = None,
        pool: int = 20,
        rrf_k: int = 60,
    ):
        self.index = index
        self.reranker = reranker
        self.pool = pool      # how many fused candidates are kept (and reranked)
        self.rrf_k = rrf_k    # 60 is the usual RRF constant: it keeps one list from dominating
        self.bm25 = BM25([c.text for c in index.chunks])

    def search(self, query: str, k: int = 5) -> List[SearchHit]:
        chunks = self.index.chunks
        dense_hits = self.index.search(query, k=len(chunks))  # the full dense ranking (the index is small)
        cosine = {(h.chunk.doc, h.chunk.index): h.score for h in dense_hits}

        keyword_scores = self.bm25.scores(query)
        keyword_order = sorted(range(len(chunks)), key=lambda i: -keyword_scores[i])
        keyword_order = [i for i in keyword_order if keyword_scores[i] > 0]
        position = {(c.doc, c.index): i for i, c in enumerate(chunks)}

        fused: Dict[int, float] = {}
        for rank, hit in enumerate(dense_hits, start=1):
            i = position[(hit.chunk.doc, hit.chunk.index)]
            fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, i in enumerate(keyword_order, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)

        order = sorted(fused, key=lambda i: -fused[i])[: max(self.pool, k)]
        if self.reranker is not None and order:
            relevance = self.reranker(query, [chunks[i].text for i in order])
            order = [i for _, i in sorted(zip(relevance, order), key=lambda pair: -pair[0])]

        return [
            SearchHit(rank=rank, score=cosine[(chunks[i].doc, chunks[i].index)], chunk=chunks[i])
            for rank, i in enumerate(order[:k], start=1)
        ]
