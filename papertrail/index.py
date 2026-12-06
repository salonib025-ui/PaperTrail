"""
Day 2: embed chunks and search them.

Every chunk becomes a vector (a list of numbers that captures its meaning). A question is turned into
a vector the same way, and FAISS finds the chunks whose vectors point in the most similar direction
(cosine similarity). Chunks keep their page number, so every search hit can be cited.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List, Sequence, Union

import numpy as np

from papertrail.ingest import Chunk

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# An embedder turns a list of texts into a 2D array: one row (vector) per text.
Embedder = Callable[[Sequence[str]], np.ndarray]


class SentenceTransformerEmbedder:
    """Local embedding model. The first use downloads it (about 90 MB) and caches it."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer  # imported here: it is a heavy library

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        vectors = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=len(texts) > 200,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype="float32")


@dataclass(frozen=True)
class SearchHit:
    rank: int      # 1 = best match
    score: float   # cosine similarity: closer to 1 means more similar
    chunk: Chunk


class PaperIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: List[Chunk] = []
        self._index = None  # the FAISS index, created by build() or load()

    # ---------- building and searching ----------

    def build(self, chunks: Sequence[Chunk]) -> None:
        import faiss

        if not chunks:
            raise ValueError("no chunks to index")
        vectors = self._embed([chunk.text for chunk in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])  # inner product on unit vectors = cosine similarity
        index.add(vectors)
        self._index = index
        self.chunks = list(chunks)

    def search(self, query: str, k: int = 5) -> List[SearchHit]:
        if self._index is None:
            raise RuntimeError("the index is empty: call build() or load() first")
        if not query or not query.strip():
            raise ValueError("query is empty")

        k = max(1, min(k, len(self.chunks)))
        scores, ids = self._index.search(self._embed([query]), k)

        hits: List[SearchHit] = []
        for rank, (score, chunk_id) in enumerate(zip(scores[0], ids[0]), start=1):
            if chunk_id == -1:  # FAISS pads with -1 when it has fewer than k results
                continue
            hits.append(SearchHit(rank=rank, score=float(score), chunk=self.chunks[int(chunk_id)]))
        return hits

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        import faiss

        vectors = np.ascontiguousarray(self.embedder(texts), dtype="float32")
        faiss.normalize_L2(vectors)  # unit length, so inner product equals cosine similarity
        return vectors

    # ---------- saving and loading ----------

    def save(self, directory: Union[str, Path]) -> None:
        import faiss

        if self._index is None:
            raise RuntimeError("nothing to save: build the index first")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / "vectors.faiss"))
        (directory / "chunks.json").write_text(
            json.dumps([asdict(chunk) for chunk in self.chunks]), encoding="utf-8"
        )
        meta = {"model": getattr(self.embedder, "model_name", "custom"), "num_chunks": len(self.chunks)}
        (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: Union[str, Path], embedder: Embedder) -> "PaperIndex":
        import faiss

        directory = Path(directory)
        if not (directory / "vectors.faiss").exists():
            raise FileNotFoundError(f"No index found in {directory}. Run scripts/build_index.py first.")

        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        current = getattr(embedder, "model_name", "custom")
        if meta["model"] != current:
            raise ValueError(
                f"This index was built with '{meta['model']}' but you passed '{current}'. "
                "Questions must be embedded with the same model as the chunks; rebuild the index."
            )

        index = cls(embedder)
        index._index = faiss.read_index(str(directory / "vectors.faiss"))
        raw = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        index.chunks = [Chunk(**item) for item in raw]
        return index
