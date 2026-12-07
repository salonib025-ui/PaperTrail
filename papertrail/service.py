"""
Day 6: the application logic behind the web API, with no web framework in it (so it is easy to test).

  upload a PDF  -> save it, re-read every PDF in the papers folder, rebuild and save the index
  ask           -> retrieve, generate, check, log to PostgreSQL if configured
  history       -> recent questions from PostgreSQL

Uploads rebuild the whole index. That re-embeds every chunk (about 15 seconds for 400 chunks on a laptop),
which is simple and always correct; adding vectors incrementally is a possible later optimisation.
"""

import re
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from papertrail.generate import Answer, ask as generate_answer
from papertrail.index import PaperIndex
from papertrail.ingest import Chunk, ingest_pdf
from papertrail.retrieve import HybridRetriever

MAX_PDF_BYTES = 50 * 1024 * 1024


class DocumentError(ValueError):
    """The uploaded or requested document cannot be used (bad name, not a PDF, no text, ...)."""


class NoDocumentsError(LookupError):
    """There is nothing indexed yet, so there is nothing to search."""


def safe_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name                  # drop any folder part
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    if not base.lower().endswith(".pdf") or len(base) <= 4:
        raise DocumentError("only .pdf files are accepted")
    return base[:150]


class PaperTrailService:
    def __init__(
        self,
        index_dir,
        papers_dir,
        embedder,
        llm: Callable,
        model_name: str,
        mode: str = "hybrid",
        reranker=None,
        store=None,
        k: int = 5,
        min_score: float = 0.25,
        ingest: Callable[[Path], List[Chunk]] = ingest_pdf,
    ):
        if mode not in ("dense", "hybrid", "rerank"):
            raise ValueError("mode must be dense, hybrid or rerank")
        if mode == "rerank" and reranker is None:
            raise ValueError("mode 'rerank' needs a reranker")
        self.index_dir, self.papers_dir = Path(index_dir), Path(papers_dir)
        self.embedder, self.llm, self.model_name = embedder, llm, model_name
        self.mode, self.reranker, self.store = mode, reranker, store
        self.k, self.min_score, self.ingest = k, min_score, ingest
        self._lock = threading.RLock()
        self._index: Optional[PaperIndex] = None
        self._searcher = None
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._set_index(PaperIndex.load(self.index_dir, embedder))
        except FileNotFoundError:
            pass

    # ---------- index management ----------

    def _set_index(self, index: PaperIndex) -> None:
        self._index = index
        if self.mode == "dense":
            self._searcher = index
        else:
            self._searcher = HybridRetriever(index, reranker=self.reranker if self.mode == "rerank" else None)

    def _rebuild(self) -> None:
        chunks: List[Chunk] = []
        for pdf in sorted(self.papers_dir.glob("*.pdf")):
            chunks.extend(self.ingest(pdf))
        if not chunks:
            for leftover in ("vectors.faiss", "chunks.json", "meta.json"):
                (self.index_dir / leftover).unlink(missing_ok=True)
            self._index, self._searcher = None, None
            return
        index = PaperIndex(self.embedder)
        index.build(chunks)
        index.save(self.index_dir)
        self._set_index(index)
        if self.store is not None:
            try:
                self.store.sync_chunks(chunks)
            except Exception:  # the database is optional: never fail an upload because of it
                pass

    def documents(self) -> List[dict]:
        counts: Dict[str, dict] = {}
        for chunk in (self._index.chunks if self._index else []):
            entry = counts.setdefault(chunk.doc, {"name": chunk.doc, "chunks": 0, "last_page": 0})
            entry["chunks"] += 1
            entry["last_page"] = max(entry["last_page"], chunk.page)
        return sorted(counts.values(), key=lambda d: d["name"])

    def add_pdf(self, filename: str, data: bytes) -> dict:
        name = safe_filename(filename)
        if not data.startswith(b"%PDF-"):
            raise DocumentError("this file is not a PDF")
        if len(data) > MAX_PDF_BYTES:
            raise DocumentError(f"the PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB")

        with self._lock:
            target = self.papers_dir / name
            previous = target.read_bytes() if target.exists() else None
            target.write_bytes(data)
            try:
                try:
                    new_chunks = self.ingest(target)
                except Exception as error:
                    raise DocumentError(f"could not read this PDF: {error}") from error
                if not new_chunks:
                    raise DocumentError("no text could be extracted (scanned, image-only PDFs are not supported)")
                self._rebuild()
            except Exception:
                if previous is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_bytes(previous)
                raise
            return {
                "document": name,
                "replaced": previous is not None,
                "chunks": len(new_chunks),
                "total_chunks": len(self._index.chunks) if self._index else 0,
                "documents": len(self.documents()),
            }

    def remove_document(self, name: str) -> None:
        name = safe_filename(name)
        with self._lock:
            target = self.papers_dir / name
            if not target.exists():
                raise FileNotFoundError(name)
            target.unlink()
            self._rebuild()

    # ---------- asking ----------

    def ask(self, question: str, k: Optional[int] = None) -> dict:
        if self._searcher is None:
            raise NoDocumentsError("no documents are indexed yet; upload a PDF first")
        started = time.time()
        answer: Answer = generate_answer(question, self._searcher, self.llm, k=k or self.k, min_score=self.min_score)
        duration_ms = int((time.time() - started) * 1000)

        if self.store is not None:
            try:
                self.store.log_query(answer, self.mode, self.model_name, duration_ms)
            except Exception:  # logging must never break answering
                pass

        return {
            "question": answer.question,
            "answer": answer.text,
            "answered": answer.answered,
            "citations": [{"marker": f"S{c.number}", "doc": c.doc, "page": c.page} for c in answer.citations],
            "invalid_citations": answer.invalid_citations,
            "ungrounded_figures": answer.ungrounded,
            "passages": [
                {"marker": f"S{i}", "doc": h.chunk.doc, "page": h.chunk.page,
                 "score": round(h.score, 3), "text": h.chunk.text[:700]}
                for i, h in enumerate(answer.hits, start=1)
            ],
            "mode": self.mode,
            "model": self.model_name,
            "duration_ms": duration_ms,
        }

    def history(self, limit: int = 20) -> List[dict]:
        if self.store is None:
            return []
        rows = self.store.recent_queries(limit)
        return [{**row, "asked_at": row["asked_at"].isoformat() if hasattr(row["asked_at"], "isoformat") else row["asked_at"]}
                for row in rows]

    def health(self) -> dict:
        return {
            "status": "ok",
            "documents": len(self.documents()),
            "chunks": len(self._index.chunks) if self._index else 0,
            "mode": self.mode,
            "model": self.model_name,
            "database": self.store is not None,
        }
