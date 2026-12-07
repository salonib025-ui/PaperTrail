"""Shared fixtures for the service and API tests: fake embedder, fake LLM, fake PDF reader, fake store."""

import sys
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.ingest import Chunk  # noqa: E402
from papertrail.service import PaperTrailService  # noqa: E402

PDF = b"%PDF-1.4 "


def fake_embedder(texts):
    vectors = np.zeros((len(texts), 128), dtype="float32")
    for row, text in enumerate(texts):
        for word in text.lower().split():
            vectors[row, zlib.crc32(word.encode()) % 128] += 1.0
    return vectors


def fake_ingest(path):
    """Stands in for PyMuPDF: the 'PDF' text is whatever follows the %PDF- header; one chunk per file."""
    body = Path(path).read_bytes().decode("utf-8", errors="ignore").replace("%PDF-1.4", "").strip()
    if "BROKEN" in body:
        raise RuntimeError("cannot open document")
    return [Chunk(Path(path).name, 1, 0, body)] if body else []


class FakeStore:
    def __init__(self, fail=False):
        self.fail, self.logged, self.synced = fail, [], 0

    def log_query(self, answer, mode, model, duration_ms):
        if self.fail:
            raise RuntimeError("database down")
        self.logged.append((answer.question, mode, model))
        return len(self.logged)

    def sync_chunks(self, chunks):
        if self.fail:
            raise RuntimeError("database down")
        self.synced += 1

    def recent_queries(self, limit):
        return [{"id": 1, "asked_at": datetime(2026, 12, 7, 10, 0), "question": q, "answered": True, "duration_ms": 5}
                for q, _, _ in self.logged][:limit]


@pytest.fixture
def make_service(tmp_path):
    pytest.importorskip("faiss")

    def build(llm=None, store=None, mode="hybrid", min_score=0.1):
        return PaperTrailService(
            index_dir=tmp_path / "index",
            papers_dir=tmp_path / "papers",
            embedder=fake_embedder,
            llm=llm or (lambda messages: "It is described here [S1]."),
            model_name="fake-llm",
            mode=mode,
            store=store,
            min_score=min_score,
            ingest=fake_ingest,
        )

    return build
