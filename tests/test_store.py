"""
Tests for the PostgreSQL store. They need a real database, so they only run when TEST_DATABASE_URL is set,
for example:
    $env:TEST_DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/papertrail_test"
The tests DROP the PaperTrail tables first, so point this at a throwaway database, never your real one.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.generate import Answer, Citation  # noqa: E402
from papertrail.index import SearchHit  # noqa: E402
from papertrail.ingest import Chunk  # noqa: E402
from papertrail.store import Store  # noqa: E402

pytest.importorskip("psycopg")
DSN = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="set TEST_DATABASE_URL to run the PostgreSQL tests")

CHUNKS = [
    Chunk("a.pdf", 1, 0, "alpha text"),
    Chunk("a.pdf", 2, 1, "beta text"),
    Chunk("b.pdf", 5, 0, "gamma text"),
]


@pytest.fixture
def store():
    s = Store(DSN)
    with s._connect() as conn:
        conn.execute("DROP VIEW IF EXISTS document_stats; DROP TABLE IF EXISTS query_citations, query_log, chunks, documents CASCADE")
    s.init_schema()
    return s


def make_answer(answered=True, citations=(), ungrounded=()):
    hit = SearchHit(rank=1, score=0.61, chunk=CHUNKS[1])
    return Answer("What is beta?", "Beta is a thing [S1].", [hit], list(citations), [], answered, list(ungrounded))


def test_init_schema_can_run_twice(store):
    store.init_schema()


def test_sync_chunks_stores_documents_and_counts(store):
    assert store.sync_chunks(CHUNKS) == {"documents": 2, "chunks": 3}
    stats = {row["name"]: row for row in store.document_stats()}
    assert stats["a.pdf"]["n_chunks"] == 2 and stats["a.pdf"]["last_page"] == 2
    assert stats["b.pdf"]["n_chunks"] == 1


def test_sync_chunks_is_repeatable_and_removes_documents_that_are_gone(store):
    store.sync_chunks(CHUNKS)
    store.sync_chunks(CHUNKS)  # no duplicates
    assert sum(row["n_chunks"] for row in store.document_stats()) == 3
    store.sync_chunks([CHUNKS[0]])
    assert [row["name"] for row in store.document_stats()] == ["a.pdf"]


def test_sync_chunks_refuses_to_empty_the_database(store):
    with pytest.raises(ValueError):
        store.sync_chunks([])


def test_log_query_and_reports(store):
    store.log_query(make_answer(citations=[Citation(1, "a.pdf", 2)]), "hybrid", "gemma3:1b", 1200)
    store.log_query(make_answer(answered=False, ungrounded=["10 days"]), "hybrid", "gemma3:1b", 800)

    summary = store.usage_summary()
    assert (summary["total"], summary["answered"], summary["withheld"], summary["avg_ms"]) == (2, 1, 1, 1000)
    assert store.top_cited_pages() == [{"doc": "a.pdf", "page": 2, "times_cited": 1}]
    assert [row["answered"] for row in store.recent_queries()] == [False, True]  # newest first


def test_usage_summary_on_an_empty_log(store):
    assert store.usage_summary()["total"] == 0
