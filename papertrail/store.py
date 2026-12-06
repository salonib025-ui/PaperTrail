"""
PostgreSQL storage for PaperTrail metadata.

FAISS keeps the vectors. PostgreSQL keeps what a database is good at: which documents and chunks exist,
and a history of every question asked (answer, whether it was refused, timing, which pages were cited).
That history is what the reports and, later, the web API read from.

Connect with a DSN such as  postgresql://postgres:postgres@localhost:5432/papertrail
"""

from pathlib import Path
from typing import Dict, List, Sequence

from papertrail.generate import Answer
from papertrail.ingest import Chunk

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


class Store:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self):
        import psycopg  # imported here so the rest of PaperTrail works without a database driver
        from psycopg.rows import dict_row

        return psycopg.connect(self.dsn, row_factory=dict_row)

    # ---------- setup and sync ----------

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(SCHEMA_PATH.read_text(encoding="utf-8"))

    def sync_chunks(self, chunks: Sequence[Chunk]) -> Dict[str, int]:
        """Make the database mirror the index: add or replace each document's chunks, drop documents that are gone."""
        if not chunks:
            raise ValueError("no chunks to sync (refusing to empty the database)")
        by_doc: Dict[str, List[Chunk]] = {}
        for chunk in chunks:
            by_doc.setdefault(chunk.doc, []).append(chunk)

        with self._connect() as conn, conn.cursor() as cur:
            for name, items in by_doc.items():
                cur.execute(
                    "INSERT INTO documents (name, last_page) VALUES (%s, %s) "
                    "ON CONFLICT (name) DO UPDATE SET last_page = EXCLUDED.last_page RETURNING id",
                    (name, max(c.page for c in items)),
                )
                document_id = cur.fetchone()["id"]
                cur.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
                cur.executemany(
                    "INSERT INTO chunks (document_id, chunk_index, page, text) VALUES (%s, %s, %s, %s)",
                    [(document_id, c.index, c.page, c.text) for c in items],
                )
            cur.execute("DELETE FROM documents WHERE NOT (name = ANY(%s))", (list(by_doc),))
        return {"documents": len(by_doc), "chunks": len(chunks)}

    # ---------- history ----------

    def log_query(self, answer: Answer, mode: str, model: str, duration_ms: int) -> int:
        top_score = answer.hits[0].score if answer.hits else None
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO query_log (question, retrieval_mode, llm_model, answered, answer_text, "
                "top_score, ungrounded, duration_ms) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (answer.question, mode, model, answer.answered, answer.text, top_score,
                 list(answer.ungrounded), duration_ms),
            )
            query_id = cur.fetchone()["id"]
            if answer.citations:
                cur.executemany(
                    "INSERT INTO query_citations (query_id, marker, doc, page) VALUES (%s, %s, %s, %s)",
                    [(query_id, c.number, c.doc, c.page) for c in answer.citations],
                )
        return query_id

    # ---------- reports ----------

    def document_stats(self) -> List[dict]:
        with self._connect() as conn:
            return conn.execute("SELECT name, last_page, n_chunks FROM document_stats").fetchall()

    def usage_summary(self) -> dict:
        with self._connect() as conn:
            return conn.execute(
                "SELECT count(*) AS total, "
                "count(*) FILTER (WHERE answered) AS answered, "
                "count(*) FILTER (WHERE cardinality(ungrounded) > 0) AS withheld, "
                "coalesce(avg(duration_ms)::int, 0) AS avg_ms "
                "FROM query_log"
            ).fetchone()

    def top_cited_pages(self, limit: int = 10) -> List[dict]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT doc, page, count(*) AS times_cited FROM query_citations "
                "GROUP BY doc, page ORDER BY times_cited DESC, doc, page LIMIT %s",
                (limit,),
            ).fetchall()

    def recent_queries(self, limit: int = 10) -> List[dict]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT id, asked_at, question, answered, duration_ms FROM query_log "
                "ORDER BY asked_at DESC, id DESC LIMIT %s",
                (limit,),
            ).fetchall()
