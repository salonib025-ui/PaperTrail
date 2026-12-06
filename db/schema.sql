-- PaperTrail metadata. Vectors stay in FAISS; this database holds documents, chunks and query history.
-- Safe to run repeatedly (everything is IF NOT EXISTS / OR REPLACE).

CREATE TABLE IF NOT EXISTS documents (
    id        SERIAL PRIMARY KEY,
    name      TEXT        NOT NULL UNIQUE,
    last_page INTEGER     NOT NULL CHECK (last_page >= 1),
    added_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          SERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,                    -- same numbering as in the FAISS index
    page        INTEGER NOT NULL CHECK (page >= 1),
    text        TEXT    NOT NULL,
    UNIQUE (document_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_document_page ON chunks (document_id, page);

CREATE TABLE IF NOT EXISTS query_log (
    id             SERIAL PRIMARY KEY,
    asked_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    question       TEXT    NOT NULL,
    retrieval_mode TEXT    NOT NULL CHECK (retrieval_mode IN ('dense', 'hybrid', 'rerank')),
    llm_model      TEXT,
    answered       BOOLEAN NOT NULL,                 -- false = refused, unusable or withheld
    answer_text    TEXT    NOT NULL,
    top_score      REAL,                             -- cosine similarity of the best passage
    ungrounded     TEXT[]  NOT NULL DEFAULT '{}',    -- figures that no passage contained
    duration_ms    INTEGER CHECK (duration_ms >= 0)
);
CREATE INDEX IF NOT EXISTS idx_query_log_asked_at ON query_log (asked_at DESC);

-- Document name and page are copied here on purpose, so history survives re-indexing.
CREATE TABLE IF NOT EXISTS query_citations (
    query_id INTEGER NOT NULL REFERENCES query_log(id) ON DELETE CASCADE,
    marker   INTEGER NOT NULL,                       -- the S-number the model cited
    doc      TEXT    NOT NULL,
    page     INTEGER NOT NULL,
    PRIMARY KEY (query_id, marker)
);

CREATE OR REPLACE VIEW document_stats AS
SELECT d.name, d.last_page, count(c.id) AS n_chunks
FROM documents d
LEFT JOIN chunks c ON c.document_id = d.id
GROUP BY d.id, d.name, d.last_page
ORDER BY d.name;
