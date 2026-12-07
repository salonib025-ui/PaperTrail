# PaperTrail: Research Paper Q&A with Page-Level Citations

**Status: in progress.** A retrieval-augmented question answering tool for scientific papers. Every answer is meant to point to the page it came from.

## Progress

- [x] Day 1: read PDFs page by page and split them into page-tagged chunks
- [x] Day 2: embeddings and FAISS search
- [x] Day 3: answer generation with a local LLM (Ollama) and citations
- [x] Day 4: evaluation set and retrieval metrics (Hit Rate@K, MRR, not-found threshold)
- [x] Day 5: improve retrieval (hybrid keyword + embedding search, reranker), compare with the Day 4 baseline
- [x] PostgreSQL store for document metadata and query history (`db/schema.sql`)
- [x] Day 6: FastAPI backend (`/upload`, `/ask`)
- [ ] Day 7a: Streamlit interface (written and unit-tested at the API layer; still to be checked in a real browser session)
- [ ] Day 7b: screenshots and final write-up

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Try it

Put PDFs in `data/papers/`, then (the first index build downloads a ~90 MB embedding model):

```
python scripts/show_chunks.py data/papers/your_paper.pdf
python scripts/build_index.py
python scripts/search.py "your question here"
python scripts/ask.py "your question here"   # needs Ollama, see below
python scripts/evaluate.py                    # retrieval metrics from eval/questions.json
python scripts/evaluate.py --mode hybrid      # embeddings + BM25 keyword search
python scripts/evaluate.py --mode rerank      # + cross-encoder reranker (downloads ~90 MB)
python scripts/evaluate_answers.py --model gemma3:4b   # end to end: answers, citations, refusals (needs Ollama)
python -m pytest tests -v
```

### Answers with citations (Ollama)

Install [Ollama](https://ollama.com), keep the app running, and pull a small model once:

```
ollama pull gemma3:1b
```

Useful flags: `--model gemma3:1b` (faster), `--k 4`, `--show-passages`, `--min-score 0.3`.

## Database (PostgreSQL, optional)

FAISS stores the vectors. PostgreSQL stores the metadata and history: documents, chunks with page numbers, and a log of every question (answer, refused or not, timing, cited pages). Schema: `db/schema.sql`.

```
docker run --name papertrail-db -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=papertrail -p 5432:5432 -d postgres:16
$env:DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/papertrail"   # PowerShell
python scripts/sync_db.py          # create tables, copy the index's chunk records
python scripts/ask.py "your question"   # now also logs the question and its citations
python scripts/db_report.py        # documents, usage summary, most-cited pages, recent questions
```

The database tests only run when `TEST_DATABASE_URL` points at a throwaway database (they drop the tables).

## Web API

```
python -m uvicorn papertrail.api:app --port 8000      # run from the project root, venv active
```

Then open http://127.0.0.1:8000/docs for an interactive page where every endpoint can be tried.

| Endpoint | What it does |
|---|---|
| `POST /upload` | upload a PDF; it is saved, indexed and (if configured) synced to PostgreSQL |
| `GET /documents` | indexed documents with chunk counts |
| `DELETE /documents/{name}` | remove a document and rebuild the index |
| `POST /ask` | `{"question": "...", "k": 5}` returns the answer, citations (document and page), the retrieved passages and timing |
| `GET /history` | recent questions (needs `DATABASE_URL`) |
| `GET /health` | status, document count, mode, model |

Settings are environment variables: `PAPERTRAIL_MODEL` (default `gemma3:1b`), `PAPERTRAIL_MODE` (`hybrid`, `dense` or `rerank`), `PAPERTRAIL_INDEX_DIR`, `PAPERTRAIL_PAPERS_DIR`, `DATABASE_URL`.

Uploading rebuilds the whole index (simple and always consistent; it re-embeds every chunk). Answers can take a minute or more with a local model on CPU.

## Web interface

Two terminals, both from the project root with the venv active (and the Ollama app running):

```
python -m uvicorn papertrail.api:app --port 8000
python -m streamlit run ui/app.py
```

The interface opens in your browser. Add PDFs in the sidebar, ask a question, and read the answer with its sources and the retrieved passages (tables are shown as labelled rows). The History tab lists past questions when the API runs with `DATABASE_URL` set.

## Results

Evaluated on 24 questions (19 answerable, 5 unanswerable) over 5 open-access papers. The question set was drafted with the help of an AI assistant and each page label was checked against the PDF text; it is small, so one question is worth about 5 points. Run it yourself with `scripts/evaluate.py` and `scripts/evaluate_answers.py`.

**Retrieval** (does the right paper and page appear in the top results?)

| Mode | Hit Rate@1 | Hit Rate@5 | Hit Rate@10 | MRR |
|---|---|---|---|---|
| Embeddings only (dense) | 63% | 84% | 95% | 0.733 |
| Hybrid: embeddings + BM25 keywords | 89% | 95% | 95% | 0.912 |
| Hybrid + cross-encoder reranker | 89% | 95% | 100% | 0.928 |

Hybrid search is the main gain; the reranker adds little here for the extra model and time.

With table-aware ingestion (tables read as labelled rows such as `Model: Random Forest; Accuracy: 90.96%`), hybrid Hit Rate@1 is 84% and MRR 0.879. A per-question comparison showed that table chunks now outrank the prose passage on a few questions, so rank-1 retrieval is slightly lower, while the Random Forest holdout question now gets the right figure (90.96%).

**End to end** (`gemma3:1b` via Ollama, hybrid retrieval, CPU only)

| Measure | Flat index, earlier run (temperature 0.1) | Table-aware, run 1 (temperature 0) | Table-aware, run 2 (temperature 0) |
|---|---|---|---|
| Answerable questions answered | 100% | 95% | 95% |
| ...and cited a correct paper and page | 89% | 84% | 84% |
| ...and contained the expected key facts (15 checked) | 60% | 60% | 67% |
| Unanswerable questions refused | 100% (5 of 5) | 80% | 80% |
| Answers with a figure cited to the wrong passage | not measured | 9 of 24 | 8 of 24 |

Reading these honestly:
- The table-aware index did not clearly change end-to-end quality. The differences between columns are one or two questions each, which is within run-to-run noise. Run 1 and run 2 used the same settings, yet the question that was wrongly refused changed, so temperature 0 reduces but does not remove variation.
- A correct citation does not mean a correct answer. Several answers cite the right page but state a wrong figure, and the fact check only looks for expected facts in the text, so it is lenient.
- Answers containing figures that appear in no retrieved passage are withheld (1 of 24 per run). That check was added after seeing failures on this same question set, so it needs fresh questions before it can be called general.
- A second check flags a figure cited to a passage that does not contain it. It found a real case: "500 trees [S5]" where the 500 comes from another passage. Its count (8 or 9 of 24) overstates real errors: I refined it once after seeing false positives on mutation names, IDs and years, and some flags still need manual checking. Treat it as a pointer to answers to inspect, not as an error rate.
- One out-of-scope question (approved daily dose) is still answered with unrelated trial text, because the cosine threshold separates answerable from unanswerable questions poorly.
- A larger model would likely do better but was too slow on this machine (`gemma3:4b` timed out).

## Known limitations

- Scanned (image-only) PDFs are not supported.
- Answer quality is limited by the small local model; the not-found threshold (`min_score`) on cosine similarity alone separates answerable from unanswerable questions poorly.
- Page numbers are PDF page indices, not the page labels printed on the paper.
- The question set is small (24) and drafted with AI help; the groundedness and wrong-citation checks were refined on the same set, so they need fresh questions.
- The wrong-citation check can still flag correct answers and is meant for inspection, not as a metric.
- About 10 to 100 seconds per answer on CPU with the local model, depending on the machine.

## Design notes

- Each chunk comes from exactly one page, so page citations are always accurate. The cost is that a sentence crossing a page break is split in two.
- If the best retrieved passage scores below `min_score` (default 0.25), PaperTrail answers "not found" without calling the LLM. The value is a starting point; the day 6 evaluation will tune it.
- Citations are the passage numbers the model writes, mapped back to document and page. Numbers that do not match a retrieved passage are flagged.
- Scanned PDFs (images only) are not supported yet.
