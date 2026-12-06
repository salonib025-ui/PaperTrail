# PaperTrail: Research Paper Q&A with Page-Level Citations

**Status: in progress.** A retrieval-augmented question answering tool for scientific papers. Every answer is meant to point to the page it came from.

## Progress

- [x] Day 1: read PDFs page by page and split them into page-tagged chunks
- [x] Day 2: embeddings and FAISS search
- [x] Day 3: answer generation with a local LLM (Ollama) and citations
- [x] Day 4: evaluation set and retrieval metrics (Hit Rate@K, MRR, not-found threshold)
- [x] Day 5: improve retrieval (hybrid keyword + embedding search, reranker), compare with the Day 4 baseline
- [x] PostgreSQL store for document metadata and query history (`db/schema.sql`)
- [ ] Day 6: FastAPI backend (`/upload`, `/ask`)
- [ ] Day 7: Streamlit interface, tests, screenshots, write-up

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

## Results

Evaluated on 24 questions (19 answerable, 5 unanswerable) over 5 open-access papers. The question set was drafted with the help of an AI assistant and each page label was checked against the PDF text; it is small, so one question is worth about 5 points. Run it yourself with `scripts/evaluate.py` and `scripts/evaluate_answers.py`.

**Retrieval** (does the right paper and page appear in the top results?)

| Mode | Hit Rate@1 | Hit Rate@5 | Hit Rate@10 | MRR |
|---|---|---|---|---|
| Embeddings only (dense) | 63% | 84% | 95% | 0.733 |
| Hybrid: embeddings + BM25 keywords | 89% | 95% | 95% | 0.912 |
| Hybrid + cross-encoder reranker | 89% | 95% | 100% | 0.928 |

Hybrid search is the main gain; the reranker adds little here for the extra model and time.

**End to end** (`gemma3:1b` via Ollama, hybrid retrieval, CPU only, about 100 s per question)

| Measure | Result |
|---|---|
| Answerable questions answered | 100% |
| ...and cited a correct paper and page | 89% |
| ...and contained the expected key facts (15 checked) | 60% |
| Unanswerable questions refused | 100% (5 of 5) |

Reading these honestly:
- A correct citation does not mean a correct answer. Several answers cite the right page but state a wrong figure, for example Gradient Boosting's accuracy given as Random Forest's.
- Two of the five refusals come from a groundedness check (answers containing figures that appear in no retrieved passage are withheld). That check was added after seeing those two failures on this same question set, so it needs fresh questions before it can be called general.
- The small local model often cites passages that do not support its answer, and sometimes mixes up papers. A larger model would likely do better but was too slow on this machine (`gemma3:4b` timed out).

## Known limitations

- Scanned (image-only) PDFs are not supported.
- Answer quality is limited by the small local model; the not-found threshold (`min_score`) on cosine similarity alone separates answerable from unanswerable questions poorly.
- Page numbers are PDF page indices, not the page labels printed on the paper.

## Design notes

- Each chunk comes from exactly one page, so page citations are always accurate. The cost is that a sentence crossing a page break is split in two.
- If the best retrieved passage scores below `min_score` (default 0.25), PaperTrail answers "not found" without calling the LLM. The value is a starting point; the day 6 evaluation will tune it.
- Citations are the passage numbers the model writes, mapped back to document and page. Numbers that do not match a retrieved passage are flagged.
- Scanned PDFs (images only) are not supported yet.
