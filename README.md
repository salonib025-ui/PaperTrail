# PaperTrail: Research Paper Q&A with Page-Level Citations

**Status: in progress.** A retrieval-augmented question answering tool for scientific papers. Every answer is meant to point to the page it came from.

## Progress

- [x] Day 1: read PDFs page by page and split them into page-tagged chunks
- [x] Day 2: embeddings and FAISS search
- [x] Day 3: answer generation with a local LLM (Ollama) and citations
- [x] Day 4: evaluation set and retrieval metrics (Hit Rate@K, MRR, not-found threshold)
- [ ] Day 5: improve retrieval (hybrid keyword + embedding search, reranker), compare with the Day 4 baseline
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
ollama pull phi4-mini
```

Useful flags: `--model gemma3:1b` (faster), `--k 4`, `--show-passages`, `--min-score 0.3`.

## Design notes

- Each chunk comes from exactly one page, so page citations are always accurate. The cost is that a sentence crossing a page break is split in two.
- If the best retrieved passage scores below `min_score` (default 0.25), PaperTrail answers "not found" without calling the LLM. The value is a starting point; the day 6 evaluation will tune it.
- Citations are the passage numbers the model writes, mapped back to document and page. Numbers that do not match a retrieved passage are flagged.
- Scanned PDFs (images only) are not supported yet.
