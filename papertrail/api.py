"""
Day 6: the web API.

    python -m uvicorn papertrail.api:app --port 8000        (from the project root)
    then open http://127.0.0.1:8000/docs for an interactive page where every endpoint can be tried.

Settings come from environment variables (all optional):
    PAPERTRAIL_INDEX_DIR (data/index)   PAPERTRAIL_PAPERS_DIR (data/papers)
    PAPERTRAIL_MODEL (gemma3:1b)        PAPERTRAIL_MODE (hybrid | dense | rerank)
    DATABASE_URL (PostgreSQL, enables history and logging)

Endpoints are plain `def` functions on purpose: FastAPI runs them in worker threads, so a slow answer
(local models take a while) does not block the other endpoints.
"""

import os
from typing import Callable, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field

from papertrail.service import MAX_PDF_BYTES, DocumentError, NoDocumentsError, PaperTrailService


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=5, ge=1, le=10, description="how many passages to retrieve")


class CitationOut(BaseModel):
    marker: str
    doc: str
    page: int


class PassageOut(BaseModel):
    marker: str
    doc: str
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    answered: bool
    citations: List[CitationOut]
    invalid_citations: List[int]
    ungrounded_figures: List[str]
    passages: List[PassageOut]
    mode: str
    model: str
    duration_ms: int


class DocumentOut(BaseModel):
    name: str
    chunks: int
    last_page: int


class UploadResponse(BaseModel):
    document: str
    replaced: bool
    chunks: int
    total_chunks: int
    documents: int


def build_default_service() -> PaperTrailService:
    """Real components: local embedding model, Ollama, optional PostgreSQL. Slow to create, so it is made lazily."""
    from papertrail.generate import OllamaClient
    from papertrail.index import SentenceTransformerEmbedder
    from papertrail.retrieve import CrossEncoderReranker

    mode = os.environ.get("PAPERTRAIL_MODE", "hybrid")
    model = os.environ.get("PAPERTRAIL_MODEL", "gemma3:1b")
    store = None
    if os.environ.get("DATABASE_URL"):
        from papertrail.store import Store

        store = Store(os.environ["DATABASE_URL"])
    return PaperTrailService(
        index_dir=os.environ.get("PAPERTRAIL_INDEX_DIR", "data/index"),
        papers_dir=os.environ.get("PAPERTRAIL_PAPERS_DIR", "data/papers"),
        embedder=SentenceTransformerEmbedder(),
        llm=OllamaClient(model=model, timeout=300),
        model_name=model,
        mode=mode,
        reranker=CrossEncoderReranker() if mode == "rerank" else None,
        store=store,
    )


def create_app(service_factory: Optional[Callable[[], PaperTrailService]] = None) -> FastAPI:
    app = FastAPI(
        title="PaperTrail",
        description="Ask questions about research papers and get answers with page-level citations.",
        version="0.1.0",
    )
    app.state.service_factory = service_factory or build_default_service
    app.state.service = None

    def get_service(request: Request) -> PaperTrailService:
        if request.app.state.service is None:  # created on first use, not at import time
            request.app.state.service = request.app.state.service_factory()
        return request.app.state.service

    @app.get("/health")
    def health(request: Request):
        return get_service(request).health()

    @app.get("/documents", response_model=List[DocumentOut])
    def list_documents(request: Request):
        return get_service(request).documents()

    @app.post("/upload", response_model=UploadResponse, status_code=201)
    def upload(request: Request, file: UploadFile = File(...)):
        data = file.file.read(MAX_PDF_BYTES + 1)
        try:
            return get_service(request).add_pdf(file.filename or "", data)
        except DocumentError as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.delete("/documents/{name}", status_code=204)
    def delete_document(request: Request, name: str):
        try:
            get_service(request).remove_document(name)
        except DocumentError as error:
            raise HTTPException(status_code=400, detail=str(error))
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="no such document")

    @app.post("/ask", response_model=AskResponse)
    def ask(request: Request, body: AskRequest):
        try:
            return get_service(request).ask(body.question, k=body.k)
        except NoDocumentsError as error:
            raise HTTPException(status_code=409, detail=str(error))
        except RuntimeError as error:  # the language model (Ollama) is unreachable or too slow
            raise HTTPException(status_code=503, detail=str(error))

    @app.get("/history")
    def history(request: Request, limit: int = Query(default=20, ge=1, le=200)):
        return get_service(request).history(limit)

    return app


app = create_app()
