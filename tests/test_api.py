"""API tests. They need fastapi and httpx (pip install -r requirements.txt) and are skipped without them."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from conftest import PDF, FakeStore  # noqa: E402
from papertrail.api import create_app  # noqa: E402


@pytest.fixture
def client(make_service):
    service = make_service(store=FakeStore())
    return TestClient(create_app(service_factory=lambda: service))


def upload(client, name="a.pdf", content=PDF + b"kinase inhibitors block EGFR signalling"):
    return client.post("/upload", files={"file": (name, content, "application/pdf")})


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["documents"] == 0 and body["database"] is True


def test_upload_then_list_documents(client):
    response = upload(client)
    assert response.status_code == 201 and response.json()["document"] == "a.pdf"
    assert client.get("/documents").json() == [{"name": "a.pdf", "chunks": 1, "last_page": 1}]


def test_upload_rejects_non_pdfs(client):
    assert upload(client, name="notes.txt").status_code == 400
    assert upload(client, content=b"plain text").status_code == 400


def test_ask_before_any_upload_is_a_conflict(client):
    assert client.post("/ask", json={"question": "What is EGFR?"}).status_code == 409


def test_ask_returns_an_answer_with_citations(client):
    upload(client)
    response = client.post("/ask", json={"question": "which kinase inhibitors block EGFR signalling"})
    body = response.json()
    assert response.status_code == 200 and body["answered"] is True
    assert body["citations"] == [{"marker": "S1", "doc": "a.pdf", "page": 1}]


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "a valid question", "k": 99}).status_code == 422


def test_unreachable_language_model_is_a_503(make_service):
    def broken(messages):
        raise RuntimeError("Could not reach Ollama")

    service = make_service(llm=broken)
    client = TestClient(create_app(service_factory=lambda: service))
    upload(client)
    response = client.post("/ask", json={"question": "which kinase inhibitors block EGFR signalling"})
    assert response.status_code == 503 and "Ollama" in response.json()["detail"]


def test_delete_document(client):
    upload(client)
    assert client.delete("/documents/a.pdf").status_code == 204
    assert client.delete("/documents/a.pdf").status_code == 404
    assert client.get("/documents").json() == []


def test_history_lists_logged_questions(client):
    upload(client)
    client.post("/ask", json={"question": "which kinase inhibitors block EGFR signalling"})
    history = client.get("/history").json()
    assert history[0]["question"] == "which kinase inhibitors block EGFR signalling"
