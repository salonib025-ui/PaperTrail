"""Client tests against a tiny fake API server running on a local port (no FastAPI needed)."""

import json
import sys
import threading
from email import message_from_bytes
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from papertrail.client import ClientError, PaperTrailClient  # noqa: E402

RECEIVED = {}


class FakeApi(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, payload=None):
        body = b"" if payload is None else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "documents": 1})
        elif self.path == "/documents":
            self._send(200, [{"name": "a b.pdf", "chunks": 3, "last_page": 9}])
        elif self.path.startswith("/history"):
            RECEIVED["history_path"] = self.path
            self._send(200, [])
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self):
        body = self._body()
        if self.path == "/ask":
            payload = json.loads(body)
            RECEIVED["ask"] = payload
            if len(payload["question"]) < 3:
                self._send(422, {"detail": [{"loc": ["body", "question"], "msg": "String should have at least 3 characters"}]})
            elif payload["question"] == "nothing indexed":
                self._send(409, {"detail": "no documents are indexed yet; upload a PDF first"})
            else:
                self._send(200, {"answer": "ok", "answered": True})
        elif self.path == "/upload":
            message = message_from_bytes(
                b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body, policy=default
            )
            part = next(message.iter_parts())
            RECEIVED["upload"] = (part.get_filename(), part.get_payload(decode=True))
            self._send(201, {"document": part.get_filename()})
        else:
            self._send(404, {"detail": "not found"})

    def do_DELETE(self):
        RECEIVED["delete"] = self.path
        self._send(204)


@pytest.fixture
def client():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield PaperTrailClient(f"http://127.0.0.1:{server.server_address[1]}", timeout=5)
    server.shutdown()


def test_simple_reads(client):
    assert client.health()["status"] == "ok"
    assert client.documents()[0]["name"] == "a b.pdf"
    client.history(limit=7)
    assert RECEIVED["history_path"] == "/history?limit=7"


def test_ask_sends_json_and_returns_the_reply(client):
    assert client.ask("What is EGFR?", k=3)["answered"] is True
    assert RECEIVED["ask"] == {"question": "What is EGFR?", "k": 3}


def test_api_errors_become_readable_client_errors(client):
    with pytest.raises(ClientError) as conflict:
        client.ask("nothing indexed")
    assert conflict.value.status == 409 and "upload a PDF first" in str(conflict.value)
    with pytest.raises(ClientError) as invalid:
        client.ask("hi")
    assert invalid.value.status == 422 and "at least 3 characters" in str(invalid.value)


def test_upload_sends_the_file_as_multipart(client):
    content = b"%PDF-1.4 binary\x00\xff data"
    assert client.upload('My "paper".pdf', content)["document"] == "My _paper_.pdf"
    assert RECEIVED["upload"] == ("My _paper_.pdf", content)


def test_delete_encodes_the_file_name(client):
    client.delete("a b.pdf")
    assert RECEIVED["delete"] == "/documents/a%20b.pdf"


def test_unreachable_api_gives_a_helpful_message():
    with pytest.raises(ClientError) as error:
        PaperTrailClient("http://127.0.0.1:9", timeout=2).health()
    assert "uvicorn" in str(error.value) and error.value.status is None
