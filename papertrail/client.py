"""
A small client for the PaperTrail web API, used by the Streamlit interface (and handy in scripts).
Uses only the standard library, so it needs no extra package.
"""

import json
import re
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional

DEFAULT_URL = "http://127.0.0.1:8000"


class ClientError(Exception):
    """The API could not be reached, or it answered with an error. The message is meant for a person."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


def _detail(raw: bytes) -> str:
    """Pull a readable message out of an API error body (FastAPI sends {"detail": ...})."""
    try:
        detail = json.loads(raw.decode("utf-8")).get("detail")
    except Exception:
        return raw.decode("utf-8", errors="replace")[:300] or "unknown error"
    if isinstance(detail, list):  # validation errors: [{"loc": [...], "msg": "..."}]
        return "; ".join(str(item.get("msg", item)) for item in detail)
    return str(detail)


class PaperTrailClient:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 600):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: Optional[bytes] = None, content_type: Optional[str] = None) -> Any:
        headers = {"Content-Type": content_type} if content_type else {}
        request = urllib.request.Request(self.base_url + path, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:  # before URLError: it is a subclass
            raise ClientError(_detail(error.read()), status=error.code) from error
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
            raise ClientError(
                f"Could not reach the PaperTrail API at {self.base_url}. Start it with: "
                "python -m uvicorn papertrail.api:app --port 8000"
            ) from error
        return json.loads(raw.decode("utf-8")) if raw else None

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def documents(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/documents")

    def history(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._request("GET", f"/history?limit={int(limit)}")

    def ask(self, question: str, k: int = 5) -> Dict[str, Any]:
        body = json.dumps({"question": question, "k": k}).encode("utf-8")
        return self._request("POST", "/ask", body, "application/json")

    def delete(self, name: str) -> None:
        self._request("DELETE", "/documents/" + urllib.request.quote(name, safe=""))

    def upload(self, filename: str, data: bytes) -> Dict[str, Any]:
        boundary = "----papertrail" + uuid.uuid4().hex
        safe_name = re.sub(r'["\r\n]', "_", filename)
        head = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode("utf-8")
        tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
        return self._request("POST", "/upload", head + data + tail, f"multipart/form-data; boundary={boundary}")
