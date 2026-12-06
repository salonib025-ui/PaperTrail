"""
Day 3: answer questions from the retrieved passages with a local LLM (Ollama), with citations.

Flow:
  question -> search the index
           -> if even the best match is weak, say "not found" (the LLM is never called)
           -> otherwise number the passages [S1]..[Sk] and ask the LLM to answer only from them,
              citing the numbers
           -> map each cited number back to (document, page)
"""

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from papertrail.index import PaperIndex, SearchHit

DEFAULT_LLM = "phi4-mini"
OLLAMA_URL = "http://localhost:11434"
NOT_FOUND = "I could not find this in the indexed papers."
EMPTY_REPLY = "The model did not produce a usable answer."

Message = Dict[str, str]
LLM = Callable[[List[Message]], str]  # takes chat messages, returns the reply text

SYSTEM_PROMPT = (
    "You answer questions about research papers using ONLY the numbered passages provided. "
    "Cite the passages you use with their numbers in square brackets, like [S1] or [S2][S3]. Never write other bracketed numbers. "
    f"If the passages do not contain the answer, reply exactly: {NOT_FOUND} "
    "Do not use outside knowledge. Keep the answer short and factual."
)


class OllamaClient:
    """Talks to a local Ollama server (https://ollama.com). No extra Python package needed."""

    def __init__(self, model: str = DEFAULT_LLM, host: str = OLLAMA_URL, timeout: float = 300):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def __call__(self, messages: List[Message]) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.1},
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.host}/api/chat", data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:  # must come before URLError (it is a subclass)
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama returned an error ({error.code}): {detail}. "
                f"If the model is missing, run: ollama pull {self.model}"
            ) from error
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
            raise RuntimeError(
                f"Could not reach Ollama at {self.host}. Start the Ollama app (or run `ollama serve`) and try again."
            ) from error
        return body["message"]["content"].strip()


@dataclass(frozen=True)
class Citation:
    number: int  # the [n] the model wrote
    doc: str
    page: int


@dataclass
class Answer:
    question: str
    text: str
    hits: List[SearchHit]
    citations: List[Citation]      # valid [n] markers, mapped to document and page
    invalid_citations: List[int]   # [n] markers that point to no retrieved passage
    answered: bool                 # False if the answer is "not found"


def build_messages(question: str, hits: Sequence[SearchHit]) -> List[Message]:
    passages = "\n\n".join(
        f"Passage S{number} ({hit.chunk.doc}, page {hit.chunk.page}):\n{hit.chunk.text}"
        for number, hit in enumerate(hits, start=1)
    )
    user = (
        f"{passages}\n\nQuestion: {question}\n\n"
        "Answer in 1 to 4 complete sentences using only the passages above, "
        "and cite them like [S1]. Do not repeat the passages."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def has_content(text: str) -> bool:
    """False for replies that are only citation markers or a few stray words."""
    stripped = re.sub(r"\[[S\d,\s]*\]", " ", text)
    stripped = re.sub(r"\([^)]*page\s*\d+[^)]*\)", " ", stripped)  # echoed "(file.pdf, page 7)" headers
    return len(re.findall(r"[A-Za-z]{2,}", stripped)) >= 3


def extract_citations(text: str, hits: Sequence[SearchHit]) -> Tuple[List[Citation], List[int]]:
    """
    Finds [S1], [S2][S3] and [S1, S2] markers and maps them to the passages that were provided.
    The S prefix keeps our markers apart from reference numbers like [7] that appear inside the papers' own text.
    """
    numbers = set()
    for group in re.findall(r"\[(S\d+(?:\s*,\s*S?\d+)*)\]", text):
        numbers.update(int(n) for n in re.findall(r"\d+", group))

    citations: List[Citation] = []
    invalid: List[int] = []
    for number in sorted(numbers):
        if 1 <= number <= len(hits):
            chunk = hits[number - 1].chunk
            citations.append(Citation(number=number, doc=chunk.doc, page=chunk.page))
        else:
            invalid.append(number)
    return citations, invalid


def ask(
    question: str,
    index: PaperIndex,
    llm: LLM,
    k: int = 5,
    min_score: float = 0.25,
) -> Answer:
    """
    min_score is the weakest best-match we still trust enough to ask the LLM. The right value depends
    on the embedding model and the papers; day 6's evaluation (with unanswerable questions) tunes it.
    """
    hits = index.search(question, k=k)
    if not hits or hits[0].score < min_score:
        return Answer(question, NOT_FOUND, hits, [], [], answered=False)

    messages = build_messages(question, hits)
    text = llm(messages)
    if not has_content(text) and not text.strip().startswith(NOT_FOUND):
        # small models sometimes reply with only the passage labels; ask once more, explicitly
        retry = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": "That reply contained no answer. Write 1 to 4 complete sentences "
                                        "answering the question, citing passages like [S1]."},
        ]
        text = llm(retry)
        if not has_content(text) and not text.strip().startswith(NOT_FOUND):
            return Answer(question, EMPTY_REPLY, hits, [], [], answered=False)
    citations, invalid = extract_citations(text, hits)
    return Answer(
        question=question,
        text=text,
        hits=hits,
        citations=citations,
        invalid_citations=invalid,
        answered=not text.strip().startswith(NOT_FOUND),
    )
