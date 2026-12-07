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
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Protocol, Sequence, Tuple

from papertrail.index import SearchHit

DEFAULT_LLM = "gemma3:1b"
OLLAMA_URL = "http://localhost:11434"
NOT_FOUND = "I could not find this in the indexed papers."
EMPTY_REPLY = "The model did not produce a usable answer."
UNSUPPORTED = "The answer contained figures that do not appear in the retrieved passages, so it was withheld."
UNIT_WORDS = frozenset(
    "% mg g kg ml l day days hour hours h week weeks month months year years nm um mm cm min minutes".split()
)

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

    def __init__(self, model: str = DEFAULT_LLM, host: str = OLLAMA_URL, timeout: float = 600):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def __call__(self, messages: List[Message]) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 300},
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
            reason = getattr(error, "reason", error)
            if isinstance(reason, TimeoutError):
                raise RuntimeError(
                    f"Ollama did not reply within {self.timeout:.0f}s (the model may be loading, or too slow for "
                    "this machine). Try a smaller model, e.g. --model gemma3:1b."
                ) from error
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
    answered: bool                 # False if the answer is "not found", unusable or withheld
    ungrounded: List[str] = field(default_factory=list)  # figures in the reply that no passage contains
    withheld: str = ""             # the reply that was withheld because of those figures
    miscited: List[str] = field(default_factory=list)  # figures that are in the passages but not in the passage cited next to them


class Searcher(Protocol):
    """Anything with a search(query, k) method: a PaperIndex or a HybridRetriever."""

    def search(self, query: str, k: int = 5) -> List[SearchHit]: ...


def build_messages(question: str, hits: Sequence[SearchHit]) -> List[Message]:
    passages = "\n\n".join(
        f"Passage S{number} ({hit.chunk.doc}, page {hit.chunk.page}):\n{hit.chunk.text}"
        for number, hit in enumerate(hits, start=1)
    )
    user = (
        f"{passages}\n\nQuestion: {question}\n\n"
        "Answer in 1 to 4 complete sentences using only the passages above, "
        f"and cite them like [S1]. The only valid citations are S1 to S{len(hits)}; "
        "never cite any other number. Do not repeat the passages."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _normalise_numbers(text: str) -> str:
    text = text.lower().replace("\u00b5", "u")
    return re.sub(r"(?<=\d),(?=\d)", "", text)  # 2,056 -> 2056


def ungrounded_figures(text: str, hits: Sequence[SearchHit], skip_labels: bool = False) -> List[str]:
    """
    Figures in the answer that none of the retrieved passages contains. A figure counts as unsupported if
    its number is absent from every passage, or if it carries a unit (mg, days, %) that never follows that
    number in the passages. Single digits without a unit are ignored (they are mostly list counts).
    With skip_labels, digits inside names (L792H, NCT02296125) and bare years (1900-2100) are ignored too;
    those are labels and references, not measured values.
    """
    answer = _normalise_numbers(re.sub(r"\[[S\d,\s]*\]", " ", text))
    evidence = _normalise_numbers(" ".join(hit.chunk.text for hit in hits))
    numbers_in_evidence = set(re.findall(r"\d+(?:\.\d+)?", evidence))

    flagged: List[str] = []
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*(%|[a-z]+)?", answer):
        number, unit = match.group(1), match.group(2) or ""
        has_unit = unit in UNIT_WORDS
        if skip_labels:
            before = answer[match.start(1) - 1] if match.start(1) > 0 else " "
            if before.isalpha():
                continue
            if len(number) == 4 and number.isdigit() and 1900 <= int(number) <= 2100 and not has_unit:
                continue
        if len(number) == 1 and not has_unit:
            continue
        supported = number in numbers_in_evidence
        if supported and has_unit:
            supported = re.search(rf"(?<![\d.]){re.escape(number)}\s*{re.escape(unit)}", evidence) is not None
        if not supported:
            label = f"{number} {unit}".strip() if has_unit else number
            if label not in flagged:
                flagged.append(label)
    return flagged


def miscited_figures(text: str, hits: Sequence[SearchHit]) -> List[str]:
    """
    Figures that appear in some retrieved passage but not in the passage(s) cited in the same sentence,
    e.g. "500 trees [S5]" when the 500 comes from S1. Run this after ungrounded_figures has passed,
    so every figure is known to exist somewhere. Sentences without a valid citation are skipped.
    """
    flagged: List[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        citations, _ = extract_citations(sentence, hits)
        if not citations:
            continue
        cited_hits = [hits[c.number - 1] for c in citations]
        for figure in ungrounded_figures(sentence, cited_hits, skip_labels=True):
            label = f"{figure} [{', '.join('S' + str(c.number) for c in citations)}]"
            if label not in flagged:
                flagged.append(label)
    return flagged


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
    list_of_s = r"S\d+(?:\s*(?:,|and|&)\s*S?\d+)*"
    # "[S1]", "[S1, S2]" and also the plain-words form "Passage S2" / "Passages S1 and S3"
    for group in re.findall(rf"\[({list_of_s})\]|\bPassages?\s+({list_of_s})", text):
        for part in group:
            numbers.update(int(n) for n in re.findall(r"\d+", part))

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
    index: Searcher,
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
    answered = not text.strip().startswith(NOT_FOUND)
    ungrounded = ungrounded_figures(text, hits) if answered else []
    if ungrounded:
        return Answer(question, UNSUPPORTED, hits, [], [], answered=False, ungrounded=ungrounded, withheld=text)

    citations, invalid = extract_citations(text, hits)
    return Answer(
        question=question,
        text=text,
        hits=hits,
        citations=citations,
        invalid_citations=invalid,
        answered=not text.strip().startswith(NOT_FOUND),
        miscited=miscited_figures(text, hits) if answered else [],
    )
