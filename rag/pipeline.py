"""Turns a question into a cited Indonesian answer.

Retrieval provides the passages, the model writes the answer, and this module is
the only place that decides whether that answer is allowed to reach the user.
Every citation is checked against the passages that were actually retrieved, so a
made-up page number is dropped instead of printed.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from rag.config import Settings
from rag.generator import REFUSAL_TEXT, GeminiClient, Generator, LLMUnavailable, TextModel
from rag.retriever import Retriever
from rag.schemas import RetrievedChunk

CITATION_DOC_PATTERN = re.compile(r"\b([A-Za-z]{2,5}_\d{4})\b")
CITATION_BRACKET_PATTERN = re.compile(r"\[[^\[\]]*\]")
EMPTY_BRACKET_PATTERN = re.compile(r"\[\s*\]")
NESTED_BRACKET_PATTERN = re.compile(r"\[\s*(\[[^\[\]]+\])\s*\]")
CITATION_MARKER_PATTERN = re.compile(r"\b(?:hlm|hal|halaman|pdf)\b", re.IGNORECASE)
UNCLOSED_CITATION_PATTERN = re.compile(
    r"\[[^\[\]]*(?:[A-Za-z]{2,5}_\d{4}|\b(?:hlm|hal|halaman|pdf)\b)[^\[\]]*(?=$|\[)",
    re.IGNORECASE,
)
PAGE_TOKEN_PATTERN = re.compile(r"(\d{1,4})\s*[-–]\s*(\d{1,4})|(\d{1,4})")
DOUBLED_SPACES = re.compile(r"[ \t]{2,}")
SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,;:])")
REFUSAL_PREFIX = "informasi itu tidak ada"
ANSWER_PREFIX = re.compile(r"^\s*(jawaban|answer)\s*:\s*", re.IGNORECASE)
MAX_PAGES_PER_CITATION = 20

# Why a question was refused. Every refusal names one of these, so an evaluation
# report can say whether retrieval, the model, or the daily cap ended the attempt.
REFUSAL_REASONS: tuple[str, ...] = (
    "empty_question",
    "no_passages",
    "below_relevance_floor",
    "model_refusal",
    "invalid_or_missing_citation",
    "daily_cap",
    "llm_error",
)

PROMPT_TEMPLATE = """KUTIPAN:
{context}

PERTANYAAN: {question}

JAWABAN:"""


def expand_context(
    results: list[RetrievedChunk], retriever: Retriever, budget: int
) -> list[RetrievedChunk]:
    """Add the other chunks of each selected page, keeping the top results first.

    A page can be represented by several chunks, and the answer may sit in a sibling
    that did not win the ranking. All original results are kept before any sibling is
    added, so the top-k selection is never displaced by expansion.
    """
    expanded: list[RetrievedChunk] = []
    seen: set[str] = set()
    for result in results:
        if len(expanded) >= budget:
            break
        if result.chunk.chunk_id not in seen:
            expanded.append(result)
            seen.add(result.chunk.chunk_id)

    for result in results:
        for chunk in retriever.page_chunks(result.chunk.doc_id, result.chunk.page):
            if len(expanded) >= budget:
                return expanded
            if chunk.chunk_id in seen:
                continue
            expanded.append(RetrievedChunk(chunk=chunk, score=result.score))
            seen.add(chunk.chunk_id)
    return expanded


def build_prompt(question: str, results: list[RetrievedChunk], max_context_chars: int) -> str:
    """Render retrieved passages into labelled context blocks."""
    blocks: list[str] = []
    used = 0
    for result in results:
        chunk = result.chunk
        block = f"[{chunk.doc_id}, hlm. {chunk.page}]\n{chunk.text.strip()}"
        if blocks and used + len(block) > max_context_chars:
            break
        blocks.append(block)
        used += len(block)
    return PROMPT_TEMPLATE.format(context="\n\n".join(blocks), question=question)


def normalize_answer(text: str) -> str:
    """Collapse whitespace and clean up the gaps left by removed citations."""
    text = " ".join(text.replace("\r", "\n").split())
    text = DOUBLED_SPACES.sub(" ", text)
    text = SPACE_BEFORE_PUNCTUATION.sub(r"\1", text)
    return ANSWER_PREFIX.sub("", text).strip()


def is_refusal(text: str) -> bool:
    normalized = " ".join(text.casefold().split())
    return (
        normalized.startswith(REFUSAL_PREFIX)
        or " ".join(REFUSAL_TEXT.casefold().split()) in normalized
    )


def _pages_in(spec: str) -> list[int]:
    """Page numbers in a citation segment, including inclusive ranges."""
    pages: list[int] = []
    for match in PAGE_TOKEN_PATTERN.finditer(spec):
        first, last, single = match.groups()
        if single is not None:
            candidates = [int(single)]
        else:
            start, end = int(first), int(last)
            if start > end or end - start > MAX_PAGES_PER_CITATION:
                candidates = [start, end]
            else:
                candidates = list(range(start, end + 1))
        for page in candidates:
            if page not in pages:
                pages.append(page)
    return pages


def validate_answer(
    raw: str, results: list[RetrievedChunk]
) -> tuple[str, list[RetrievedChunk], str | None]:
    """Strip citations the model invented, then report which passages it used.

    A bracket may hold several pages, several documents, or a page range. Every page
    is checked against the retrieved passages; invalid pages are dropped and a bracket
    left with no valid pages is removed, so a malformed citation is never printed
    unvalidated. The third value is the refusal reason, or None when the answer passed.
    """
    allowed: dict[tuple[str, int], RetrievedChunk] = {
        (result.chunk.doc_id.upper(), result.chunk.page): result for result in results
    }
    cited: list[RetrievedChunk] = []

    def replace(match: re.Match[str]) -> str:
        content = match.group(0)[1:-1]
        docs = list(CITATION_DOC_PATTERN.finditer(content))
        if not docs:
            return "" if CITATION_MARKER_PATTERN.search(content) else match.group(0)

        accepted: dict[str, list[int]] = {}
        for index, doc_match in enumerate(docs):
            doc = doc_match.group(1).upper()
            end = docs[index + 1].start() if index + 1 < len(docs) else len(content)
            for page in _pages_in(content[doc_match.end() : end]):
                result = allowed.get((doc, page))
                if result is None:
                    continue
                if result not in cited:
                    cited.append(result)
                pages = accepted.setdefault(doc, [])
                if page not in pages:
                    pages.append(page)

        if not accepted:
            return ""
        return (
            "["
            + "; ".join(
                f"{doc}, hlm. {', '.join(str(page) for page in pages)}"
                for doc, pages in accepted.items()
            )
            + "]"
        )

    text = raw
    for _ in range(10):
        updated = CITATION_BRACKET_PATTERN.sub(replace, text)
        updated = EMPTY_BRACKET_PATTERN.sub("", updated)
        updated = NESTED_BRACKET_PATTERN.sub(r"\1", updated)
        if updated == text:
            break
        text = updated
    while True:
        cleaned = UNCLOSED_CITATION_PATTERN.sub("", text)
        cleaned = EMPTY_BRACKET_PATTERN.sub("", cleaned)
        if cleaned == text:
            break
        text = cleaned

    text = normalize_answer(text)
    if is_refusal(text):
        return REFUSAL_TEXT, [], "model_refusal"
    if not cited:
        return REFUSAL_TEXT, [], "invalid_or_missing_citation"
    return text, cited, None


class Answerer:
    """Connects the retriever to the generator and enforces the grounding rules."""

    def __init__(self, retriever: Retriever, generator: Generator, settings: Settings) -> None:
        self.retriever = retriever
        self.generator = generator
        self.settings = settings

    def answer(self, question: str, banks: list[str] | None = None) -> dict:
        """Return {"answer", "sources", "refused"} and, on refusal, "reason".

        The reason names the rule that refused the question; the UI ignores it and
        the evaluation report records it.
        """
        question = question.strip()
        if not question:
            return refusal("empty_question")

        retrieved = self.retriever.search(question, banks)
        if not retrieved:
            return refusal("no_passages")
        results = [
            result for result in retrieved if result.score >= self.settings.min_relevance_score
        ]
        if not results:
            return refusal("below_relevance_floor")

        prompt = build_prompt(
            question,
            expand_context(results, self.retriever, self.settings.context_chunk_budget),
            self.settings.max_context_chars,
        )
        answer, cited, reason = validate_answer(self.generator.generate(prompt), results)
        if reason is not None:
            return refusal(reason)
        return {
            "answer": answer,
            "sources": [result.to_source() for result in cited],
            "refused": False,
        }


def refusal(reason: str) -> dict:
    """A refusal response, labelled with the rule that refused the question."""
    if reason not in REFUSAL_REASONS:
        raise ValueError(f"unknown refusal reason: {reason!r}")
    return {"answer": REFUSAL_TEXT, "sources": [], "refused": True, "reason": reason}


_ANSWERER: Answerer | None = None


def get_answerer(settings: Settings | None = None, index_dir: Path | None = None) -> Answerer:
    """Build the pipeline once per process; the UI caches this with st.cache_resource."""
    global _ANSWERER
    if _ANSWERER is None:
        settings = settings or Settings.from_env()
        if not settings.llm_configured:
            raise LLMUnavailable("LLM_MODEL and LLM_API_KEY must be set before answering")
        assert settings.llm_api_key is not None and settings.llm_model is not None
        retriever = Retriever.from_index(index_dir or settings.index_dir, settings)
        model: TextModel = GeminiClient(settings.llm_api_key, settings.llm_model, settings)
        _ANSWERER = Answerer(retriever, Generator(model, settings), settings)
    return _ANSWERER


def answer_question(question: str, banks: list[str] | None = None) -> dict:
    """Answer one question using the process-wide pipeline."""
    return get_answerer().answer(question, banks)


def main(argv: list[str] | None = None) -> int:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="Ask the annual report index a question.")
    parser.add_argument("question", help="question in Indonesian")
    parser.add_argument(
        "--banks", nargs="+", default=None, help="subset of BBCA BBRI BMRI BBNI BRIS"
    )
    parser.add_argument("--index-dir", type=Path, default=settings.index_dir)
    args = parser.parse_args(argv)

    try:
        result = get_answerer(settings, args.index_dir).answer(args.question, args.banks)
    except LLMUnavailable as exc:
        print(f"LLM unavailable: {exc}", file=sys.stderr)
        return 1

    print(result["answer"])
    if result["sources"]:
        print()
        for source in result["sources"]:
            print(f"- {source['doc']}, hlm. {source['page']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
