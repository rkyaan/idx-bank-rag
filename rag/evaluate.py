"""Measurement against a hand-checked gold question set.

Retrieval is scored two ways. The strict measure asks whether the specific page we
picked by hand shows up in the top k. The answerable measure is wider: any page that
actually contains the figure a correct answer must cite counts, because a bank states
the same number in its highlights, its management discussion, and its statements.
That second measure needs no model call, so it can run as often as we like. Answer
quality is scored separately, because refusals and citations spend free-tier quota.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rag.config import BANKS, PROJECT_ROOT, RETRIEVAL_METHODS, Settings
from rag.generator import LLMUnavailable
from rag.pipeline import Answerer, get_answerer
from rag.retriever import Retriever
from rag.schemas import RetrievedChunk

GOLD_PATH = PROJECT_ROOT / "eval" / "gold_questions.jsonl"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "eval" / "results" / "latest.json"
MAX_REPORTED_ANSWER_CHARS = 400

PageKey = tuple[str, int]


@dataclass(frozen=True, slots=True)
class GoldDoc:
    """One document a multi-bank question expects an answer from."""

    doc_id: str
    pages: tuple[int, ...] = ()
    must_contain: tuple[str, ...] = ()

    @property
    def page_keys(self) -> set[PageKey]:
        return {(self.doc_id, page) for page in self.pages}


@dataclass(frozen=True, slots=True)
class GoldQuestion:
    """One judged question, with the pages a correct answer must cite."""

    id: str
    question: str
    banks: list[str] | None = None
    doc_id: str | None = None
    pages: tuple[int, ...] = ()
    must_contain: tuple[str, ...] = ()
    absent_terms: tuple[str, ...] = ()
    topic: str | None = None
    out_of_scope: bool = False
    docs: tuple[GoldDoc, ...] = ()
    banks_expected: tuple[str, ...] = ()
    retrieval_only: bool = False

    @property
    def targets(self) -> tuple[GoldDoc, ...]:
        """The per-document pages this question expects, for single- or multi-bank rows."""
        if self.docs:
            return self.docs
        if self.doc_id is None:
            return ()
        return (GoldDoc(self.doc_id, self.pages, self.must_contain),)

    @property
    def page_keys(self) -> set[PageKey]:
        return set().union(*(target.page_keys for target in self.targets))

    @classmethod
    def from_dict(cls, row: dict) -> GoldQuestion:
        out_of_scope = bool(row.get("out_of_scope", False))
        docs = tuple(
            GoldDoc(
                doc_id=item["doc_id"],
                pages=tuple(int(page) for page in item.get("pages", [])),
                must_contain=tuple(item.get("must_contain", [])),
            )
            for item in row.get("docs", [])
        )
        aggregate_values = tuple(dict.fromkeys(value for doc in docs for value in doc.must_contain))
        aggregate_pages = tuple(dict.fromkeys(page for doc in docs for page in doc.pages))
        question = cls(
            id=row["id"],
            question=row["question"],
            banks=row.get("banks"),
            doc_id=row.get("doc_id"),
            pages=tuple(int(page) for page in row.get("pages", [])) or aggregate_pages,
            must_contain=tuple(row.get("must_contain", [])) or aggregate_values,
            absent_terms=tuple(row.get("absent_terms", [])),
            topic=row.get("topic"),
            out_of_scope=out_of_scope,
            docs=docs,
            banks_expected=tuple(row.get("banks_expected", [])),
            retrieval_only=bool(row.get("retrieval_only", False)),
        )
        if out_of_scope:
            return question
        if not question.targets or any(
            not target.doc_id or not target.pages or not target.must_contain
            for target in question.targets
        ):
            raise ValueError(f"gold question {question.id!r} needs doc_id, pages, and must_contain")
        unknown = [bank for bank in question.banks or [] if bank not in BANKS]
        if unknown:
            raise ValueError(f"gold question {question.id!r} names unknown bank(s) {unknown}")
        unknown_expected = [bank for bank in question.banks_expected if bank not in BANKS]
        if unknown_expected:
            raise ValueError(
                f"gold question {question.id!r} expects unknown bank(s) {unknown_expected}"
            )
        return question


def load_gold(path: Path = GOLD_PATH) -> list[GoldQuestion]:
    """Read the gold set, rejecting duplicate ids."""
    questions = [
        GoldQuestion.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen = set()
    for question in questions:
        if question.id in seen:
            raise ValueError(f"duplicate gold question id: {question.id}")
        seen.add(question.id)
    return questions


def ranked_pages(results: Sequence[RetrievedChunk]) -> list[PageKey]:
    """Distinct (document, page) pairs in rank order, so two chunks of one page count once."""
    ranked: list[PageKey] = []
    seen: set[PageKey] = set()
    for result in results:
        key = (result.chunk.doc_id, result.chunk.page)
        if key not in seen:
            seen.add(key)
            ranked.append(key)
    return ranked


def hit_at_k(ranked: Sequence[PageKey], gold: set[PageKey], k: int) -> bool:
    return any(key in gold for key in ranked[:k])


def recall_at_k(ranked: Sequence[PageKey], gold: set[PageKey], k: int) -> float:
    if not gold:
        return 0.0
    return len(gold.intersection(ranked[:k])) / len(gold)


def reciprocal_rank(ranked: Sequence[PageKey], gold: set[PageKey]) -> float:
    for rank, key in enumerate(ranked, start=1):
        if key in gold:
            return 1.0 / rank
    return 0.0


def index_page_text(index_dir: Path) -> dict[PageKey, str]:
    """Concatenate every chunk of a page, so a value can be found wherever it sits."""
    chunks_path = index_dir / "chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"No index found at {chunks_path}")

    page_text: dict[PageKey, str] = {}
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["doc_id"], int(row["page"]))
        page_text[key] = page_text.get(key, "") + " " + row["text"]
    return page_text


def contains_value(text: str, value: str) -> bool:
    """True when an expected value appears in text, not inside a longer number.

    A numeric match is rejected when a digit touches it on either side, or when a
    `,` or `.` before it continues a larger number (`1.054.836` does not hold
    `54.836`). A separator after the match is allowed, because a rounded figure is
    legitimately the start of its more precise form (`54.836.305` holds `54.836`).
    """
    if not value:
        return False
    numeric = value[0].isdigit() and all(ch.isdigit() or ch in ".," for ch in value)
    if not numeric:
        return value in text
    start = text.find(value)
    while start != -1:
        end = start + len(value)
        before = text[start - 1] if start >= 1 else ""
        earlier = text[start - 2] if start >= 2 else ""
        after = text[end] if end < len(text) else ""
        blocked_before = before.isdigit() or (before in ",." and earlier.isdigit())
        if not blocked_before and not after.isdigit():
            return True
        start = text.find(value, start + 1)
    return False


def answerable_pages(
    questions: Sequence[GoldQuestion], page_text: dict[PageKey, str]
) -> dict[str, set[PageKey]]:
    """Every page that really holds an expected value, not just the one we picked by hand."""
    answerable: dict[str, set[PageKey]] = {}
    for question in questions:
        if question.out_of_scope:
            continue
        answerable[question.id] = {
            key
            for target in question.targets
            for key, text in page_text.items()
            if key[0] == target.doc_id
            and any(contains_value(text, value) for value in target.must_contain)
        }
    return answerable


def evidence_rank(results: Sequence[RetrievedChunk], must_contain: Sequence[str]) -> int | None:
    """Rank of the first retrieved chunk whose own text holds an expected value."""
    for rank, result in enumerate(results, start=1):
        text = result.chunk.text
        if any(contains_value(text, value) for value in must_contain):
            return rank
    return None


def evaluate_retrieval(
    retriever: Retriever,
    questions: Sequence[GoldQuestion],
    methods: Sequence[str] = RETRIEVAL_METHODS,
    top_k: int | None = None,
    answerable: dict[str, set[PageKey]] | None = None,
) -> dict:
    """Score each method on the gold page, every answerable page, and chunk evidence."""
    in_scope = [question for question in questions if not question.out_of_scope]
    k = top_k or retriever.settings.top_k
    report: dict = {"top_k": k, "questions": len(in_scope), "methods": {}}

    for method in methods:
        hits = 0
        recalls = 0.0
        rr_total = 0.0
        wide_hits = 0
        wide_rr = 0.0
        evidence_hits = 0
        evidence_rr = 0.0
        top1_hits = 0
        coverage_questions = 0
        coverage_hits = 0
        misses: list[str] = []
        evidence_misses: list[str] = []
        bank_misses: list[str] = []
        for question in in_scope:
            gold = question.page_keys
            retrieved = retriever.search(question.question, question.banks, k, method)
            ranked = ranked_pages(retrieved)
            if hit_at_k(ranked, gold, k):
                hits += 1
            else:
                misses.append(question.id)
            recalls += recall_at_k(ranked, gold, k)
            rr_total += reciprocal_rank(ranked, gold)

            wide = (answerable or {}).get(question.id) or gold
            if hit_at_k(ranked, wide, k):
                wide_hits += 1
            wide_rr += reciprocal_rank(ranked, wide)

            rank = evidence_rank(retrieved, question.must_contain)
            if rank is None:
                evidence_misses.append(question.id)
            else:
                evidence_hits += 1
                evidence_rr += 1.0 / rank
                if rank == 1:
                    top1_hits += 1

            expected = set(question.banks_expected)
            if expected:
                coverage_questions += 1
                if expected <= {result.chunk.bank for result in retrieved}:
                    coverage_hits += 1
                else:
                    bank_misses.append(question.id)

        total = len(in_scope)
        report["methods"][method] = {
            "hit_rate": round(hits / total, 4) if total else 0.0,
            "recall": round(recalls / total, 4) if total else 0.0,
            "mrr": round(rr_total / total, 4) if total else 0.0,
            "answerable_hit_rate": round(wide_hits / total, 4) if total else 0.0,
            "answerable_mrr": round(wide_rr / total, 4) if total else 0.0,
            "evidence_hit_rate": round(evidence_hits / total, 4) if total else 0.0,
            "evidence_mrr": round(evidence_rr / total, 4) if total else 0.0,
            "top1_evidence_rate": round(top1_hits / total, 4) if total else 0.0,
            "bank_coverage_rate": round(coverage_hits / coverage_questions, 4)
            if coverage_questions
            else 0.0,
            "bank_coverage_questions": coverage_questions,
            "missed": misses,
            "evidence_misses": evidence_misses,
            "bank_misses": bank_misses,
        }
    return report


def evaluate_answers(
    answerer: Answerer,
    questions: Sequence[GoldQuestion],
    pace_seconds: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    retry_wait_seconds: float = 20.0,
    answerable: dict[str, set[PageKey]] | None = None,
) -> dict:
    """Score refusal behaviour and citation accuracy; this spends model quota.

    The free tier allows only a handful of requests per minute, so a bulk run paces
    itself and gives a rate-limited question one more chance after a pause. Each
    in-scope entry keeps the answer text and, when refused, the rule that refused it.
    """
    in_scope = [
        question
        for question in questions
        if not question.out_of_scope and not question.retrieval_only
    ]
    out_of_scope = [question for question in questions if question.out_of_scope]

    asked = 0
    cap_reached = False

    def ask(question: GoldQuestion) -> tuple[dict | None, str]:
        """Answer one question, or return the reason it could not be answered."""
        nonlocal asked, cap_reached
        if cap_reached:
            return None, "daily_cap"
        if asked and pace_seconds:
            sleep(pace_seconds)
        asked += 1
        try:
            return answerer.answer(question.question, question.banks), ""
        except LLMUnavailable as exc:
            reason = getattr(exc, "reason", "") or "llm_error"
            if reason == "daily_cap":
                cap_reached = True
                return None, reason
            sleep(max(pace_seconds, retry_wait_seconds))
            asked += 1
            try:
                return answerer.answer(question.question, question.banks), ""
            except LLMUnavailable as retry_exc:
                retry_reason = getattr(retry_exc, "reason", "") or "llm_error"
                if retry_reason == "daily_cap":
                    cap_reached = True
                return None, retry_reason

    answered = 0
    cited_gold = 0
    cited_any = 0
    answer_failures: list[str] = []
    refused_ids: list[str] = []
    in_scope_errors = 0
    details: list[dict] = []
    for question in in_scope:
        result, error = ask(question)
        if result is None:
            in_scope_errors += 1
            details.append(error_record(question.id, error))
            continue
        record = {
            "id": question.id,
            "refused": bool(result["refused"]),
            "cited": [],
            "answer": truncate_answer(result.get("answer")),
        }
        if result["refused"]:
            record["reason"] = result.get("reason") or "unknown"
            refused_ids.append(question.id)
            answer_failures.append(question.id)
            details.append(record)
            continue
        answered += 1
        cited = {(source["doc"], source["page"]) for source in result["sources"]}
        record["cited"] = sorted(cited)
        details.append(record)
        wide = (answerable or {}).get(question.id) or question.page_keys
        if cited.intersection(question.page_keys):
            cited_gold += 1
        if cited.intersection(wide):
            cited_any += 1
        if not cited.intersection(wide):
            answer_failures.append(question.id)

    wrongly_answered: list[str] = []
    out_of_scope_errors = 0
    for question in out_of_scope:
        result, error = ask(question)
        if result is None:
            out_of_scope_errors += 1
            details.append(error_record(question.id, error))
            continue
        record = {
            "id": question.id,
            "refused": bool(result["refused"]),
            "cited": sorted((source["doc"], source["page"]) for source in result["sources"]),
        }
        if result["refused"]:
            record["reason"] = result.get("reason") or "unknown"
        details.append(record)
        if not result["refused"]:
            wrongly_answered.append(question.id)

    scored_in_scope = answered + len(refused_ids)
    scored_out_of_scope = len(out_of_scope) - out_of_scope_errors
    refused_out_of_scope = scored_out_of_scope - len(wrongly_answered)
    return {
        "in_scope": {
            "questions": len(in_scope),
            "scored": scored_in_scope,
            "answered": answered,
            "refused": len(refused_ids),
            "errors": in_scope_errors,
            "answer_rate": round(answered / scored_in_scope, 4) if scored_in_scope else 0.0,
            "citation_hit_rate": round(cited_gold / answered, 4) if answered else 0.0,
            "citation_answerable_rate": round(cited_any / answered, 4) if answered else 0.0,
            "failures": answer_failures,
            "refused_ids": refused_ids,
        },
        "out_of_scope": {
            "questions": len(out_of_scope),
            "scored": scored_out_of_scope,
            "refused": refused_out_of_scope,
            "errors": out_of_scope_errors,
            "refusal_rate": round(refused_out_of_scope / scored_out_of_scope, 4)
            if scored_out_of_scope
            else 0.0,
            "wrongly_answered": wrongly_answered,
        },
        "details": details,
    }


def error_record(question_id: str, reason: str) -> dict:
    """A question that never produced an answer, kept in the report with its reason."""
    return {
        "id": question_id,
        "refused": False,
        "cited": [],
        "error": True,
        "reason": reason or "llm_error",
    }


def _clean_cut(candidate: str) -> tuple[str, bool]:
    """Drop an unfinished bracketed citation; say whether anything was removed."""
    open_index = candidate.rfind("[")
    close_index = candidate.rfind("]")
    if open_index > close_index:
        return candidate[:open_index].rstrip(), True
    return candidate.rstrip(), False


def truncate_answer(text: object) -> str:
    """Keep a reported answer short, cutting at a word and citation boundary."""
    value = str(text or "")
    limit = MAX_REPORTED_ANSWER_CHARS
    if len(value) < limit:
        cut, trimmed = _clean_cut(value)
        return cut + "…" if trimmed else cut
    if len(value) == limit:
        cut, trimmed = _clean_cut(value)
        if trimmed:
            return cut + "…"
        if cut.endswith((".", "!", "?", "…")):
            return cut
        candidate = cut[: limit - 1]
    else:
        candidate, _ = _clean_cut(value[: limit - 1])

    if " " in candidate:
        candidate = candidate[: candidate.rfind(" ")].rstrip()
    return candidate + "…"


def verify_gold(gold: list[GoldQuestion], index_dir: Path) -> list[str]:
    """Check the gold set against the real index: values present, out-of-scope terms absent."""
    page_text = index_page_text(index_dir)
    everything = " ".join(page_text.values()).casefold()

    problems: list[str] = []
    for question in gold:
        if question.out_of_scope:
            for term in question.absent_terms:
                if term.casefold() in everything:
                    problems.append(
                        f"{question.id}: marked out of scope but the documents mention {term!r}"
                    )
            continue
        for target in question.targets:
            for page in sorted(target.pages):
                key = (target.doc_id, page)
                if key not in page_text:
                    problems.append(
                        f"{question.id}: page {page} of {target.doc_id} is not in the index"
                    )
                    continue
                if not any(contains_value(page_text[key], value) for value in target.must_contain):
                    values = list(target.must_contain)
                    problems.append(
                        f"{question.id}: none of {values} found on {page} of {target.doc_id}"
                    )
    return problems


def rescore_answers(
    report: dict, gold: Sequence[GoldQuestion], answerable: dict[str, set[PageKey]] | None = None
) -> dict:
    """Recompute the answer metrics from a stored report, so scoring costs no quota."""
    in_scope_questions = [
        question for question in gold if not question.out_of_scope and not question.retrieval_only
    ]
    out_of_scope_questions = [question for question in gold if question.out_of_scope]
    entries = {entry["id"]: entry for entry in report.get("details", [])}

    answered = cited_gold = cited_any = 0
    failures: list[str] = []
    refused_ids: list[str] = []
    in_scope_errors = 0
    for question in in_scope_questions:
        entry = entries.get(question.id)
        if entry is None or entry.get("error"):
            in_scope_errors += 1
            continue
        if entry["refused"]:
            refused_ids.append(question.id)
            failures.append(question.id)
            continue
        answered += 1
        cited = {tuple(pair) for pair in entry["cited"]}
        wide = (answerable or {}).get(question.id) or question.page_keys
        if cited.intersection(question.page_keys):
            cited_gold += 1
        if cited.intersection(wide):
            cited_any += 1
        else:
            failures.append(question.id)

    wrongly_answered: list[str] = []
    out_of_scope_errors = 0
    for question in out_of_scope_questions:
        entry = entries.get(question.id)
        if entry is None or entry.get("error"):
            out_of_scope_errors += 1
            continue
        if not entry["refused"]:
            wrongly_answered.append(question.id)

    scored_in_scope = answered + len(refused_ids)
    scored_out_of_scope = len(out_of_scope_questions) - out_of_scope_errors
    refused_out_of_scope = scored_out_of_scope - len(wrongly_answered)
    return {
        "in_scope": {
            "questions": len(in_scope_questions),
            "scored": scored_in_scope,
            "answered": answered,
            "refused": len(refused_ids),
            "errors": in_scope_errors,
            "answer_rate": round(answered / scored_in_scope, 4) if scored_in_scope else 0.0,
            "citation_hit_rate": round(cited_gold / answered, 4) if answered else 0.0,
            "citation_answerable_rate": round(cited_any / answered, 4) if answered else 0.0,
            "failures": failures,
            "refused_ids": refused_ids,
        },
        "out_of_scope": {
            "questions": len(out_of_scope_questions),
            "scored": scored_out_of_scope,
            "refused": refused_out_of_scope,
            "errors": out_of_scope_errors,
            "refusal_rate": round(refused_out_of_scope / scored_out_of_scope, 4)
            if scored_out_of_scope
            else 0.0,
            "wrongly_answered": wrongly_answered,
        },
        "details": report.get("details", []),
    }


def print_retrieval(report: dict) -> None:
    print(f"retrieval over {report['questions']} questions, top-{report['top_k']}")
    print(
        f"{'method':<8} {'strict hit':>10} {'strict mrr':>10} {'any page':>9} {'any mrr':>8} "
        f"{'chunk hit':>9} {'chunk mrr':>9} {'top-1 ev':>9} {'bank cov':>9}"
    )
    for method, stats in report["methods"].items():
        print(
            f"{method:<8} {stats['hit_rate']:>10.3f} {stats['mrr']:>10.3f} "
            f"{stats['answerable_hit_rate']:>9.3f} {stats['answerable_mrr']:>8.3f} "
            f"{stats['evidence_hit_rate']:>9.3f} {stats['evidence_mrr']:>9.3f} "
            f"{stats['top1_evidence_rate']:>9.3f} {stats['bank_coverage_rate']:>9.3f}"
        )
    for method, stats in report["methods"].items():
        if stats["missed"]:
            print(f"  {method} missed: {', '.join(stats['missed'])}")
    for method, stats in report["methods"].items():
        if stats.get("evidence_misses"):
            print(f"  {method} chunk evidence missed: {', '.join(stats['evidence_misses'])}")
    for method, stats in report["methods"].items():
        if stats.get("bank_misses"):
            print(f"  {method} bank coverage missed: {', '.join(stats['bank_misses'])}")


def print_answers(report: dict) -> None:
    inside = report["in_scope"]
    outside = report["out_of_scope"]
    print(f"in-scope questions           : {inside['questions']}")
    print(f"  answered                   : {inside['answered']} ({inside['answer_rate']:.3f})")
    print(f"  refused                    : {inside['refused']}")
    print(f"  ran out of quota           : {inside['errors']}")
    print(f"  cited our hand-picked page : {inside['citation_hit_rate']:.3f} of answers")
    print(f"  cited a page holding it    : {inside['citation_answerable_rate']:.3f} of answers")
    if inside["refused_ids"]:
        reasons = {
            entry["id"]: entry.get("reason", "unknown")
            for entry in report.get("details", [])
            if entry.get("reason")
        }
        labelled = [f"{qid} ({reasons.get(qid, 'unknown')})" for qid in inside["refused_ids"]]
        print(f"  refused anyway             : {', '.join(labelled)}")
    unusable = [item for item in inside["failures"] if item not in inside["refused_ids"]]
    if unusable:
        print(f"  cited nothing usable       : {', '.join(unusable)}")
    print(f"out-of-scope questions       : {outside['questions']}")
    print(f"  correctly refused          : {outside['refusal_rate']:.3f}")
    if outside["wrongly_answered"]:
        print(f"  wrongly answered           : {', '.join(outside['wrongly_answered'])}")


def write_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {path}")


def display_path(path: Path) -> str:
    """A path relative to the project root, so reports never embed a local home directory."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def run_metadata(settings: Settings, index_dir: Path, top_k: int) -> dict:
    """Describe the model, settings, and index the run was measured with."""
    metadata: dict = {
        "llm_model": settings.llm_model,
        "llm_temperature": settings.llm_temperature,
        "llm_max_output_tokens": settings.llm_max_output_tokens,
        "embed_model": settings.embed_model,
        "top_k": top_k,
        "retrieval_method": settings.retrieval_method,
        "rrf_k": settings.rrf_k,
        "min_relevance_score": settings.min_relevance_score,
        "chunk_min_tokens": settings.chunk_min_tokens,
        "chunk_max_tokens": settings.chunk_max_tokens,
        "chunk_overlap_ratio": settings.chunk_overlap_ratio,
        "max_context_chars": settings.max_context_chars,
        "context_chunk_budget": settings.context_chunk_budget,
        "index_version": settings.index_version,
        "index_bundle_sha256": settings.index_bundle_sha256 or None,
    }
    manifest_path = index_dir / "manifest.json"
    if manifest_path.is_file():
        metadata["index_manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        metadata["index_built_at"] = manifest.get("built_at")
    return metadata


def main(argv: list[str] | None = None) -> int:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Score retrieval and answers against the gold set."
    )
    parser.add_argument("--gold", type=Path, default=GOLD_PATH)
    parser.add_argument("--index-dir", type=Path, default=settings.index_dir)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--methods", nargs="+", choices=RETRIEVAL_METHODS, default=list(RETRIEVAL_METHODS)
    )
    parser.add_argument("--retrieval-only", action="store_true", help="skip every model call")
    parser.add_argument(
        "--verify-gold", action="store_true", help="check the gold set against the index"
    )
    parser.add_argument(
        "--pace-seconds",
        type=float,
        default=4.5,
        help="pause between questions, because the free tier allows about 15 per minute",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="recompute the answer metrics of an earlier report without calling the model",
    )
    args = parser.parse_args(argv)

    gold = load_gold(args.gold)

    if args.rescore:
        stored = json.loads(args.rescore.read_text(encoding="utf-8"))
        answerable = answerable_pages(gold, index_page_text(args.index_dir))
        stored["answers"] = rescore_answers(stored["answers"], gold, answerable)
        print_answers(stored["answers"])
        write_report(args.rescore, stored)
        return 0

    if args.verify_gold:
        problems = verify_gold(gold, args.index_dir)
        if problems:
            for problem in problems:
                print(problem, file=sys.stderr)
            return 1
        checked = sum(
            len(target.pages)
            for question in gold
            if not question.out_of_scope
            for target in question.targets
        )
        print(f"gold set is consistent: {len(gold)} questions, {checked} pages checked")
        return 0

    retriever = Retriever.from_index(args.index_dir, settings)
    answerable = None
    try:
        answerable = answerable_pages(gold, index_page_text(args.index_dir))
    except FileNotFoundError as exc:
        print(f"{exc} (strict scores only)", file=sys.stderr)

    payload: dict = {
        "gold": display_path(args.gold),
        "questions": len(gold),
        "run": run_metadata(settings, args.index_dir, args.top_k or settings.top_k),
        "retrieval": evaluate_retrieval(retriever, gold, args.methods, args.top_k, answerable),
    }
    print_retrieval(payload["retrieval"])

    if not args.retrieval_only:
        answerer: Answerer = get_answerer(settings, args.index_dir)
        payload["answers"] = evaluate_answers(
            answerer, gold, args.pace_seconds, answerable=answerable
        )
        print()
        print_answers(payload["answers"])

    if args.output:
        write_report(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
