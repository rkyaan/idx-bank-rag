"""Tests for the gold set, the retrieval metrics, and the answer scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag.config import PROJECT_ROOT, Settings
from rag.evaluate import (
    GoldDoc,
    GoldQuestion,
    answerable_pages,
    contains_value,
    display_path,
    evaluate_answers,
    evaluate_retrieval,
    evidence_rank,
    hit_at_k,
    index_page_text,
    load_gold,
    ranked_pages,
    reciprocal_rank,
    rescore_answers,
    run_metadata,
    truncate_answer,
    verify_gold,
    write_report,
)
from rag.generator import DailyCapReached, LLMUnavailable
from rag.retriever import Retriever
from rag.schemas import Chunk, RetrievedChunk

GOLD_PATH = PROJECT_ROOT / "eval" / "gold_questions.jsonl"
INDEX_CHUNKS = PROJECT_ROOT / "index" / "chunks.jsonl"

needs_index = pytest.mark.skipif(
    not INDEX_CHUNKS.exists(), reason="the derived index is not present"
)


class StubRetriever:
    """Returns a fixed ranking per query, so metrics are checked without an index."""

    def __init__(self, ranking: list[RetrievedChunk], settings: Settings | None = None) -> None:
        self.ranking = ranking
        self.settings = settings or Settings()

    def search(self, query: str, banks=None, top_k=None, method=None):
        return list(self.ranking)


class ScriptedAnswerer:
    """Replays prepared answers, in order, without touching the network."""

    def __init__(self, answers: list[dict]) -> None:
        self.answers = list(answers)

    def answer(self, question: str, banks=None) -> dict:
        return self.answers.pop(0)


def result(doc_id: str, page: int, text: str = "teks") -> RetrievedChunk:
    bank, year = doc_id.split("_")
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=f"{doc_id}-p{page:04d}-c1",
            doc_id=doc_id,
            bank=bank,
            year=int(year),
            page=page,
            text=text,
            n_tokens=1,
        ),
        score=0.02,
    )


def answered(doc: str, page: int, refused: bool = False, **extra) -> dict:
    if refused:
        return {"answer": "tidak ada", "sources": [], "refused": True, **extra}
    return {
        "answer": extra.pop("text", "jawaban"),
        "sources": [{"doc": doc, "page": page, "snippet": "s"}],
        "refused": False,
        **extra,
    }


def test_gold_file_loads_with_unique_ids() -> None:
    questions = load_gold(GOLD_PATH)

    assert len(questions) >= 30
    assert len({question.id for question in questions}) == len(questions)


def test_gold_file_covers_every_document_and_both_kinds_of_question() -> None:
    questions = load_gold(GOLD_PATH)
    documents = {
        target.doc_id
        for question in questions
        if not question.out_of_scope
        for target in question.targets
    }

    assert documents == {
        f"{bank}_{year}"
        for bank in ("BBCA", "BBRI", "BMRI", "BBNI", "BRIS")
        for year in (2023, 2024)
    }
    assert any(question.out_of_scope for question in questions)


def test_a_multi_bank_row_carries_one_target_per_document() -> None:
    question = GoldQuestion.from_dict(
        {
            "id": "mb",
            "question": "Bandingkan laba BBCA dan BBRI 2024",
            "banks": ["BBCA", "BBRI"],
            "docs": [
                {"doc_id": "BBCA_2024", "pages": [10], "must_contain": ["54,8"]},
                {"doc_id": "BBRI_2024", "pages": [20], "must_contain": ["60,64"]},
            ],
            "banks_expected": ["BBCA", "BBRI"],
            "retrieval_only": True,
        }
    )

    assert [target.doc_id for target in question.targets] == ["BBCA_2024", "BBRI_2024"]
    assert question.page_keys == {("BBCA_2024", 10), ("BBRI_2024", 20)}
    assert question.must_contain == ("54,8", "60,64")
    assert question.banks_expected == ("BBCA", "BBRI")
    assert question.retrieval_only is True


def test_a_multi_bank_row_needs_a_page_and_value_for_every_document() -> None:
    with pytest.raises(ValueError, match="needs doc_id, pages, and must_contain"):
        GoldQuestion.from_dict(
            {
                "id": "mb",
                "question": "Bandingkan laba BBCA dan BBRI 2024",
                "banks": ["BBCA", "BBRI"],
                "docs": [
                    {"doc_id": "BBCA_2024", "pages": [10], "must_contain": ["54,8"]},
                    {"doc_id": "BBRI_2024", "pages": [20]},
                ],
            }
        )


def test_answerable_pages_covers_every_document_of_a_multi_bank_row() -> None:
    question = GoldQuestion.from_dict(
        {
            "id": "mb",
            "question": "Bandingkan laba BBCA dan BBRI 2024",
            "banks": ["BBCA", "BBRI"],
            "docs": [
                {"doc_id": "BBCA_2024", "pages": [10], "must_contain": ["54,8"]},
                {"doc_id": "BBRI_2024", "pages": [20], "must_contain": ["60,64"]},
            ],
            "banks_expected": ["BBCA", "BBRI"],
        }
    )
    page_text = {
        ("BBCA_2024", 10): "laba 54,8 triliun",
        ("BBCA_2024", 11): "laba 54,8 juga",
        ("BBRI_2024", 20): "laba 60,64 triliun",
        ("BMRI_2024", 30): "laba 55,78 triliun",
    }

    assert answerable_pages([question], page_text) == {
        "mb": {("BBCA_2024", 10), ("BBCA_2024", 11), ("BBRI_2024", 20)}
    }


def test_in_scope_questions_must_declare_a_page_and_an_expected_value() -> None:
    with pytest.raises(ValueError, match="needs doc_id, pages, and must_contain"):
        GoldQuestion.from_dict({"id": "x", "question": "Berapa laba?", "doc_id": "BBCA_2024"})


def test_gold_question_rejects_an_unknown_bank() -> None:
    with pytest.raises(ValueError, match="unknown bank"):
        GoldQuestion.from_dict(
            {
                "id": "x",
                "question": "Berapa laba?",
                "banks": ["XXXX"],
                "doc_id": "BBCA_2024",
                "pages": [1],
                "must_contain": ["1"],
            }
        )


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    row = {
        "id": "dupe",
        "question": "Berapa laba?",
        "doc_id": "BBCA_2024",
        "pages": [1],
        "must_contain": ["1"],
    }
    path = tmp_path / "gold.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        load_gold(path)


@needs_index
def test_every_expected_value_really_appears_on_its_page() -> None:
    assert verify_gold(load_gold(GOLD_PATH), PROJECT_ROOT / "index") == []


@needs_index
def test_shipped_index_meets_the_retrieval_baseline() -> None:
    retriever = Retriever.from_index(PROJECT_ROOT / "index", Settings())
    gold = load_gold(GOLD_PATH)
    answerable = answerable_pages(gold, index_page_text(PROJECT_ROOT / "index"))

    report = evaluate_retrieval(retriever, gold, ["hybrid"], 6, answerable)["methods"]["hybrid"]

    assert report["evidence_hit_rate"] >= 0.90
    assert report["answerable_hit_rate"] >= 0.933
    assert report["answerable_mrr"] >= 0.71


@needs_index
def test_gold_value_matching_ignores_substrings_inside_real_pages() -> None:
    gold = {question.id: question for question in load_gold(GOLD_PATH)}
    page_text = index_page_text(PROJECT_ROOT / "index")

    pages = answerable_pages([gold["bris-2024-profit"]], page_text)["bris-2024-profit"]

    assert ("BRIS_2024", 189) in pages
    for page in (541, 588, 616, 618, 635, 655):
        assert ("BRIS_2024", page) not in pages


def test_ranked_pages_collapses_repeated_pages_and_keeps_order() -> None:
    ranked = ranked_pages([result("BBCA_2024", 5), result("BBCA_2024", 5), result("BBCA_2023", 9)])

    assert ranked == [("BBCA_2024", 5), ("BBCA_2023", 9)]


def test_hit_at_k_respects_the_cutoff() -> None:
    ranked = [("BBCA_2024", 1), ("BBCA_2024", 2), ("BBCA_2024", 3)]
    gold = {("BBCA_2024", 3)}

    assert hit_at_k(ranked, gold, 3) is True
    assert hit_at_k(ranked, gold, 2) is False


def test_reciprocal_rank_rewards_higher_positions() -> None:
    assert reciprocal_rank([("BBCA_2024", 1)], {("BBCA_2024", 1)}) == pytest.approx(1.0)
    assert reciprocal_rank([("BBCA_2024", 1), ("BBCA_2024", 2)], {("BBCA_2024", 2)}) == (
        pytest.approx(0.5)
    )
    assert reciprocal_rank([("BBCA_2024", 1)], {("BBCA_2024", 9)}) == 0.0


def test_retrieval_report_scores_the_strict_and_the_answerable_page() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            banks=["BBCA"],
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]
    retriever = StubRetriever([result("BBCA_2024", 12), result("BBCA_2024", 10)])
    answerable = {"q1": {("BBCA_2024", 12), ("BBCA_2024", 10)}}

    report = evaluate_retrieval(retriever, questions, ["hybrid"], 6, answerable)["methods"][
        "hybrid"
    ]

    assert report["hit_rate"] == 1.0
    assert report["mrr"] == pytest.approx(0.5)
    assert report["answerable_hit_rate"] == 1.0
    assert report["answerable_mrr"] == pytest.approx(1.0)
    assert report["missed"] == []


def test_retrieval_report_lists_misses() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            banks=["BBCA"],
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]
    report = evaluate_retrieval(StubRetriever([result("BBCA_2024", 3)]), questions, ["bm25"], 6)

    assert report["methods"]["bm25"]["hit_rate"] == 0.0
    assert report["methods"]["bm25"]["missed"] == ["q1"]


def test_bank_coverage_requires_every_expected_bank_in_the_retrieved_chunks() -> None:
    question = GoldQuestion(
        id="mb",
        question="Bandingkan laba BBCA dan BBRI 2024",
        banks=["BBCA", "BBRI"],
        docs=(
            GoldDoc("BBCA_2024", (10,), ("54,8",)),
            GoldDoc("BBRI_2024", (20,), ("60,64",)),
        ),
        banks_expected=("BBCA", "BBRI"),
        retrieval_only=True,
    )

    covered = evaluate_retrieval(
        StubRetriever([result("BBCA_2024", 10), result("BBRI_2024", 20)]),
        [question],
        ["hybrid"],
        6,
    )["methods"]["hybrid"]
    missing = evaluate_retrieval(
        StubRetriever([result("BBCA_2024", 10)]),
        [question],
        ["hybrid"],
        6,
    )["methods"]["hybrid"]

    assert covered["bank_coverage_questions"] == 1
    assert covered["bank_coverage_rate"] == 1.0
    assert covered["bank_misses"] == []
    assert missing["bank_coverage_rate"] == 0.0
    assert missing["bank_misses"] == ["mb"]


def test_chunk_level_evidence_is_scored_on_the_retrieved_text() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            banks=["BBCA"],
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]
    retriever = StubRetriever(
        [
            result("BBCA_2024", 12, "halaman ini tidak menyebut angkanya"),
            result("BBCA_2024", 10, "laba bersih 99 triliun"),
        ]
    )

    report = evaluate_retrieval(retriever, questions, ["hybrid"], 6)["methods"]["hybrid"]

    assert report["evidence_hit_rate"] == 1.0
    assert report["evidence_mrr"] == pytest.approx(0.5)
    assert report["top1_evidence_rate"] == 0.0
    assert report["evidence_misses"] == []


def test_chunk_level_evidence_separates_a_page_hit_from_a_chunk_hit() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            banks=["BBCA"],
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]
    retriever = StubRetriever([result("BBCA_2024", 10, "halaman benar, potongan salah")])

    report = evaluate_retrieval(retriever, questions, ["hybrid"], 6)["methods"]["hybrid"]

    assert report["hit_rate"] == 1.0
    assert report["evidence_hit_rate"] == 0.0
    assert report["top1_evidence_rate"] == 0.0
    assert report["evidence_misses"] == ["q1"]


def test_top1_evidence_counts_only_the_first_chunk() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            banks=["BBCA"],
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]
    retriever = StubRetriever([result("BBCA_2024", 10, "laba 99 triliun")])

    report = evaluate_retrieval(retriever, questions, ["hybrid"], 6)["methods"]["hybrid"]

    assert report["evidence_mrr"] == 1.0
    assert report["top1_evidence_rate"] == 1.0


def test_out_of_scope_questions_are_left_out_of_retrieval_scores() -> None:
    questions = [GoldQuestion(id="oos", question="Cuaca?", out_of_scope=True)]
    report = evaluate_retrieval(StubRetriever([]), questions, ["hybrid"], 6)

    assert report["questions"] == 0
    assert report["methods"]["hybrid"]["hit_rate"] == 0.0


def test_answerable_pages_scan_the_whole_document() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]
    page_text = {
        ("BBCA_2024", 10): "laba 99",
        ("BBCA_2024", 11): "laba 99 juga",
        ("BBCA_2024", 12): "tidak menyebut",
        ("BBRI_2024", 10): "laba 99 milik bank lain",
    }

    assert answerable_pages(questions, page_text) == {"q1": {("BBCA_2024", 10), ("BBCA_2024", 11)}}


def test_numeric_values_do_not_match_inside_longer_numbers() -> None:
    assert contains_value("Rp7,01 triliun", "7,01")
    assert contains_value("7,01%", "7,01")
    assert contains_value("(7,01)", "7,01")
    assert contains_value("54.836.305", "54.836")
    assert contains_value("1.576,95", "1.576")
    assert not contains_value("47,016,211", "7,01")
    assert not contains_value("7,011", "7,01")
    assert not contains_value("127,357,014", "7,01")
    assert not contains_value("1.054.836", "54.836")
    assert not contains_value("1.054.836", "054.836")


def test_answerable_pages_ignores_numeric_substrings_inside_longer_numbers() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            doc_id="BRIS_2024",
            pages=(189,),
            must_contain=("7,00", "7,01"),
        )
    ]
    page_text = {
        ("BRIS_2024", 189): "laba bersih Rp7,01 triliun",
        ("BRIS_2024", 541): "nilai 47,016,211",
        ("BRIS_2024", 588): "kode 7,011",
        ("BRIS_2024", 616): "nilai 157,013",
        ("BRIS_2024", 618): "nilai 47,016,211",
        ("BRIS_2024", 635): "nilai 97,014",
        ("BRIS_2024", 655): "nilai 127,357,014",
    }

    assert answerable_pages(questions, page_text) == {"q1": {("BRIS_2024", 189)}}


def test_evidence_rank_ignores_numeric_substrings_inside_longer_numbers() -> None:
    results = [
        result("BRIS_2024", 541, "nilai 47,016,211"),
        result("BRIS_2024", 588, "kode 7,011"),
        result("BRIS_2024", 189, "laba bersih Rp7,01 triliun"),
    ]

    assert evidence_rank(results[:2], ["7,00", "7,01"]) is None
    assert evidence_rank(results, ["7,00", "7,01"]) == 3


def test_answer_scoring_counts_an_answer_that_cites_the_gold_page() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        ),
        GoldQuestion(id="oos", question="Cuaca?", out_of_scope=True),
    ]
    report = evaluate_answers(
        ScriptedAnswerer([answered("BBCA_2024", 10), answered("", 0, True)]), questions
    )

    assert report["in_scope"]["answer_rate"] == 1.0
    assert report["in_scope"]["citation_hit_rate"] == 1.0
    assert report["out_of_scope"]["refusal_rate"] == 1.0


def test_answer_scoring_flags_a_citation_that_misses_the_gold_page() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]
    report = evaluate_answers(ScriptedAnswerer([answered("BBCA_2024", 999)]), questions)

    assert report["in_scope"]["citation_hit_rate"] == 0.0
    assert report["in_scope"]["failures"] == ["q1"]


def test_answer_scoring_flags_a_question_the_model_refused() -> None:
    questions = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]
    report = evaluate_answers(ScriptedAnswerer([answered("", 0, True)]), questions)

    assert report["in_scope"]["refused"] == 1
    assert report["in_scope"]["answer_rate"] == 0.0
    assert report["in_scope"]["citation_hit_rate"] == 0.0


def test_answer_scoring_flags_an_out_of_scope_question_that_was_answered() -> None:
    questions = [GoldQuestion(id="oos", question="Cuaca?", out_of_scope=True)]
    report = evaluate_answers(ScriptedAnswerer([answered("BBCA_2024", 10)]), questions)

    assert report["out_of_scope"]["refusal_rate"] == 0.0
    assert report["out_of_scope"]["wrongly_answered"] == ["oos"]


class RateLimitedAnswerer:
    """Raises a quota error the given number of times, then answers."""

    def __init__(self, failures: int, then: dict) -> None:
        self.failures = failures
        self.then = then
        self.calls = 0

    def answer(self, question: str, banks=None) -> dict:
        self.calls += 1
        if self.failures > 0:
            self.failures -= 1
            raise LLMUnavailable("model call failed with status RESOURCE_EXHAUSTED")
        return self.then


class MixedAnswerer:
    """Answers or raises per scripted call, in order."""

    def __init__(self, responses: list[dict | Exception]) -> None:
        self.responses = list(responses)
        self.calls = 0

    def answer(self, question: str, banks=None) -> dict:
        self.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class DailyCapAnswerer:
    """Raises the daily cap error on every call, counting the calls."""

    def __init__(self) -> None:
        self.calls = 0

    def answer(self, question: str, banks=None) -> dict:
        self.calls += 1
        raise DailyCapReached("daily request cap of 200 reached")


def a_question() -> GoldQuestion:
    return GoldQuestion(
        id="q1",
        question="Berapa laba?",
        doc_id="BBCA_2024",
        pages=(10,),
        must_contain=("99",),
    )


def a_retrieval_only_question() -> GoldQuestion:
    return GoldQuestion(
        id="mb",
        question="Bandingkan laba BBCA dan BBRI 2024",
        docs=(
            GoldDoc("BBCA_2024", (10,), ("99",)),
            GoldDoc("BBRI_2024", (20,), ("88",)),
        ),
        banks_expected=("BBCA", "BBRI"),
        retrieval_only=True,
    )


def test_retrieval_only_rows_are_not_sent_to_the_answerer() -> None:
    questions = [a_question(), a_retrieval_only_question()]
    answerer = ScriptedAnswerer([answered("BBCA_2024", 10)])

    report = evaluate_answers(answerer, questions)

    assert report["in_scope"]["questions"] == 1
    assert [entry["id"] for entry in report["details"]] == ["q1"]


def test_rescoring_also_ignores_retrieval_only_rows() -> None:
    questions = [a_question(), a_retrieval_only_question()]
    stored = {
        "details": [
            {"id": "q1", "refused": False, "cited": [["BBCA_2024", 10]], "answer": "jawaban"},
            {"id": "mb", "refused": False, "cited": [], "answer": "jawaban"},
        ]
    }

    rescored = rescore_answers(stored, questions)

    assert rescored["in_scope"]["questions"] == 1
    assert [entry["id"] for entry in rescored["details"]] == ["q1", "mb"]


def test_a_rate_limited_question_is_retried_after_a_pause() -> None:
    answerer = RateLimitedAnswerer(1, answered("BBCA_2024", 10))
    waits: list[float] = []

    report = evaluate_answers(answerer, [a_question()], 0.0, waits.append)

    assert waits == [20.0]
    assert report["in_scope"]["answer_rate"] == 1.0
    assert report["in_scope"]["errors"] == 0


def test_a_persistent_rate_limit_is_counted_as_an_error_not_a_refusal() -> None:
    answerer = RateLimitedAnswerer(2, answered("BBCA_2024", 10))
    report = evaluate_answers(answerer, [a_question()], 0.0, lambda _: None)

    assert report["in_scope"]["errors"] == 1
    assert report["in_scope"]["refused"] == 0
    assert report["in_scope"]["answer_rate"] == 0.0


def test_errors_are_kept_out_of_the_answer_rate_denominator() -> None:
    questions = [
        a_question(),
        GoldQuestion(
            id="q2",
            question="Berapa laba lagi?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        ),
        GoldQuestion(id="oos", question="Cuaca?", out_of_scope=True),
    ]
    failures = [LLMUnavailable("busy"), LLMUnavailable("busy")]
    answerer = MixedAnswerer([answered("BBCA_2024", 10), *failures, *failures])

    report = evaluate_answers(answerer, questions, 0.0, lambda _: None)

    assert report["in_scope"]["questions"] == 2
    assert report["in_scope"]["scored"] == 1
    assert report["in_scope"]["answered"] == 1
    assert report["in_scope"]["errors"] == 1
    assert report["in_scope"]["answer_rate"] == 1.0
    assert report["out_of_scope"]["questions"] == 1
    assert report["out_of_scope"]["scored"] == 0
    assert report["out_of_scope"]["errors"] == 1
    assert report["out_of_scope"]["refused"] == 0
    assert report["out_of_scope"]["refusal_rate"] == 0.0


def test_rescoring_matches_a_fresh_run_when_errors_are_present() -> None:
    questions = [
        a_question(),
        GoldQuestion(
            id="q2",
            question="Berapa laba lagi?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        ),
        GoldQuestion(id="oos", question="Cuaca?", out_of_scope=True),
    ]
    failures = [LLMUnavailable("busy"), LLMUnavailable("busy")]
    fresh = evaluate_answers(
        MixedAnswerer([answered("BBCA_2024", 10), *failures, *failures]),
        questions,
        0.0,
        lambda _: None,
    )

    rescored = rescore_answers({"details": fresh["details"]}, questions)

    assert rescored["in_scope"] == fresh["in_scope"]
    assert rescored["out_of_scope"] == fresh["out_of_scope"]


def test_rescoring_derives_errors_from_details_not_the_stored_summary() -> None:
    questions = [
        a_question(),
        GoldQuestion(
            id="q2",
            question="Berapa laba lagi?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        ),
        GoldQuestion(id="oos", question="Cuaca?", out_of_scope=True),
    ]
    stored = {
        "in_scope": {"questions": 99, "errors": 99},
        "out_of_scope": {"questions": 99, "errors": 99},
        "details": [
            {"id": "q1", "refused": False, "cited": [["BBCA_2024", 10]], "answer": "jawaban"},
            {"id": "q2", "refused": False, "cited": [], "error": True, "reason": "daily_cap"},
            {"id": "oos", "refused": False, "cited": [], "error": True, "reason": "daily_cap"},
        ],
    }

    rescored = rescore_answers(stored, questions)

    assert rescored["in_scope"]["questions"] == 2
    assert rescored["in_scope"]["errors"] == 1
    assert rescored["in_scope"]["scored"] == 1
    assert rescored["in_scope"]["answer_rate"] == 1.0
    assert rescored["out_of_scope"]["questions"] == 1
    assert rescored["out_of_scope"]["errors"] == 1
    assert rescored["out_of_scope"]["scored"] == 0


def test_a_daily_cap_stops_the_run_without_sleeping_or_calling_again() -> None:
    questions = [
        a_question(),
        GoldQuestion(
            id="q2",
            question="Berapa laba lagi?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        ),
    ]
    answerer = DailyCapAnswerer()
    waits: list[float] = []

    report = evaluate_answers(answerer, questions, 4.5, waits.append)

    assert waits == []
    assert answerer.calls == 1
    assert report["in_scope"]["errors"] == 2
    assert report["in_scope"]["scored"] == 0
    assert report["in_scope"]["answer_rate"] == 0.0
    assert [entry["reason"] for entry in report["details"]] == ["daily_cap", "daily_cap"]


def test_a_daily_cap_on_the_retry_is_not_retried_again() -> None:
    answerer = MixedAnswerer(
        [
            LLMUnavailable("busy"),
            DailyCapReached("daily request cap of 200 reached"),
        ]
    )
    waits: list[float] = []

    report = evaluate_answers(answerer, [a_question()], 0.0, waits.append)

    assert waits == [20.0]
    assert answerer.calls == 2
    assert report["details"][0]["reason"] == "daily_cap"


def test_questions_are_paced_to_stay_under_the_per_minute_limit() -> None:
    waits: list[float] = []
    questions = [
        GoldQuestion(
            id=f"q{index}",
            question="Berapa laba?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
        for index in range(3)
    ]
    answerer = ScriptedAnswerer([answered("BBCA_2024", 10)] * 3)

    evaluate_answers(answerer, questions, pace_seconds=4.5, sleep=waits.append)

    assert waits == [4.5, 4.5]


def write_fake_index(directory: Path, rows: list[dict]) -> Path:
    index_dir = directory / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row) for row in rows]
    (index_dir / "chunks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index_dir


def chunk_row(doc_id: str, page: int, text: str) -> dict:
    bank, year = doc_id.split("_")
    return {
        "chunk_id": f"{doc_id}-p{page:04d}-c1",
        "doc_id": doc_id,
        "bank": bank,
        "year": int(year),
        "page": page,
        "text": text,
        "n_tokens": len(text.split()),
    }


def test_verify_gold_accepts_a_consistent_set(tmp_path: Path) -> None:
    index_dir = write_fake_index(tmp_path, [chunk_row("BBCA_2024", 10, "laba 99 triliun")])
    gold = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]

    assert verify_gold(gold, index_dir) == []


def test_verify_gold_flags_an_expected_value_that_is_not_on_the_page(tmp_path: Path) -> None:
    index_dir = write_fake_index(tmp_path, [chunk_row("BBCA_2024", 10, "laba 12 triliun")])
    gold = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            doc_id="BBCA_2024",
            pages=(10,),
            must_contain=("99",),
        )
    ]

    problems = verify_gold(gold, index_dir)

    assert len(problems) == 1
    assert "'99'" in problems[0] or "99" in problems[0]


def test_verify_gold_flags_a_page_that_is_missing_from_the_index(tmp_path: Path) -> None:
    index_dir = write_fake_index(tmp_path, [chunk_row("BBCA_2024", 10, "laba 99")])
    gold = [
        GoldQuestion(
            id="q1",
            question="Berapa laba?",
            doc_id="BBCA_2024",
            pages=(99,),
            must_contain=("99",),
        )
    ]

    assert "is not in the index" in verify_gold(gold, index_dir)[0]


def test_verify_gold_rejects_an_out_of_scope_question_the_documents_actually_answer(
    tmp_path: Path,
) -> None:
    index_dir = write_fake_index(tmp_path, [chunk_row("BBCA_2024", 10, "kami memakai blockchain")])
    gold = [
        GoldQuestion(
            id="oos",
            question="Apa itu blockchain?",
            out_of_scope=True,
            absent_terms=("blockchain",),
        )
    ]

    problems = verify_gold(gold, index_dir)

    assert len(problems) == 1
    assert "mention" in problems[0]


def test_absent_terms_are_optional_for_out_of_scope_questions(tmp_path: Path) -> None:
    index_dir = write_fake_index(tmp_path, [chunk_row("BBCA_2024", 10, "laba 99")])
    gold = [GoldQuestion(id="oos", question="Cuaca?", out_of_scope=True)]

    assert verify_gold(gold, index_dir) == []


def test_answer_scoring_counts_a_citation_of_any_page_holding_the_value() -> None:
    questions = [a_question()]
    report = evaluate_answers(
        ScriptedAnswerer([answered("BBCA_2024", 11)]),
        questions,
        answerable={"q1": {("BBCA_2024", 11), ("BBCA_2024", 12)}},
    )

    assert report["in_scope"]["citation_hit_rate"] == 0.0
    assert report["in_scope"]["citation_answerable_rate"] == 1.0


def test_answer_scoring_records_what_each_answer_cited() -> None:
    questions = [a_question()]
    report = evaluate_answers(ScriptedAnswerer([answered("BBCA_2024", 10)]), questions)

    assert report["details"] == [
        {
            "id": "q1",
            "refused": False,
            "cited": [("BBCA_2024", 10)],
            "answer": "jawaban",
        }
    ]


def test_a_refusal_records_the_reason_it_was_refused() -> None:
    questions = [a_question()]
    report = evaluate_answers(
        ScriptedAnswerer([answered("", 0, True, reason="model_refusal")]), questions
    )

    assert report["details"][0]["reason"] == "model_refusal"
    assert report["details"][0]["answer"] == "tidak ada"


def test_a_refusal_without_a_reason_is_still_labelled() -> None:
    questions = [a_question()]
    report = evaluate_answers(ScriptedAnswerer([answered("", 0, True)]), questions)

    assert report["details"][0]["reason"] == "unknown"


def test_a_question_that_ran_out_of_quota_is_recorded_with_its_reason() -> None:
    questions = [a_question()]
    answerer = RateLimitedAnswerer(2, answered("BBCA_2024", 10))
    report = evaluate_answers(answerer, questions, 0.0, lambda _: None)

    assert report["in_scope"]["errors"] == 1
    assert report["details"] == [
        {
            "id": "q1",
            "refused": False,
            "cited": [],
            "error": True,
            "reason": "llm_error",
        }
    ]


def test_an_out_of_scope_error_is_kept_out_of_the_refusal_rate() -> None:
    questions = [GoldQuestion(id="oos", question="Cuaca?", out_of_scope=True)]
    report = evaluate_answers(RateLimitedAnswerer(2, {}), questions, 0.0, lambda _: None)

    assert report["out_of_scope"]["errors"] == 1
    assert report["out_of_scope"]["refusal_rate"] == 0.0
    assert report["out_of_scope"]["wrongly_answered"] == []


def test_the_reported_answer_is_truncated_to_400_characters() -> None:
    questions = [a_question()]
    long_answer = "x" * 1000
    report = evaluate_answers(
        ScriptedAnswerer([answered("BBCA_2024", 10, text=long_answer)]), questions
    )

    assert len(report["details"][0]["answer"]) == 400
    assert report["details"][0]["answer"].endswith("…")


def test_truncation_does_not_leave_an_unfinished_citation() -> None:
    truncated = truncate_answer("x" * 395 + " [BBCA_2024, hlm. 112")

    assert len(truncated) <= 400
    assert "[" not in truncated
    assert truncated.endswith("…")


def test_truncation_cleans_an_already_truncated_answer() -> None:
    stored = "x" * 390 + " [BM"

    cleaned = truncate_answer(stored)

    assert cleaned == "x" * 390 + "…"
    assert len(cleaned) <= 400


def test_truncation_finishes_an_old_exact_limit_cut_at_a_word_boundary() -> None:
    stored = "kata " * 80
    assert len(stored) == 400

    cleaned = truncate_answer(stored)

    assert len(cleaned) <= 400
    assert cleaned.endswith("…")
    assert not cleaned[:-1].endswith(" ")
    assert cleaned.count("kata") == stored[: len(cleaned) - 1].count("kata")


def test_rescoring_ignores_entries_that_never_ran() -> None:
    questions = [a_question()]
    stored = {
        "in_scope": {"errors": 1},
        "out_of_scope": {"errors": 0},
        "details": [
            {
                "id": "q1",
                "refused": False,
                "cited": [],
                "error": True,
                "reason": "daily_cap",
            }
        ],
    }

    rescored = rescore_answers(stored, questions)

    assert rescored["in_scope"]["questions"] == 1
    assert rescored["in_scope"]["answered"] == 0
    assert rescored["in_scope"]["errors"] == 1


def test_rescoring_recomputes_metrics_from_a_stored_report() -> None:
    questions = [a_question(), GoldQuestion(id="oos", question="Cuaca?", out_of_scope=True)]
    stored = {
        "in_scope": {"errors": 0},
        "out_of_scope": {"errors": 0},
        "details": [
            {"id": "q1", "refused": False, "cited": [["BBCA_2024", 11]]},
            {"id": "oos", "refused": True, "cited": []},
        ],
    }

    rescored = rescore_answers(stored, questions, {"q1": {("BBCA_2024", 11)}})

    assert rescored["in_scope"]["answered"] == 1
    assert rescored["in_scope"]["citation_hit_rate"] == 0.0
    assert rescored["in_scope"]["citation_answerable_rate"] == 1.0
    assert rescored["in_scope"]["failures"] == []
    assert rescored["out_of_scope"]["refusal_rate"] == 1.0


def test_rescoring_keeps_a_refusal_out_of_the_citation_rate() -> None:
    stored = {
        "in_scope": {"errors": 0},
        "out_of_scope": {"errors": 0},
        "details": [{"id": "q1", "refused": True, "cited": []}],
    }

    rescored = rescore_answers(stored, [a_question()])

    assert rescored["in_scope"]["answered"] == 0
    assert rescored["in_scope"]["citation_answerable_rate"] == 0.0
    assert rescored["in_scope"]["refused_ids"] == ["q1"]


def test_report_is_written_as_readable_json(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "results.json"
    write_report(path, {"questions": 3})

    assert json.loads(path.read_text(encoding="utf-8")) == {"questions": 3}


def test_report_paths_are_relative_to_the_project() -> None:
    assert display_path(GOLD_PATH) == "eval/gold_questions.jsonl"
    assert display_path(Path("/tmp/elsewhere/questions.jsonl")) == "questions.jsonl"


def test_the_committed_report_contains_no_local_paths() -> None:
    report = PROJECT_ROOT / "eval" / "results" / "latest.json"
    if not report.exists():
        pytest.skip("no measured report has been committed")

    text = report.read_text(encoding="utf-8")
    assert "/home/" not in text
    assert "C:\\Users" not in text


def test_run_metadata_records_the_model_settings_and_index(tmp_path: Path) -> None:
    index_dir = write_fake_index(tmp_path, [chunk_row("BBCA_2024", 10, "laba 99")])
    (index_dir / "manifest.json").write_text(
        json.dumps({"built_at": "2026-11-25T11:05:17+00:00"}), encoding="utf-8"
    )
    settings = Settings(llm_model="gemini-test", llm_temperature=0.0)

    metadata = run_metadata(settings, index_dir, 6)

    assert metadata["llm_model"] == "gemini-test"
    assert metadata["llm_temperature"] == 0.0
    assert metadata["top_k"] == 6
    assert metadata["retrieval_method"] == "hybrid"
    assert metadata["chunk_min_tokens"] == 400
    assert metadata["chunk_max_tokens"] == 450
    assert metadata["chunk_overlap_ratio"] == 0.12
    assert metadata["max_context_chars"] == 20000
    assert metadata["context_chunk_budget"] == 12
    assert metadata["index_version"] == 1
    assert metadata["index_built_at"] == "2026-11-25T11:05:17+00:00"
    assert len(metadata["index_manifest_sha256"]) == 64
    assert metadata["index_bundle_sha256"] == settings.index_bundle_sha256
    assert "llm_api_key" not in metadata


def test_run_metadata_survives_a_missing_manifest(tmp_path: Path) -> None:
    index_dir = write_fake_index(tmp_path, [chunk_row("BBCA_2024", 10, "laba 99")])

    metadata = run_metadata(Settings(), index_dir, 6)

    assert "index_manifest_sha256" not in metadata
    assert metadata["top_k"] == 6
