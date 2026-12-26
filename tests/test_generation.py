"""Tests for prompting, citation validation, refusals, caching, and the quota cap."""

from __future__ import annotations

from datetime import date

import pytest

from rag.config import Settings
from rag.generator import (
    REFUSAL_TEXT,
    DailyCapReached,
    Generator,
    LLMUnavailable,
    with_retry,
)
from rag.pipeline import Answerer, build_prompt, expand_context, is_refusal, validate_answer
from rag.schemas import Chunk, RetrievedChunk


class FakeModel:
    """Records every prompt and replays a prepared answer."""

    def __init__(self, reply: str = "Laba bersih naik [BBCA_2024, hlm. 112].") -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


class FailingModel:
    def generate(self, prompt: str) -> str:
        raise LLMUnavailable("quota exhausted")


class StubRetriever:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self.results = results
        self.calls: list[tuple[str, list[str] | None]] = []

    def search(self, query: str, banks: list[str] | None = None, **kwargs: object):
        self.calls.append((query, banks))
        return list(self.results)

    def page_chunks(self, doc_id: str, page: int) -> list[Chunk]:
        return [
            result.chunk
            for result in self.results
            if result.chunk.doc_id == doc_id and result.chunk.page == page
        ]


def make_result(
    doc_id: str = "BBCA_2024",
    page: int = 112,
    text: str = "Laba bersih tumbuh 12,7 persen menjadi Rp54,8 triliun.",
    score: float = 0.03,
    chunk_index: int = 1,
) -> RetrievedChunk:
    bank, year = doc_id.split("_")
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=f"{doc_id}-p{page:04d}-c{chunk_index}",
            doc_id=doc_id,
            bank=bank,
            year=int(year),
            page=page,
            text=text,
            n_tokens=len(text.split()),
        ),
        score=score,
    )


def make_answerer(
    reply: str = "Laba bersih naik [BBCA_2024, hlm. 112].",
    results: list[RetrievedChunk] | None = None,
    settings: Settings | None = None,
    today: date | None = None,
) -> tuple[Answerer, FakeModel, StubRetriever]:
    settings = settings or Settings()
    model = FakeModel(reply)
    retriever = StubRetriever(results if results is not None else [make_result()])
    answerer = Answerer(
        retriever, Generator(model, settings, today=lambda: today or date(2026, 1, 1)), settings
    )
    return answerer, model, retriever


class PageRetriever:
    """Returns a fixed sibling list per page, for context expansion tests."""

    def __init__(self, pages: dict[tuple[str, int], list[Chunk]]) -> None:
        self.pages = pages

    def page_chunks(self, doc_id: str, page: int) -> list[Chunk]:
        return list(self.pages.get((doc_id, page), []))


def test_expand_context_keeps_every_top_result_before_siblings() -> None:
    first = make_result(page=112)
    second = make_result(page=113)
    sibling_112 = make_result(page=112, text="Potongan lain di halaman 112.", chunk_index=2)
    sibling_113 = make_result(page=113, text="Potongan lain di halaman 113.", chunk_index=2)
    retriever = PageRetriever(
        {
            ("BBCA_2024", 112): [first.chunk, sibling_112.chunk],
            ("BBCA_2024", 113): [second.chunk, sibling_113.chunk],
        }
    )

    expanded = expand_context([first, second], retriever, 4)

    assert [result.chunk.chunk_id for result in expanded] == [
        first.chunk.chunk_id,
        second.chunk.chunk_id,
        sibling_112.chunk.chunk_id,
        sibling_113.chunk.chunk_id,
    ]


def test_expand_context_respects_the_chunk_budget() -> None:
    first = make_result(page=112)
    sibling = make_result(page=112, chunk_index=2)
    retriever = PageRetriever({("BBCA_2024", 112): [first.chunk, sibling.chunk]})

    assert [result.chunk.chunk_id for result in expand_context([first], retriever, 1)] == [
        first.chunk.chunk_id
    ]
    assert [result.chunk.chunk_id for result in expand_context([first], retriever, 2)] == [
        first.chunk.chunk_id,
        sibling.chunk.chunk_id,
    ]


def test_expanded_context_reaches_the_prompt_with_page_labels() -> None:
    first = make_result(page=112)
    sibling = make_result(page=112, text="Laba bersih Rp54,8 triliun.", chunk_index=2)
    retriever = PageRetriever({("BBCA_2024", 112): [first.chunk, sibling.chunk]})

    prompt = build_prompt(
        "Berapa laba bersih?", expand_context([first], retriever, 3), max_context_chars=5000
    )

    assert "[BBCA_2024, hlm. 112]" in prompt
    assert "Laba bersih Rp54,8 triliun." in prompt


def test_grounded_answer_keeps_its_citation() -> None:
    answerer, _, _ = make_answerer()
    result = answerer.answer("Berapa laba bersih 2024?")

    assert result["refused"] is False
    assert "reason" not in result
    assert "[BBCA_2024, hlm. 112]" in result["answer"]
    assert result["sources"] == [
        {
            "doc": "BBCA_2024",
            "page": 112,
            "snippet": "Laba bersih tumbuh 12,7 persen menjadi Rp54,8 triliun.",
        }
    ]


def test_invented_citation_is_removed_but_real_one_survives() -> None:
    answerer, _, _ = make_answerer(
        reply="Laba naik [BBCA_2024, hlm. 112] dan beban turun [BBNI_2019, hlm. 999]."
    )
    result = answerer.answer("Bagaimana laba?")

    assert "[BBCA_2024, hlm. 112]" in result["answer"]
    assert "BBNI_2019" not in result["answer"]
    assert "999" not in result["answer"]
    assert [source["doc"] for source in result["sources"]] == ["BBCA_2024"]


def test_answer_without_any_valid_citation_becomes_a_refusal() -> None:
    answerer, _, _ = make_answerer(reply="Laba bersih naik 12,7 persen.")
    result = answerer.answer("Berapa laba bersih?")

    assert result["refused"] is True
    assert result["reason"] == "invalid_or_missing_citation"
    assert result["answer"] == REFUSAL_TEXT
    assert result["sources"] == []


def test_model_refusal_is_passed_through_without_sources() -> None:
    answerer, _, _ = make_answerer(reply=REFUSAL_TEXT)
    result = answerer.answer("Siapa direktur utama tahun 2030?")

    assert result["refused"] is True
    assert result["reason"] == "model_refusal"
    assert result["answer"] == REFUSAL_TEXT
    assert result["sources"] == []


def test_near_miss_refusal_wording_is_still_a_refusal() -> None:
    answerer, _, _ = make_answerer(reply="Informasi itu tidak ada di dokumen yang tersedia.")
    result = answerer.answer("Berapa harga saham besok?")

    assert result["refused"] is True
    assert result["reason"] == "model_refusal"
    assert result["answer"] == REFUSAL_TEXT


def test_refusal_with_an_invented_citation_is_still_a_model_refusal() -> None:
    answerer, _, _ = make_answerer(reply=f"{REFUSAL_TEXT} [BBNI_2019, hlm. 999]")
    result = answerer.answer("Berapa harga saham besok?")

    assert result["refused"] is True
    assert result["reason"] == "model_refusal"


def test_empty_question_is_refused_without_calling_the_model() -> None:
    answerer, model, retriever = make_answerer()
    result = answerer.answer("   ")

    assert result["refused"] is True
    assert result["reason"] == "empty_question"
    assert model.prompts == []
    assert retriever.calls == []


def test_bank_filter_reaches_the_retriever() -> None:
    answerer, _, retriever = make_answerer()
    answerer.answer("Bagaimana NPL?", banks=["BBRI", "BMRI"])

    assert retriever.calls == [("Bagaimana NPL?", ["BBRI", "BMRI"])]


def test_no_retrieved_passages_refuses_before_spending_a_request() -> None:
    answerer, model, _ = make_answerer(results=[])
    result = answerer.answer("Apa itu bank?")

    assert result["refused"] is True
    assert result["reason"] == "no_passages"
    assert model.prompts == []


def test_relevance_floor_refuses_weak_matches() -> None:
    settings = Settings(min_relevance_score=0.02)
    answerer, model, _ = make_answerer(results=[make_result(score=0.001)], settings=settings)
    result = answerer.answer("Pertanyaan tidak relevan?")

    assert result["refused"] is True
    assert result["reason"] == "below_relevance_floor"
    assert model.prompts == []


def test_prompt_carries_the_citation_label_and_the_question() -> None:
    results = [make_result(), make_result(page=113, text="Beban pajak turun.")]
    prompt = build_prompt("Berapa laba bersih?", results, 14000)

    assert "[BBCA_2024, hlm. 112]" in prompt
    assert "[BBCA_2024, hlm. 113]" in prompt
    assert prompt.rstrip().endswith("PERTANYAAN: Berapa laba bersih?\n\nJAWABAN:")


def test_prompt_stops_adding_passages_past_the_context_budget() -> None:
    results = [make_result(page=page, text="x" * 400) for page in range(1, 11)]
    prompt = build_prompt("Pertanyaan", results, 1200)

    assert "[BBCA_2024, hlm. 1]" in prompt
    assert "[BBCA_2024, hlm. 10]" not in prompt


def test_answer_is_trimmed_of_the_leading_label() -> None:
    answerer, _, _ = make_answerer(reply="Jawaban: Laba naik [BBCA_2024, hlm. 112].")
    result = answerer.answer("Bagaimana laba?")

    assert result["answer"].startswith("Laba naik")


def test_llm_failure_is_raised_for_the_ui_to_translate() -> None:
    settings = Settings()
    retriever = StubRetriever([make_result()])
    answerer = Answerer(retriever, Generator(FailingModel(), settings), settings)

    with pytest.raises(LLMUnavailable):
        answerer.answer("Berapa laba bersih?")


def test_cache_returns_the_same_answer_without_a_second_model_call() -> None:
    answerer, model, _ = make_answerer()
    first = answerer.answer("Berapa laba bersih?")
    second = answerer.answer("Berapa laba bersih?")

    assert first == second
    assert len(model.prompts) == 1


def test_distinct_questions_each_call_the_model_once() -> None:
    answerer, model, _ = make_answerer()
    answerer.answer("Berapa laba bersih?")
    answerer.answer("Bagaimana rasio NPL?")

    assert len(model.prompts) == 2


def test_daily_cap_stops_the_extra_request() -> None:
    settings = Settings(daily_request_cap=2)
    model = FakeModel()
    generator = Generator(model, settings, today=lambda: date(2026, 1, 1))

    generator.generate("pertanyaan satu")
    generator.generate("pertanyaan dua")
    with pytest.raises(DailyCapReached):
        generator.generate("pertanyaan tiga")

    assert len(model.prompts) == 2
    assert generator.requests_used_today == 2


def test_daily_cap_resets_on_a_new_day() -> None:
    settings = Settings(daily_request_cap=1)
    today = date(2026, 1, 1)
    generator = Generator(FakeModel(), settings, today=lambda: today)

    generator.generate("pertanyaan satu")
    with pytest.raises(DailyCapReached):
        generator.generate("pertanyaan dua")

    today = date(2026, 1, 2)
    assert generator.generate("pertanyaan dua")


def test_cap_of_zero_means_unlimited() -> None:
    settings = Settings(daily_request_cap=0)
    generator = Generator(FakeModel(), settings, today=lambda: date(2026, 1, 1))

    for index in range(5):
        generator.generate(f"pertanyaan {index}")

    assert generator.requests_used_today == 0


def test_cache_stays_within_its_size_limit() -> None:
    settings = Settings(cache_size=2)
    generator = Generator(FakeModel(), settings, today=lambda: date(2026, 1, 1))

    for index in range(5):
        generator.generate(f"pertanyaan {index}")

    assert generator.cached_answers == 2


def test_is_refusal_ignores_case_and_extra_space() -> None:
    assert is_refusal("  INFORMASI   itu tidak ada")
    assert not is_refusal("Laba bersih naik 12,7 persen.")


def test_validate_answer_keeps_page_order_of_first_mention() -> None:
    results = [make_result(page=112), make_result(page=113)]
    answer, cited, reason = validate_answer(
        "Naik [BBCA_2024, hlm. 113], lalu turun [BBCA_2024, hlm. 112].", results
    )

    assert reason is None
    assert [result.chunk.page for result in cited] == [113, 112]
    assert answer.count("[BBCA_2024") == 2


def test_validate_answer_names_the_reason_a_reply_cannot_be_used() -> None:
    results = [make_result(page=112)]

    refused = validate_answer(REFUSAL_TEXT, results)
    invented = validate_answer("Naik [BBNI_2019, hlm. 999].", results)
    accepted = validate_answer("Naik [BBCA_2024, hlm. 112].", results)

    assert refused[2] == "model_refusal"
    assert invented[2] == "invalid_or_missing_citation"
    assert accepted[2] is None


def test_multi_page_bracket_is_accepted_when_every_page_was_retrieved() -> None:
    results = [make_result(page=112), make_result(page=113)]

    answer, cited, reason = validate_answer("Naik [BBCA_2024, hlm. 112, 113].", results)

    assert reason is None
    assert "[BBCA_2024, hlm. 112, 113]" in answer
    assert [result.chunk.page for result in cited] == [112, 113]


def test_multi_page_bracket_drops_pages_that_were_not_retrieved() -> None:
    results = [make_result(page=112)]

    answer, cited, reason = validate_answer("Naik [BBCA_2024, hlm. 112, 999].", results)

    assert reason is None
    assert "[BBCA_2024, hlm. 112]" in answer
    assert "999" not in answer
    assert [result.chunk.page for result in cited] == [112]


def test_a_multi_page_bracket_with_no_retrieved_page_is_refused() -> None:
    results = [make_result(page=112)]

    answer, cited, reason = validate_answer("Naik [BBCA_2024, hlm. 998, 999].", results)

    assert reason == "invalid_or_missing_citation"
    assert answer == REFUSAL_TEXT
    assert cited == []


def test_a_page_range_is_expanded_before_validation() -> None:
    results = [make_result(page=112), make_result(page=113)]

    answer, cited, reason = validate_answer("Naik [BBCA_2024, hlm. 112-113].", results)

    assert reason is None
    assert "[BBCA_2024, hlm. 112, 113]" in answer
    assert [result.chunk.page for result in cited] == [112, 113]


def test_citation_markers_are_case_insensitive_and_allow_pdf() -> None:
    results = [make_result(page=112)]

    answer, cited, reason = validate_answer("Naik [BBCA_2024, Hal. PDF 112].", results)

    assert reason is None
    assert "[BBCA_2024, hlm. 112]" in answer
    assert [result.chunk.page for result in cited] == [112]


def test_semicolon_separated_entries_are_validated_one_by_one() -> None:
    results = [make_result(page=112), make_result(page=113)]

    answer, cited, reason = validate_answer(
        "Naik [BBCA_2024, hlm. 112; BBCA_2024, hlm. 113].", results
    )

    assert reason is None
    assert "[BBCA_2024, hlm. 112, 113]" in answer
    assert [result.chunk.page for result in cited] == [112, 113]


def test_an_unretrieved_entry_inside_a_semicolon_bracket_is_stripped() -> None:
    results = [make_result(page=112)]

    answer, cited, reason = validate_answer(
        "Naik [BBCA_2024, hlm. 112; BBCA_2024, hlm. 999].", results
    )

    assert reason is None
    assert "[BBCA_2024, hlm. 112]" in answer
    assert "[BBCA_2024, hlm. 999]" not in answer
    assert [result.chunk.page for result in cited] == [112]


def test_a_bracket_with_a_document_but_no_page_is_stripped() -> None:
    results = [make_result(page=112)]

    answer, cited, reason = validate_answer(
        "Naik [BBCA_2024, hlm. 112] karena [BBCA_2024].", results
    )

    assert reason is None
    assert "karena [BBCA_2024]" not in answer
    assert answer.endswith("karena.")
    assert [result.chunk.page for result in cited] == [112]


def test_a_bracket_with_a_page_marker_but_no_document_is_stripped() -> None:
    results = [make_result(page=112)]

    answer, cited, reason = validate_answer(
        "Naik [BBCA_2024, hlm. 112] menurut [hlm. 999].", results
    )

    assert reason is None
    assert "[hlm. 999]" not in answer
    assert answer.endswith("menurut.")
    assert [result.chunk.page for result in cited] == [112]


def test_an_unclosed_citation_is_stripped_even_with_a_valid_one_before_it() -> None:
    results = [make_result(doc_id="BMRI_2023", page=9)]

    answer, cited, reason = validate_answer(
        "Naik [BMRI_2023, hlm. 9] [BMRI_2023, hlm. 999", results
    )

    assert reason is None
    assert "999" not in answer
    assert answer == "Naik [BMRI_2023, hlm. 9]"
    assert [result.chunk.page for result in cited] == [9]


def test_an_unclosed_citation_after_a_period_is_stripped() -> None:
    results = [make_result(doc_id="BMRI_2023", page=9)]

    answer, cited, reason = validate_answer(
        "Naik [BMRI_2023, hlm. 9]. [BMRI_2023, hlm. 999", results
    )

    assert reason is None
    assert "999" not in answer
    assert answer == "Naik [BMRI_2023, hlm. 9]."
    assert [result.chunk.page for result in cited] == [9]


def test_an_unclosed_invalid_citation_alone_causes_a_refusal() -> None:
    results = [make_result(doc_id="BMRI_2023", page=9)]

    answer, cited, reason = validate_answer("Naik [BMRI_2023, hlm. 999)", results)

    assert reason == "invalid_or_missing_citation"
    assert answer == REFUSAL_TEXT
    assert cited == []


def test_double_brackets_are_collapsed_to_one_valid_citation() -> None:
    results = [make_result(page=112)]

    answer, cited, reason = validate_answer("Naik [[BBCA_2024, hlm. 112]].", results)

    assert reason is None
    assert answer == "Naik [BBCA_2024, hlm. 112]."
    assert "[[" not in answer
    assert [result.chunk.page for result in cited] == [112]


def test_empty_brackets_are_removed_and_plain_brackets_are_left() -> None:
    results = [make_result(page=112)]

    answer, cited, reason = validate_answer("Naik [BBCA_2024, hlm. 112] [] [[]] [docs].", results)

    assert reason is None
    assert "[]" not in answer
    assert "[docs]" in answer
    assert [result.chunk.page for result in cited] == [112]


def test_reversed_and_oversized_ranges_never_print_unretrieved_pages() -> None:
    results = [make_result(page=112)]

    reversed_range = validate_answer("Naik [BBCA_2024, hlm. 100-50].", results)
    oversized = validate_answer("Naik [BBCA_2024, hlm. 1-9999].", results)

    assert reversed_range[2] == "invalid_or_missing_citation"
    assert "100" not in reversed_range[0]
    assert oversized[2] == "invalid_or_missing_citation"
    assert "9999" not in oversized[0]


def test_llm_failures_carry_a_reason_that_matches_the_refusal_reasons() -> None:
    from rag.generator import DailyCapReached
    from rag.pipeline import REFUSAL_REASONS

    assert LLMUnavailable("busy").reason == "llm_error"
    assert DailyCapReached("cap").reason == "daily_cap"
    assert {LLMUnavailable.reason, DailyCapReached.reason} <= set(REFUSAL_REASONS)


def test_retry_recovers_from_a_transient_failure() -> None:
    calls: list[int] = []

    def flaky() -> str:
        calls.append(1)
        if len(calls) == 1:
            raise LLMUnavailable("model call failed with status DEADLINE_EXCEEDED", retryable=True)
        return "jawaban"

    assert with_retry(flaky, attempts=2, backoff_seconds=0, sleep=lambda _: None) == "jawaban"
    assert len(calls) == 2


def test_retry_gives_up_and_raises_the_last_error() -> None:
    def always_fails() -> str:
        raise LLMUnavailable("model call failed with status UNAVAILABLE", retryable=True)

    with pytest.raises(LLMUnavailable, match="UNAVAILABLE"):
        with_retry(always_fails, attempts=3, backoff_seconds=0, sleep=lambda _: None)


def test_retry_does_not_repeat_a_permanent_failure() -> None:
    calls: list[int] = []

    def quota_exhausted() -> str:
        calls.append(1)
        raise LLMUnavailable("model call failed with status RESOURCE_EXHAUSTED")

    with pytest.raises(LLMUnavailable):
        with_retry(quota_exhausted, attempts=3, backoff_seconds=0, sleep=lambda _: None)
    assert len(calls) == 1


def test_retry_backs_off_between_attempts() -> None:
    waits: list[float] = []

    def always_fails() -> str:
        raise LLMUnavailable("busy", retryable=True)

    with pytest.raises(LLMUnavailable):
        with_retry(always_fails, attempts=3, backoff_seconds=0.5, sleep=waits.append)

    assert waits == [0.5, 1.0]


def test_missing_llm_configuration_is_reported_before_any_call() -> None:
    settings = Settings(llm_model=None, llm_api_key=None)
    assert settings.llm_configured is False
