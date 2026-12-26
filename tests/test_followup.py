"""Tests for the deterministic follow-up rewrite used before retrieval."""

from __future__ import annotations

import pytest

from rag.config import BANKS, PROJECT_ROOT, Settings
from rag.evaluate import evidence_rank, load_gold
from rag.followup import mentions_bank, rewrite_followup
from rag.retriever import Retriever

INDEX_CHUNKS = PROJECT_ROOT / "index" / "chunks.jsonl"
needs_index = pytest.mark.skipif(
    not INDEX_CHUNKS.exists(), reason="the derived index is not present"
)


def test_a_year_followup_reuses_the_previous_question_and_changes_the_year() -> None:
    rewritten = rewrite_followup("kalau 2023?", "Berapa laba bersih BCA 2024?")

    assert rewritten == "Berapa laba bersih BCA 2023?"


def test_a_bare_year_is_treated_as_a_followup() -> None:
    assert rewrite_followup("2023?", "Bagaimana rasio NPL BMRI 2024?") == (
        "Bagaimana rasio NPL BMRI 2023?"
    )


def test_a_topic_followup_appends_when_the_previous_question_has_no_metric() -> None:
    assert rewrite_followup("kalau CAR?", "Bagaimana kondisi BCA 2024?") == (
        "Bagaimana kondisi BCA 2024? CAR"
    )


def test_a_followup_without_a_year_in_the_antecedent_adds_the_year() -> None:
    assert rewrite_followup("untuk 2023?", "Bagaimana NPL BCA?") == "Bagaimana NPL BCA 2023?"


def test_a_year_followup_replaces_the_previous_metric() -> None:
    previous = "Berapa laba bersih BCA 2024?"

    assert rewrite_followup("kalau CAR 2023?", previous) == "Berapa CAR BCA 2023?"
    assert rewrite_followup("kalau NPL 2023?", previous) == "Berapa NPL BCA 2023?"


def test_common_topic_swaps_replace_rather_than_append_the_old_metric() -> None:
    assert rewrite_followup("kalau aset 2023?", "Berapa laba bersih BCA 2024?") == (
        "Berapa total aset BCA 2023?"
    )
    assert rewrite_followup("kalau aset 2023?", "Berapa laba bersih Mandiri 2024?") == (
        "Berapa total aset Mandiri 2023?"
    )
    assert rewrite_followup("kalau aset 2024?", "Berapa laba bersih BNI 2024?") == (
        "Berapa total aset BNI 2024?"
    )
    assert rewrite_followup("kalau NPL 2024?", "Berapa laba bersih BSI 2024?") == (
        "Berapa NPF BSI 2024?"
    )
    assert rewrite_followup("kalau NPL 2024?", "Berapa total aset BMRI 2023?") == (
        "Berapa NPL BMRI 2024?"
    )


def test_laba_topic_expands_to_laba_bersih() -> None:
    assert rewrite_followup("kalau laba 2024?", "Berapa laba bersih BNI tahun 2023?") == (
        "Berapa laba bersih BNI tahun 2024?"
    )
    assert rewrite_followup("kalau laba 2023?", "Berapa total aset BRI pada akhir tahun 2023?") == (
        "Berapa laba bersih BRI pada akhir tahun 2023?"
    )


def test_loan_at_risk_parenthetical_is_replaced_whole() -> None:
    previous = "Berapa total loan at risk (LaR) BNI pada Desember 2024?"

    assert rewrite_followup("kalau aset 2023?", previous) == (
        "Berapa total aset BNI pada Desember 2023?"
    )
    assert rewrite_followup("kalau aset 2024?", previous) == (
        "Berapa total aset BNI pada Desember 2024?"
    )
    assert rewrite_followup("kalau laba 2023?", previous) == ("Berapa laba bersih BNI tahun 2023?")
    assert rewrite_followup("kalau CAR 2023?", previous) == ("Berapa CAR BNI pada Desember 2023?")
    assert rewrite_followup("kalau NPL 2023?", previous) == ("Berapa NPL BNI pada Desember 2023?")


def test_qualifier_alternation_does_not_leave_a_fragment() -> None:
    assert (
        rewrite_followup("kalau aset 2023?", "Berapa laba bersih konsolidasian BCA 2024?")
        == "Berapa total aset BCA 2023?"
    )
    assert (
        rewrite_followup("kalau aset 2023?", "Berapa laba bersih konsolidasian dan bruto BCA 2024?")
        == "Berapa total aset BCA 2023?"
    )


def test_parenthetical_metric_aliases_are_replaced_whole() -> None:
    car_previous = "Berapa rasio kecukupan modal (CAR) BCA tahun 2024?"

    assert rewrite_followup("kalau CAR 2023?", car_previous) == "Berapa CAR BCA tahun 2023?"
    assert rewrite_followup("kalau NPL 2024?", car_previous) == "Berapa NPL BCA tahun 2024?"

    dpk_previous = "Berapa dana pihak ketiga (simpanan nasabah) BMRI dan BBNI tahun 2023?"

    assert rewrite_followup("kalau laba 2023?", dpk_previous) == (
        "Berapa laba bersih BMRI dan BBNI tahun 2023?"
    )


def test_app_example_qualifiers_are_replaced_cleanly() -> None:
    previous = "Apa risiko utama yang dilaporkan?"

    assert rewrite_followup("kalau aset 2023?", previous) == "Berapa total aset 2023?"
    assert rewrite_followup("kalau NPL 2024?", previous) == "Berapa NPL 2024?"
    assert rewrite_followup("kalau CAR 2023?", previous) == "Berapa CAR 2023?"


def test_npf_adaptation_applies_inside_multi_word_topics() -> None:
    previous = "Berapa laba bersih BSI 2024?"

    assert rewrite_followup("kalau NPL gross 2024?", previous) == "Berapa NPF gross BSI 2024?"
    assert rewrite_followup("kalau rasio NPL 2024?", previous) == ("Berapa rasio NPF BSI 2024?")
    assert (
        rewrite_followup("kalau NPF gross 2024?", "Berapa laba bersih BCA 2024?")
        == "Berapa NPL gross BCA 2024?"
    )


@needs_index
def test_common_topic_swaps_keep_the_target_evidence_in_the_top_six() -> None:
    retriever = Retriever.from_index(PROJECT_ROOT / "index", Settings())
    gold = {question.id: question for question in load_gold()}
    cases = [
        ("kalau aset 2023?", "Berapa laba bersih BCA 2024?", "bbca-2023-assets"),
        ("kalau aset 2023?", "Berapa laba bersih Mandiri 2024?", "bmri-2023-assets"),
        ("kalau aset 2024?", "Berapa laba bersih BNI 2024?", "bbni-2024-assets"),
        ("kalau NPL 2024?", "Berapa laba bersih BSI 2024?", "bris-2024-npf"),
        ("kalau CAR 2023?", "Berapa laba bersih BCA 2024?", "bbca-2023-car"),
        ("kalau NPL 2024?", "Berapa laba bersih BBRI 2024?", "bbri-2024-npl"),
        (
            "kalau NPL 2024?",
            "Berapa rasio kecukupan modal (CAR) BCA tahun 2024?",
            "bbca-2024-npl",
        ),
        (
            "kalau CAR 2023?",
            "Berapa rasio kecukupan modal (CAR) BCA tahun 2024?",
            "bbca-2023-car",
        ),
        ("kalau laba 2024?", "Berapa total aset BNI tahun 2024?", "bbni-2024-profit"),
        ("kalau laba 2023?", "Berapa rasio CAR BRI tahun 2024?", "bbri-2023-profit"),
        (
            "kalau aset 2023?",
            "Berapa total loan at risk (LaR) BNI pada Desember 2024?",
            "bbni-2023-assets",
        ),
        (
            "kalau aset 2024?",
            "Berapa total loan at risk (LaR) BNI pada Desember 2024?",
            "bbni-2024-assets",
        ),
        (
            "kalau laba 2023?",
            "Berapa total loan at risk (LaR) BNI pada Desember 2024?",
            "bbni-2023-profit",
        ),
        (
            "kalau laba 2024?",
            "Berapa total loan at risk (LaR) BNI pada Desember 2024?",
            "bbni-2024-profit",
        ),
    ]

    for follow_up, previous, gold_id in cases:
        question = gold[gold_id]
        rewritten = rewrite_followup(follow_up, previous)
        results = retriever.search(rewritten, question.banks, 6, "hybrid")
        assert evidence_rank(results, question.must_contain) is not None, (
            gold_id,
            rewritten,
        )


@needs_index
def test_same_bank_topic_matrix_keeps_target_evidence_in_top_six() -> None:
    retriever = Retriever.from_index(PROJECT_ROOT / "index", Settings())
    gold = {question.id: question for question in load_gold()}
    matrix = [
        ("bbni-2024-profit", "Berapa total aset BNI tahun 2024?", "kalau laba 2024?"),
        (
            "bbni-2023-assets",
            "Berapa total loan at risk (LaR) BNI pada Desember 2024?",
            "kalau aset 2023?",
        ),
        (
            "bbni-2024-assets",
            "Berapa total loan at risk (LaR) BNI pada Desember 2024?",
            "kalau aset 2024?",
        ),
        (
            "bbni-2023-profit",
            "Berapa total loan at risk (LaR) BNI pada Desember 2024?",
            "kalau laba 2023?",
        ),
        (
            "bbni-2024-profit",
            "Berapa total loan at risk (LaR) BNI pada Desember 2024?",
            "kalau laba 2024?",
        ),
        ("bbni-2023-deposits", "Berapa laba bersih BNI tahun 2023?", "kalau DPK 2023?"),
        ("bbri-2023-profit", "Berapa rasio CAR BRI tahun 2024?", "kalau laba 2023?"),
        ("bbri-2024-car", "Berapa laba bersih BRI tahun 2024?", "kalau CAR 2024?"),
        ("bbri-2024-npl", "Berapa laba bersih BRI tahun 2024?", "kalau NPL 2024?"),
        (
            "bmri-2024-profit",
            "Berapa total aset Bank Mandiri tahun 2023?",
            "kalau laba 2024?",
        ),
        (
            "bmri-2023-assets",
            "Berapa total CAR Bank Mandiri tahun 2023?",
            "kalau aset 2023?",
        ),
        (
            "bmri-2023-car",
            "Berapa laba bersih Bank Mandiri tahun 2024?",
            "kalau CAR 2023?",
        ),
        (
            "bmri-2023-dpk",
            "Berapa laba bersih Bank Mandiri tahun 2024?",
            "kalau DPK 2023?",
        ),
        (
            "bmri-2024-npl-coverage",
            "Berapa laba bersih Bank Mandiri tahun 2024?",
            "kalau NPL coverage 2024?",
        ),
        (
            "bris-2024-profit",
            "Berapa total aset Bank Syariah Indonesia tahun 2024?",
            "kalau laba 2024?",
        ),
        (
            "bris-2024-assets",
            "Berapa laba bersih Bank Syariah Indonesia tahun 2024?",
            "kalau aset 2024?",
        ),
        (
            "bris-2023-npf",
            "Berapa laba bersih Bank Syariah Indonesia tahun 2023?",
            "kalau NPL gross 2023?",
        ),
        (
            "bris-2023-car",
            "Berapa laba bersih Bank Syariah Indonesia tahun 2023?",
            "kalau CAR 2023?",
        ),
    ]

    for gold_id, previous, follow_up in matrix:
        question = gold[gold_id]
        rewritten = rewrite_followup(follow_up, previous)
        results = retriever.search(rewritten, question.banks, 6, "hybrid")
        assert evidence_rank(results, question.must_contain) is not None, (
            gold_id,
            rewritten,
        )


@needs_index
def test_app_example_asset_swap_finds_assets_with_one_or_all_banks_selected() -> None:
    retriever = Retriever.from_index(PROJECT_ROOT / "index", Settings())
    question = {item.id: item for item in load_gold()}["bbca-2023-assets"]
    rewritten = rewrite_followup("kalau aset 2023?", "Apa risiko utama yang dilaporkan?")

    for banks in (["BBCA"], list(BANKS)):
        results = retriever.search(rewritten, banks, 6, "hybrid")
        assert evidence_rank(results, question.must_contain) is not None, (banks, rewritten)


def test_a_short_question_with_a_year_is_not_treated_as_a_followup() -> None:
    previous = "Berapa laba bersih BCA 2024?"

    assert rewrite_followup("Berapa NPL 2024?", previous) == "Berapa NPL 2024?"
    assert rewrite_followup("NPL 2024?", previous) == "NPL 2024?"
    assert rewrite_followup("Berapa laba bersih 2024?", "Bagaimana NPL BRIS 2024?") == (
        "Berapa laba bersih 2024?"
    )


def test_a_followup_that_names_a_ticker_stands_on_its_own() -> None:
    previous = "Berapa NPL BRIS 2024?"

    for ticker in ("BBCA", "BBRI", "BMRI", "BBNI", "BRIS"):
        assert rewrite_followup(f"kalau {ticker} 2023?", previous) == f"kalau {ticker} 2023?"


def test_ticker_codes_count_as_bank_mentions() -> None:
    for ticker in ("BBCA", "BBRI", "BMRI", "BBNI", "BRIS"):
        assert mentions_bank(ticker) is True


def test_the_first_question_is_never_rewritten() -> None:
    assert rewrite_followup("kalau 2023?", None) == "kalau 2023?"


def test_a_followup_that_names_a_bank_stands_on_its_own() -> None:
    previous = "Berapa laba bersih BCA 2024?"

    assert rewrite_followup("kalau BCA 2023?", previous) == "kalau BCA 2023?"
    assert mentions_bank("bagaimana dengan Bank Mandiri?") is True


def test_a_long_question_is_not_treated_as_a_followup() -> None:
    question = "kalau saya ingin membandingkan semua rasio keuangan tahun 2023?"

    assert rewrite_followup(question, "Berapa laba bersih BCA 2024?") == question


def test_a_normal_short_question_is_not_rewritten() -> None:
    assert rewrite_followup("Berapa NPL?", "Berapa laba bersih BCA 2024?") == "Berapa NPL?"
