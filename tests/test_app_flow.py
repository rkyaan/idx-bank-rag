"""End-to-end UI checks driven by Streamlit's own test harness.

The pipeline is replaced by a stub, so the whole conversation flow can be exercised
without loading the index or spending free-tier quota.
"""

from __future__ import annotations

import logging
from datetime import date

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app as app_module
import rag.index_bundle
import rag.pipeline
from rag.config import PROJECT_ROOT, Settings
from rag.generator import DailyCapReached, Generator, LLMUnavailable
from rag.pipeline import Answerer
from rag.schemas import Chunk, RetrievedChunk

APP_PATH = PROJECT_ROOT / "app.py"

ANSWER = {
    "answer": "Laba bersih naik [BBCA_2024, hlm. 647].",
    "sources": [{"doc": "BBCA_2024", "page": 647, "snippet": "Laba bersih 54,8 triliun."}],
    "refused": False,
}
REFUSAL_RESULT = {"answer": "tidak ada di dokumen", "sources": [], "refused": True}


@pytest.fixture
def chat(monkeypatch: pytest.MonkeyPatch) -> tuple[AppTest, list[tuple[str, list[str]]]]:
    """Return a running app whose pipeline answers from a stub.

    LLM environment variables are cleared and dummy credentials are supplied, so the
    flow behaves the same in CI where no .env file or API key exists.
    """
    calls: list[tuple[str, list[str]]] = []
    for name in ("LLM_MODEL", "LLM_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    dummy_settings = Settings(llm_model="test-model", llm_api_key="test-key")
    monkeypatch.setattr(app_module.Settings, "from_env", classmethod(lambda cls: dummy_settings))

    def fake_answer_question(question: str, banks: list[str] | None = None) -> dict:
        calls.append((question, list(banks or [])))
        return REFUSAL_RESULT if "saham" in question else ANSWER

    monkeypatch.setattr(rag.pipeline, "answer_question", fake_answer_question)
    monkeypatch.setattr(rag.pipeline, "get_answerer", lambda *args, **kwargs: None)
    monkeypatch.setattr(rag.index_bundle, "ensure_index", lambda *args, **kwargs: None)
    app_module.load_answerer.clear()
    st.cache_resource.clear()

    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    return app, calls


def ask(app: AppTest, question: str) -> None:
    """Submit a question without tripping the three second throttle."""
    app.session_state["last_request"] = 0.0
    app.chat_input[0].set_value(question).run()


def test_layout_matches_the_specification(chat) -> None:
    app, calls = chat

    assert not app.exception
    assert [title.value for title in app.title] == ["Chatbot laporan bank IDX"]
    assert [button.label for button in app.sidebar.button] == [
        "Berapa laba bersih tahun 2024?",
        "Bagaimana tren rasio NPL?",
        "Apa risiko utama yang dilaporkan?",
        "Hapus percakapan",
    ]
    assert app.sidebar.multiselect[0].value == ["BBCA", "BBRI", "BMRI", "BBNI", "BRIS"]
    assert app.chat_input[0].placeholder == "Tanyakan sesuatu tentang laporan bank"
    assert calls == []


def test_the_empty_state_is_never_a_blank_page(chat) -> None:
    app, _ = chat

    shown = [block.value for block in app.markdown]
    assert any("Pilih contoh pertanyaan" in text for text in shown)
    assert next(caption.value for caption in app.caption) == (
        "Bukan nasihat keuangan. Jawaban bersumber dari laporan tahunan publik."
    )


def test_an_example_button_answers_and_lists_the_sources(chat) -> None:
    app, calls = chat

    app.sidebar.button[0].click().run()

    assert not app.exception
    assert calls == [("Berapa laba bersih tahun 2024?", ["BBCA", "BBRI", "BMRI", "BBNI", "BRIS"])]
    messages = app.session_state["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "Berapa laba bersih tahun 2024?"
    rendered = [block.value for block in app.chat_message[1].markdown]
    assert "Laba bersih naik [BBCA_2024, hlm. 647]." in rendered
    assert "**BBCA_2024**, hlm. PDF 647" in rendered
    assert any(caption.value == app_module.PDF_PAGE_NOTE for caption in app.caption)


def test_a_second_followup_keeps_the_resolved_subject(chat) -> None:
    app, calls = chat
    banks = ["BBCA", "BBRI", "BMRI", "BBNI", "BRIS"]

    ask(app, "Berapa laba bersih BCA 2024?")
    ask(app, "kalau 2023?")
    ask(app, "kalau 2024?")

    assert calls[1] == ("Berapa laba bersih BCA 2023?", banks)
    assert calls[2] == ("Berapa laba bersih BCA 2024?", banks)
    assert app.session_state["messages"][4]["content"] == "kalau 2024?"


def test_a_typed_question_uses_the_selected_banks(chat) -> None:
    app, calls = chat

    app.sidebar.multiselect[0].set_value(["BBRI", "BMRI"]).run()
    ask(app, "Bagaimana rasio NPL?")

    assert calls == [("Bagaimana rasio NPL?", ["BBRI", "BMRI"])]


def test_a_year_followup_reuses_the_previous_subject(chat) -> None:
    app, calls = chat

    ask(app, "Berapa laba bersih BCA 2024?")
    ask(app, "kalau 2023?")

    assert calls[0] == (
        "Berapa laba bersih BCA 2024?",
        ["BBCA", "BBRI", "BMRI", "BBNI", "BRIS"],
    )
    assert calls[1] == (
        "Berapa laba bersih BCA 2023?",
        ["BBCA", "BBRI", "BMRI", "BBNI", "BRIS"],
    )
    assert app.session_state["messages"][0]["content"] == "Berapa laba bersih BCA 2024?"
    assert app.session_state["messages"][2]["content"] == "kalau 2023?"


def test_the_chat_flow_does_not_depend_on_llm_environment_variables(
    chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = chat
    for name in ("LLM_MODEL", "LLM_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    ask(app, "Bagaimana rasio NPL?")

    assert not app.exception
    assert app.session_state["messages"][-1]["content"].startswith("Laba bersih naik")


def test_a_refusal_hides_the_sources(chat) -> None:
    app, _ = chat

    ask(app, "Berapa harga saham besok?")

    last = app.session_state["messages"][-1]
    assert last["role"] == "assistant"
    assert last["sources"] == []
    assert last["content"].startswith("Informasi itu tidak ada di dokumen yang tersedia.")


def test_a_second_question_inside_the_window_is_throttled(chat) -> None:
    app, calls = chat

    ask(app, "Bagaimana rasio NPL?")
    app.chat_input[0].set_value("Dan bagaimana laba?").run()

    assert [warning.value for warning in app.warning] == [
        "Terlalu cepat. Tunggu beberapa detik, lalu coba lagi."
    ]
    assert len(calls) == 1


def test_asking_without_any_bank_warns_and_does_not_call_the_pipeline(chat) -> None:
    app, calls = chat

    app.sidebar.multiselect[0].set_value([]).run()
    ask(app, "Bagaimana rasio NPL?")

    assert [warning.value for warning in app.warning] == ["Pilih minimal satu bank di sidebar."]
    assert calls == []


def test_clearing_the_conversation_empties_the_chat(chat) -> None:
    app, _ = chat
    ask(app, "Bagaimana rasio NPL?")
    assert app.session_state["messages"]

    app.sidebar.button[-1].click().run()

    assert app.session_state["messages"] == []


def test_a_busy_model_shows_the_friendly_message(chat, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = chat

    def unavailable(question: str, banks: list[str] | None = None) -> dict:
        raise LLMUnavailable("quota exhausted")

    monkeypatch.setattr(rag.pipeline, "answer_question", unavailable)
    ask(app, "Bagaimana rasio NPL?")

    assert [error.value for error in app.error] == [
        "Layanan AI sedang sibuk atau kuotanya habis. Coba lagi sebentar lagi."
    ]


def test_a_daily_cap_shows_its_own_message_without_touching_the_model(
    chat, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app, calls = chat

    def capped(question: str, banks: list[str] | None = None) -> dict:
        calls.append((question, list(banks or [])))
        raise DailyCapReached("daily request cap of 200 reached")

    monkeypatch.setattr(rag.pipeline, "answer_question", capped)
    with caplog.at_level(logging.WARNING):
        ask(app, "Bagaimana rasio NPL?")

    assert [error.value for error in app.error] == [
        "Kuota harian demo sudah habis, coba lagi besok."
    ]
    assert len(calls) == 1
    assert any("daily request cap" in record.getMessage() for record in caplog.records)


def test_a_daily_cap_stops_before_the_model_is_called() -> None:
    class CountingModel:
        def __init__(self) -> None:
            self.prompts = 0

        def generate(self, prompt: str) -> str:
            self.prompts += 1
            return "Laba naik [BBCA_2024, hlm. 112]."

    class OnePassage:
        def search(self, query: str, banks=None, **kwargs: object) -> list[RetrievedChunk]:
            return [
                RetrievedChunk(
                    chunk=Chunk(
                        chunk_id="BBCA_2024-p0112-c1",
                        doc_id="BBCA_2024",
                        bank="BBCA",
                        year=2024,
                        page=112,
                        text="Laba bersih naik.",
                        n_tokens=3,
                    ),
                    score=0.03,
                )
            ]

        def page_chunks(self, doc_id: str, page: int) -> list[Chunk]:
            return [
                result.chunk
                for result in self.search("")
                if result.chunk.doc_id == doc_id and result.chunk.page == page
            ]

    model = CountingModel()
    settings = Settings(daily_request_cap=1)
    answerer = Answerer(
        OnePassage(),  # type: ignore[arg-type]
        Generator(model, settings, today=lambda: date(2026, 1, 1)),
        settings,
    )

    answerer.answer("Berapa laba bersih?")
    with pytest.raises(DailyCapReached):
        answerer.answer("Berapa laba bersih lagi?")

    assert model.prompts == 1


def test_an_unexpected_error_is_logged_and_shown_as_a_friendly_message(
    chat, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app, _ = chat

    def boom(question: str, banks: list[str] | None = None) -> dict:
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(rag.pipeline, "answer_question", boom)
    with caplog.at_level(logging.ERROR):
        ask(app, "Bagaimana rasio NPL?")

    assert [error.value for error in app.error] == [
        "Layanan AI sedang sibuk atau kuotanya habis. Coba lagi sebentar lagi."
    ]
    assert any(record.exc_info for record in caplog.records)


def test_a_missing_index_shows_the_setup_message(chat, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = chat

    def missing(question: str, banks: list[str] | None = None) -> dict:
        raise FileNotFoundError("no index")

    monkeypatch.setattr(rag.pipeline, "answer_question", missing)
    ask(app, "Bagaimana rasio NPL?")

    assert [error.value for error in app.error] == [
        "Dokumen atau kunci API belum siap, jadi jawaban belum bisa dibuat."
    ]


def test_a_failed_index_download_shows_the_setup_message(
    chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = chat

    def unavailable(*args, **kwargs):
        raise app_module.IndexUnavailable("release asset unreachable")

    monkeypatch.setattr(rag.index_bundle, "ensure_index", unavailable)
    app_module.load_answerer.clear()
    ask(app, "Bagaimana rasio NPL?")

    assert [error.value for error in app.error] == [
        "Dokumen atau kunci API belum siap, jadi jawaban belum bisa dibuat."
    ]


def test_a_missing_api_key_is_reported_as_a_setup_problem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unconfigured = Settings(llm_model=None, llm_api_key=None)
    monkeypatch.setattr(app_module.Settings, "from_env", classmethod(lambda cls: unconfigured))
    app_module.load_answerer.clear()

    with pytest.raises(app_module.SetupError):
        app_module.load_answerer()
    app_module.load_answerer.clear()
