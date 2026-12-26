"""Tests for dense search, BM25, and reciprocal rank fusion."""

from __future__ import annotations

import faiss
import numpy as np
import pytest

from rag.config import BANKS, Settings
from rag.retriever import (
    Retriever,
    expand_query,
    mentioned_years,
    named_banks,
    reciprocal_rank_fusion,
    strip_bank_mentions,
    tokenize,
)
from rag.schemas import Chunk


class FixedEmbedder:
    """Returns the same vector for every query, so tests stay offline."""

    def __init__(self, vector: list[float]) -> None:
        self.vector = np.asarray(vector, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.vector


class ExplodingEmbedder:
    def embed_query(self, text: str) -> np.ndarray:
        raise AssertionError("BM25-only search must not call the embedding model")


class RecordingEmbedder:
    """Keeps the text it was asked to embed, so tests can inspect the query."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_query(self, text: str) -> np.ndarray:
        self.texts.append(text)
        return np.asarray([1.0, 0.0], dtype=np.float32)


def make_chunk(chunk_id: str, bank: str, text: str, page: int = 1, year: int = 2024) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"{bank}_{year}",
        bank=bank,
        year=year,
        page=page,
        text=text,
        n_tokens=len(text.split()),
    )


def make_retriever(
    chunks: list[Chunk],
    vectors: list[list[float]],
    embedder,
    settings: Settings | None = None,
) -> Retriever:
    positions: dict[str, list[int]] = {}
    for position, chunk in enumerate(chunks):
        positions.setdefault(chunk.bank, []).append(position)

    indexes = {}
    for bank, owned in positions.items():
        matrix = np.asarray([vectors[position] for position in owned], dtype=np.float32)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        indexes[bank] = index

    return Retriever(chunks, indexes, embedder, settings or Settings())


def test_tokenize_lowercases_and_splits_words() -> None:
    assert tokenize("Rasio NPL turun 0,5% pada 2024.") == [
        "rasio",
        "npl",
        "turun",
        "0",
        "5",
        "pada",
        "2024",
    ]


def test_rrf_rewards_documents_found_by_both_methods() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert [chunk_id for chunk_id, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] > fused[1][1]


def test_rrf_is_deterministic_on_ties() -> None:
    first = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60)
    second = reciprocal_rank_fusion([["b", "a"], ["a", "b"]], k=60)
    assert first == second


def test_vector_search_returns_the_closest_chunk() -> None:
    chunks = [
        make_chunk("c-near", "BBCA", "laba bersih"),
        make_chunk("c-far", "BBCA", "kredit bermasalah"),
    ]
    retriever = make_retriever(chunks, [[1.0, 0.0], [0.0, 1.0]], FixedEmbedder([1.0, 0.0]))
    results = retriever.search("laba", method="vector", top_k=2)
    assert [result.chunk.chunk_id for result in results] == ["c-near", "c-far"]


def test_bank_filter_excludes_other_banks() -> None:
    chunks = [
        make_chunk("bca-1", "BBCA", "laba bersih bank central asia"),
        make_chunk("bri-1", "BBRI", "laba bersih bank rakyat indonesia"),
    ]
    retriever = make_retriever(chunks, [[1.0, 0.0], [1.0, 0.0]], FixedEmbedder([1.0, 0.0]))
    results = retriever.search("laba", banks=["BBRI"], top_k=5)
    assert [result.chunk.bank for result in results] == ["BBRI"]


def test_unknown_bank_is_rejected() -> None:
    retriever = make_retriever(
        [make_chunk("a", "BBCA", "teks")], [[1.0, 0.0]], FixedEmbedder([1.0, 0.0])
    )
    with pytest.raises(ValueError, match="Unknown bank"):
        retriever.search("teks", banks=["XXXX"])


def test_hybrid_keeps_a_chunk_only_bm25_finds() -> None:
    chunks = [
        make_chunk("dense-hit", "BBCA", "pendapatan bunga bersih tumbuh"),
        make_chunk("filler-a", "BBCA", "biaya operasional naik"),
        make_chunk("filler-b", "BBCA", "kredit bermasalah menurun"),
        make_chunk("sparse-hit", "BBCA", "rasio npl membaik menjadi 1,8 persen"),
    ]
    vectors = [[1.0, 0.0], [0.5, 0.5], [0.5, 0.5], [0.0, 1.0]]
    retriever = make_retriever(chunks, vectors, FixedEmbedder([1.0, 0.0]))

    sparse = retriever.search("npl", method="bm25", top_k=1)
    assert [result.chunk.chunk_id for result in sparse] == ["sparse-hit"]

    hybrid = retriever.search("npl", top_k=2)
    assert {result.chunk.chunk_id for result in hybrid} == {"dense-hit", "sparse-hit"}


def test_bm25_method_never_touches_the_embedding_model() -> None:
    chunks = [
        make_chunk("a", "BBCA", "rasio npl membaik"),
        make_chunk("b", "BBCA", "pendapatan bunga bersih tumbuh"),
        make_chunk("c", "BBCA", "biaya operasional naik"),
        make_chunk("d", "BBCA", "kredit bermasalah menurun"),
    ]
    retriever = make_retriever(chunks, [[1.0, 0.0]] * 4, ExplodingEmbedder())
    results = retriever.search("npl", method="bm25")
    assert [result.chunk.chunk_id for result in results] == ["a"]


def test_top_k_is_respected() -> None:
    chunks = [make_chunk(f"c{i}", "BBCA", f"teks nomor {i}") for i in range(10)]
    vectors = [[1.0, float(i)] for i in range(10)]
    retriever = make_retriever(chunks, vectors, FixedEmbedder([1.0, 0.0]))
    assert len(retriever.search("teks", top_k=3)) == 3


def test_empty_query_returns_nothing() -> None:
    retriever = make_retriever(
        [make_chunk("a", "BBCA", "teks")], [[1.0, 0.0]], FixedEmbedder([1.0, 0.0])
    )
    assert retriever.search("   ") == []


def test_available_banks_lists_only_loaded_indexes() -> None:
    chunks = [make_chunk("a", "BBCA", "teks"), make_chunk("b", "BRIS", "teks")]
    retriever = make_retriever(chunks, [[1.0, 0.0], [1.0, 0.0]], FixedEmbedder([1.0, 0.0]))
    assert retriever.available_banks == ["BBCA", "BRIS"]


def test_expansion_appends_domain_terms_for_a_vague_question() -> None:
    expanded = expand_query("Apa risiko utama yang dilaporkan?")

    assert expanded.startswith("Apa risiko utama yang dilaporkan?")
    assert "risiko kredit" in expanded
    assert "profil risiko" in expanded


def test_expansion_leaves_a_specific_question_untouched() -> None:
    assert expand_query("Berapa laba bersih tahun 2024?") == "Berapa laba bersih tahun 2024?"


def test_expansion_ignores_terms_inside_a_longer_word() -> None:
    assert (
        expand_query("Bagaimana bank mengelola berisiko?") == "Bagaimana bank mengelola berisiko?"
    )


def test_expansion_keeps_duplicate_terms_out_of_the_query() -> None:
    table = {"risiko": "risiko kredit"}
    assert expand_query("risiko", table) == "risiko risiko kredit"


def test_strip_bank_mentions_removes_the_selected_bank_name() -> None:
    assert strip_bank_mentions("Berapa laba bersih BCA tahun 2024?", ["BBCA"]) == (
        "Berapa laba bersih tahun 2024?"
    )
    assert strip_bank_mentions("laba bersih Bank Mandiri", ["BMRI"]) == "laba bersih"


def test_strip_bank_mentions_keeps_the_name_of_an_unselected_bank() -> None:
    assert strip_bank_mentions("laba bersih BCA dan BRI", ["BBCA"]) == "laba bersih dan BRI"


def test_strip_bank_mentions_ignores_matches_inside_a_longer_word() -> None:
    assert strip_bank_mentions("kegiatan briskuit", ["BRIS"]) == "kegiatan briskuit"


def test_strip_bank_mentions_falls_back_to_the_original_query() -> None:
    assert strip_bank_mentions("BCA", ["BBCA"]) == "BCA"


def test_search_drops_the_bank_name_when_the_filter_narrows_to_it() -> None:
    chunks = [
        make_chunk("a", "BBCA", "laba bersih bca"),
        make_chunk("b", "BBRI", "laba bersih bri"),
    ]
    embedder = RecordingEmbedder()
    retriever = make_retriever(chunks, [[1.0, 0.0]] * 2, embedder)
    retriever.search("Berapa laba bersih BCA tahun 2024?", ["BBCA"], top_k=2)

    assert embedder.texts == ["Berapa laba bersih tahun 2024?"]


def test_search_keeps_the_bank_name_when_every_bank_is_searched() -> None:
    chunks = [
        make_chunk("a", "BBCA", "laba bersih bca"),
        make_chunk("b", "BBRI", "laba bersih bri"),
    ]
    embedder = RecordingEmbedder()
    retriever = make_retriever(chunks, [[1.0, 0.0]] * 2, embedder)
    retriever.search("Bagaimana laba bersih BCA?", top_k=2)

    assert embedder.texts == ["Bagaimana laba bersih BCA?"]


def test_mentioned_years_only_keeps_years_the_index_holds() -> None:
    assert mentioned_years("Berapa laba tahun 2023?", {2023, 2024}) == {2023}
    assert mentioned_years("laba 2023 dan 2024", {2023, 2024}) == {2023, 2024}
    assert mentioned_years("laba tahun 2025", {2023, 2024}) == set()
    assert mentioned_years("bagaimana laba?", {2023, 2024}) == set()


def test_search_prefers_the_year_named_in_the_question() -> None:
    chunks = [
        make_chunk("old", "BBCA", "laba bersih 2023", page=1, year=2023),
        make_chunk("new", "BBCA", "laba bersih 2024", page=1, year=2024),
    ]
    retriever = make_retriever(chunks, [[1.0, 0.0], [1.0, 0.0]], FixedEmbedder([1.0, 0.0]))

    results = retriever.search("Berapa laba tahun 2023?", ["BBCA"], top_k=2)

    assert {result.chunk.year for result in results} == {2023}


def test_search_keeps_every_year_when_the_question_names_none() -> None:
    chunks = [
        make_chunk("old", "BBCA", "laba bersih 2023", page=1, year=2023),
        make_chunk("new", "BBCA", "laba bersih 2024", page=2, year=2024),
    ]
    retriever = make_retriever(chunks, [[1.0, 0.0], [1.0, 0.0]], FixedEmbedder([1.0, 0.0]))

    results = retriever.search("Bagaimana laba bersih?", ["BBCA"], top_k=2)

    assert {result.chunk.year for result in results} == {2023, 2024}


def test_search_falls_back_when_the_named_year_has_no_passages() -> None:
    chunks = [make_chunk("only", "BBCA", "laba bersih", page=1, year=2024)]
    retriever = make_retriever(chunks, [[1.0, 0.0]], FixedEmbedder([1.0, 0.0]))

    results = retriever.search("Berapa laba tahun 2025?", ["BBCA"], top_k=2)

    assert [result.chunk.chunk_id for result in results] == ["only"]


def test_named_year_is_filtered_before_the_results_are_cut() -> None:
    old = [
        make_chunk(f"old-{index}", "BBCA", f"laba bersih {index}", year=2023) for index in range(4)
    ]
    new = [
        make_chunk(f"new-{index}", "BBCA", f"laba bersih {index}", year=2024) for index in range(40)
    ]
    chunks = old + new
    vectors = [[0.5, 0.0]] * len(old) + [[1.0, 0.0]] * len(new)
    retriever = make_retriever(chunks, vectors, FixedEmbedder([1.0, 0.0]))

    results = retriever.search("Berapa laba bersih tahun 2023?", ["BBCA"], top_k=6)

    assert [result.chunk.year for result in results] == [2023] * 4
    assert {result.chunk.chunk_id for result in results} == {chunk.chunk_id for chunk in old}


def test_a_chunk_ranked_46th_inside_the_named_year_enters_the_candidates() -> None:
    old = [make_chunk(f"old-{index:02d}", "BBCA", "laba bersih", year=2023) for index in range(46)]
    new = [make_chunk(f"new-{index:03d}", "BBCA", "laba bersih", year=2024) for index in range(300)]
    chunks = old + new
    # Every 2024 passage outscores every 2023 passage, so the last 2023 passage ranks
    # 46th within its year and 346th overall. Only a named-year scan of the bank reaches
    # it, and the candidate pool (top_k * 10) is wide enough to keep it for top_k=46.
    vectors = [[0.9 - index * 0.01, 0.0] for index in range(len(old))] + [[1.0, 0.0]] * len(new)
    retriever = make_retriever(chunks, vectors, FixedEmbedder([1.0, 0.0]))

    results = retriever.search("Berapa laba bersih tahun 2023?", ["BBCA"], top_k=46)

    ids = [result.chunk.chunk_id for result in results]
    assert "old-45" in ids
    assert {result.chunk.year for result in results} == {2023}


def test_named_year_never_returns_another_year_unless_the_fallback_triggers() -> None:
    chunks = [
        make_chunk("no-terms-2023", "BBCA", "alpha beta", year=2023),
        make_chunk("laba-2024", "BBCA", "laba bersih", year=2024),
    ] + [make_chunk(f"filler-{index}", "BBCA", f"catatan {index}", year=2024) for index in range(5)]
    retriever = make_retriever(chunks, [[1.0, 0.0]] * len(chunks), FixedEmbedder([1.0, 0.0]))

    results = retriever.search("Berapa laba bersih tahun 2023?", ["BBCA"], top_k=2, method="bm25")

    assert [result.chunk.year for result in results] == [2024]


def _multi_bank_retriever() -> Retriever:
    """Five banks, with every BBRI passage outscoring every other bank's passage."""
    chunks = []
    vectors = []
    for bank in ("BBCA", "BBRI", "BMRI", "BBNI", "BRIS"):
        for index in range(3):
            chunks.append(make_chunk(f"{bank}-{index}", bank, "laba bersih", page=index + 1))
            vectors.append([1.0 if bank == "BBRI" else 0.4, 0.0])
    return make_retriever(chunks, vectors, FixedEmbedder([1.0, 0.0]))


def test_unnamed_multi_bank_query_interleaves_the_selected_banks() -> None:
    retriever = _multi_bank_retriever()

    results = retriever.search("Berapa laba bersih tahun 2024?", top_k=6)

    assert [result.chunk.bank for result in results[:5]] == [
        "BBCA",
        "BBRI",
        "BMRI",
        "BBNI",
        "BRIS",
    ]
    assert {result.chunk.bank for result in results} == {"BBCA", "BBRI", "BMRI", "BBNI", "BRIS"}


def test_a_named_bank_query_is_not_rebalanced() -> None:
    retriever = _multi_bank_retriever()

    results = retriever.search("Bagaimana laba Bank Mandiri tahun 2024?", top_k=6)

    assert "BMRI" not in {result.chunk.bank for result in results}
    assert [result.chunk.bank for result in results[:3]] == ["BBRI", "BBRI", "BBRI"]


def test_ticker_codes_are_recognized_as_bank_mentions() -> None:
    assert named_banks("Bandingkan laba BBCA dan BBRI tahun 2024?", BANKS) == {"BBCA", "BBRI"}
    assert named_banks("Berapa total aset BMRI dan BBNI tahun 2024?", BANKS) == {
        "BMRI",
        "BBNI",
    }
    assert named_banks("Bagaimana NPL BRIS?", BANKS) == {"BRIS"}


def test_a_ticker_named_multi_bank_query_is_not_rebalanced() -> None:
    retriever = _multi_bank_retriever()

    results = retriever.search("Bandingkan laba BBCA dan BBRI tahun 2024?", top_k=6)

    assert {result.chunk.bank for result in results} == {"BBCA", "BBRI"}
    assert [result.chunk.bank for result in results[:3]] == ["BBRI", "BBRI", "BBRI"]


def test_single_bank_selection_is_not_rebalanced() -> None:
    retriever = _multi_bank_retriever()

    results = retriever.search("Berapa laba bersih tahun 2024?", banks=["BBRI"], top_k=6)

    assert [result.chunk.bank for result in results] == ["BBRI", "BBRI", "BBRI"]


def test_dense_search_uses_the_expanded_query() -> None:
    chunks = [make_chunk(f"c{i}", "BBCA", f"kalimat {i} biasa") for i in range(4)]
    embedder = RecordingEmbedder()
    retriever = make_retriever(chunks, [[1.0, 0.0]] * 4, embedder)
    retriever.search("Apa risiko utama?", top_k=2)

    assert len(embedder.texts) == 1
    assert embedder.texts[0].startswith("Apa risiko utama?")
    assert "profil risiko" in embedder.texts[0]
