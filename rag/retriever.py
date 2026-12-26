"""Hybrid retrieval over the annual report index.

Dense search finds paraphrases, BM25 finds exact terms like "NPL" or "CAR", and
reciprocal rank fusion combines the two ranked lists without having to compare
cosine scores against BM25 scores.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from rag.config import BANK_ALIASES, BANKS, QUERY_EXPANSIONS, Settings
from rag.embeddings import Embedder
from rag.index_bundle import IndexUnavailable, manifest_problems
from rag.schemas import Chunk, RetrievedChunk

WORD_PATTERN = re.compile(r"\w+")
YEAR_PATTERN = re.compile(r"\b(20\d{2})\b")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, good enough for BM25 on Indonesian text."""
    return WORD_PATTERN.findall(text.casefold())


def expand_query(query: str, expansions: dict[str, str] | None = None) -> str:
    """Append domain vocabulary for vague terms, so dense search finds the right section."""
    table = QUERY_EXPANSIONS if expansions is None else expansions
    folded = query.casefold()
    extras = [
        terms for trigger, terms in table.items() if re.search(rf"\b{re.escape(trigger)}", folded)
    ]
    if not extras:
        return query
    return " ".join([query, *extras])


def strip_bank_mentions(query: str, banks: Sequence[str]) -> str:
    """Drop the names of the already-selected banks, which add nothing to a filtered search."""
    cleaned = query
    for bank in banks:
        for alias in sorted(BANK_ALIASES.get(bank, ()), key=len, reverse=True):
            cleaned = re.sub(rf"\b{re.escape(alias)}\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = " ".join(cleaned.split())
    return cleaned or query


def mentioned_years(query: str, available: set[int]) -> set[int]:
    """Years the question names that the selected banks actually publish.

    Asking about 2023 while the index also holds 2024 invites an answer with the wrong
    year's figures, so a named year narrows the candidate pool.
    """
    return {int(year) for year in YEAR_PATTERN.findall(query) if int(year) in available}


def named_banks(query: str, banks: Sequence[str]) -> set[str]:
    """Selected banks the question names by alias."""
    folded = query.casefold()
    return {
        bank
        for bank in banks
        if any(
            re.search(rf"\b{re.escape(alias)}\b", folded) for alias in BANK_ALIASES.get(bank, ())
        )
    }


def interleave_by_bank(
    picked: list[tuple[str, float]],
    bank_of: dict[str, str],
    banks: Sequence[str],
    limit: int,
) -> list[tuple[str, float]]:
    """Round-robin the ranked hits across banks, so no single bank fills the context."""
    buckets: dict[str, list[tuple[str, float]]] = {bank: [] for bank in banks}
    for item in picked:
        bank = bank_of.get(item[0])
        if bank in buckets:
            buckets[bank].append(item)

    merged: list[tuple[str, float]] = []
    while len(merged) < limit:
        progressed = False
        for bank in banks:
            if len(merged) >= limit:
                break
            if buckets[bank]:
                merged.append(buckets[bank].pop(0))
                progressed = True
        if not progressed:
            break
    return merged


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge ranked id lists by rank position, not by raw score."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class Retriever:
    """Loads the index once, then answers queries against selected banks."""

    def __init__(
        self,
        chunks: list[Chunk],
        indexes: dict[str, faiss.Index],
        embedder: Embedder,
        settings: Settings,
    ) -> None:
        self.chunks = chunks
        self.indexes = indexes
        self.embedder = embedder
        self.settings = settings

        self._by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self._bank_by_id = {chunk.chunk_id: chunk.bank for chunk in chunks}
        self._page_chunks: dict[tuple[str, int], list[Chunk]] = {}
        for chunk in chunks:
            self._page_chunks.setdefault((chunk.doc_id, chunk.page), []).append(chunk)
        self._positions: dict[str, list[int]] = {}
        self._years: dict[str, set[int]] = {}
        for position, chunk in enumerate(chunks):
            self._positions.setdefault(chunk.bank, []).append(position)
            self._years.setdefault(chunk.bank, set()).add(chunk.year)
        self._chunk_years = np.asarray([chunk.year for chunk in chunks], dtype=np.int32)
        self._positions_array = {
            bank: np.asarray(positions, dtype=np.int64)
            for bank, positions in self._positions.items()
        }

        self._bm25: dict[str, BM25Okapi] = {}
        for bank, positions in self._positions.items():
            corpus = [tokenize(chunks[position].text) for position in positions]
            if corpus:
                self._bm25[bank] = BM25Okapi(corpus)

    @property
    def available_banks(self) -> list[str]:
        return [bank for bank in BANKS if bank in self.indexes]

    def page_chunks(self, doc_id: str, page: int) -> list[Chunk]:
        """Every chunk of one page, in index order, so context can add siblings."""
        return list(self._page_chunks.get((doc_id, page), []))

    @classmethod
    def from_index(
        cls, index_dir: Path, settings: Settings, embedder: Embedder | None = None
    ) -> Retriever:
        chunks_path = index_dir / "chunks.jsonl"
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"No index found at {chunks_path}. Run python -m rag.ingest first."
            )
        problems = manifest_problems(index_dir, settings)
        if problems:
            raise IndexUnavailable("Index is incompatible with this code: " + "; ".join(problems))

        chunks = [
            Chunk.from_dict(json.loads(line))
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        indexes: dict[str, faiss.Index] = {}
        for bank in BANKS:
            path = index_dir / "faiss" / f"{bank}.faiss"
            if path.exists():
                indexes[bank] = faiss.read_index(str(path))
        if not indexes:
            raise FileNotFoundError(f"No FAISS index files found in {index_dir / 'faiss'}")

        return cls(chunks, indexes, embedder or Embedder(), settings)

    def search(
        self,
        query: str,
        banks: list[str] | None = None,
        top_k: int | None = None,
        method: str | None = None,
    ) -> list[RetrievedChunk]:
        query = query.strip()
        if not query:
            return []

        selected = self._selected_banks(banks)
        if not selected:
            return []

        limit = top_k or self.settings.top_k
        mode = method or self.settings.retrieval_method
        candidates = max(limit * 10, 60)

        # A bank name is noise only when the filter has already narrowed the search to it.
        redundant = selected if len(selected) < len(self.available_banks) else []
        expanded = expand_query(strip_bank_mentions(query, redundant))
        years = mentioned_years(query, set().union(*(self._years[bank] for bank in selected)))
        dense = (
            self._dense(expanded, selected, candidates, years)
            if mode in {"hybrid", "vector"}
            else []
        )
        if mode == "vector":
            picked = dense
        elif mode == "bm25":
            picked = self._sparse(expanded, selected, candidates, years)
        else:
            sparse = self._sparse(expanded, selected, candidates, years)
            if not dense:
                picked = sparse
            else:
                picked = reciprocal_rank_fusion(
                    [[chunk_id for chunk_id, _ in dense], [chunk_id for chunk_id, _ in sparse]],
                    self.settings.rrf_k,
                )

        if len(selected) > 1 and not named_banks(query, selected):
            picked = interleave_by_bank(picked, self._bank_by_id, selected, limit)
        else:
            picked = picked[:limit]

        return [
            RetrievedChunk(chunk=self._by_id[chunk_id], score=score)
            for chunk_id, score in picked
            if chunk_id in self._by_id
        ]

    def _selected_banks(self, banks: list[str] | None) -> list[str]:
        if not banks:
            return self.available_banks
        unknown = [bank for bank in banks if bank not in BANKS]
        if unknown:
            raise ValueError(f"Unknown bank(s): {', '.join(unknown)}")
        return [bank for bank in banks if bank in self.indexes]

    def _rank(
        self, scores: np.ndarray, positions: np.ndarray, years: set[int], k: int
    ) -> list[tuple[str, float]]:
        """Rank scored positions, keep only a named year, then cut at k.

        The year filter runs before the cut so a question about 2023 is not crowded
        out by 2024 passages that merely scored higher. If no passage of the named
        year scored at all, the unfiltered ranking is used instead of nothing.
        """
        if scores.size == 0:
            return []
        if years:
            in_year = np.isin(self._chunk_years[positions], list(years))
            if in_year.any():
                scores = scores[in_year]
                positions = positions[in_year]
        order = np.lexsort((positions, -scores))[:k]
        return [
            (self.chunks[int(positions[index])].chunk_id, float(scores[index])) for index in order
        ]

    def _dense(
        self, query: str, banks: list[str], k: int, years: set[int]
    ) -> list[tuple[str, float]]:
        vector = self.embedder.embed_query(query).reshape(1, -1).astype(np.float32)
        score_parts: list[np.ndarray] = []
        position_parts: list[np.ndarray] = []
        for bank in banks:
            index = self.indexes[bank]
            # When a year is named the whole bank is scanned, so the year filter can
            # run over every scored passage instead of just the global top k.
            count = index.ntotal if years else min(k, index.ntotal)
            if count == 0:
                continue
            scores, local_ids = index.search(vector, count)
            local = local_ids[0]
            found = local >= 0
            if not found.any():
                continue
            score_parts.append(scores[0][found])
            position_parts.append(self._positions_array[bank][local[found]])
        if not score_parts:
            return []
        return self._rank(np.concatenate(score_parts), np.concatenate(position_parts), years, k)

    def _sparse(
        self, query: str, banks: list[str], k: int, years: set[int]
    ) -> list[tuple[str, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        score_parts: list[np.ndarray] = []
        position_parts: list[np.ndarray] = []
        for bank in banks:
            bm25 = self._bm25.get(bank)
            if bm25 is None:
                continue
            scores = np.asarray(bm25.get_scores(tokens), dtype=np.float64)
            found = scores > 0
            if not found.any():
                continue
            score_parts.append(scores[found])
            position_parts.append(self._positions_array[bank][found])
        if not score_parts:
            return []
        return self._rank(np.concatenate(score_parts), np.concatenate(position_parts), years, k)


def main(argv: list[str] | None = None) -> int:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="Query the annual report index.")
    parser.add_argument("query", help="question in Indonesian")
    parser.add_argument(
        "--banks", nargs="+", default=None, help="subset of BBCA BBRI BMRI BBNI BRIS"
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--method", choices=["hybrid", "vector", "bm25"], default=None)
    parser.add_argument("--index-dir", type=Path, default=settings.index_dir)
    args = parser.parse_args(argv)

    retriever = Retriever.from_index(args.index_dir, settings)
    try:
        results = retriever.search(args.query, args.banks, args.top_k, args.method)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    if not results:
        print("No matching chunks.")
        return 0

    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        preview = " ".join(chunk.text.split())[:180]
        print(f"{rank}. [{chunk.doc_id}, hlm. {chunk.page}] score={result.score:.4f}")
        print(f"   {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
