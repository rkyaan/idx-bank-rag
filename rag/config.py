"""Configuration for the IDX bank report RAG pipeline.

Values are read from environment variables first, then from Streamlit secrets when
the app runs on Streamlit Community Cloud. Nothing secret is ever logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "index"

load_dotenv(PROJECT_ROOT / ".env", override=False)

BANKS: tuple[str, ...] = ("BBCA", "BBRI", "BMRI", "BBNI", "BRIS")

BANK_NAMES: dict[str, str] = {
    "BBCA": "PT Bank Central Asia Tbk",
    "BBRI": "PT Bank Rakyat Indonesia (Persero) Tbk",
    "BMRI": "PT Bank Mandiri (Persero) Tbk",
    "BBNI": "PT Bank Negara Indonesia (Persero) Tbk",
    "BRIS": "PT Bank Syariah Indonesia Tbk",
}

# How people actually name the banks in a question. When a bank is already fixed by
# the filter, repeating its name in the query only pulls lexical matches away from
# the passage that holds the answer, so these are removed before searching.
BANK_ALIASES: dict[str, tuple[str, ...]] = {
    "BBCA": ("bbca", "bca", "bank central asia", "bank bca"),
    "BBRI": ("bbri", "bri", "bank rakyat indonesia", "bank bri"),
    "BMRI": ("bmri", "mandiri", "bank mandiri"),
    "BBNI": ("bbni", "bni", "bank negara indonesia", "bank bni"),
    "BRIS": ("bris", "bsi", "bank syariah indonesia", "bank bsi"),
}

EMBED_MODEL = "intfloat/multilingual-e5-small"
EMBED_DIM = 384
EMBED_MAX_TOKENS = 512

RETRIEVAL_METHODS: tuple[str, ...] = ("hybrid", "vector", "bm25")

# The index is too large for git and too slow to rebuild on a hosted machine, so it
# ships as a release asset and the app downloads it on first start.
INDEX_BUNDLE_NAME = "idx-bank-rag-index.tar.gz"
INDEX_BUNDLE_URL = (
    "https://github.com/rkyaan/idx-bank-rag/releases/download/index-v1/" + INDEX_BUNDLE_NAME
)
INDEX_BUNDLE_SHA256 = "36d4a748ae928ab9fa5aefda0abd5f14ffa1f148ed991c0ce2d7048615c487c5"

# Vague questions undersell themselves to the embedding model: "risiko utama" is a
# short, generic query, while the answer lives in a section full of specific terms.
# Appending that vocabulary widens both the dense and the keyword search. Keys are
# matched as word prefixes against the case-folded question.
QUERY_EXPANSIONS: dict[str, str] = {
    "risiko": (
        "manajemen risiko risiko kredit risiko pasar risiko likuiditas risiko operasional "
        "profil risiko penilaian risiko identifikasi risiko mitigasi risiko"
    ),
}


def _lookup(key: str) -> str | None:
    """Return a config value from the environment, then Streamlit secrets."""
    value = os.getenv(key)
    if value:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(key)
    except Exception:
        return None
    if value in (None, ""):
        return None
    return str(value)


def _as_int(key: str, default: int) -> int:
    raw = _lookup(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer, got {raw!r}") from exc


def _as_float(key: str, default: float) -> float:
    raw = _lookup(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be a number, got {raw!r}") from exc


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings."""

    llm_model: str | None = None
    llm_api_key: str | None = None
    data_dir: Path = DEFAULT_DATA_DIR
    index_dir: Path = DEFAULT_INDEX_DIR
    index_bundle_url: str = INDEX_BUNDLE_URL
    index_bundle_sha256: str = INDEX_BUNDLE_SHA256
    embed_model: str = EMBED_MODEL
    embed_dim: int = EMBED_DIM
    chunk_min_tokens: int = 400
    chunk_max_tokens: int = 450
    chunk_overlap_ratio: float = 0.12
    min_indexable_tokens: int = 30
    top_k: int = 6
    rrf_k: int = 60
    retrieval_method: str = "hybrid"
    session_cooldown_seconds: float = 3.0
    daily_request_cap: int = 200
    cache_size: int = 128
    llm_temperature: float = 0.0
    llm_max_output_tokens: int = 700
    llm_timeout_seconds: float = 45.0
    llm_retry_attempts: int = 1
    llm_retry_backoff_seconds: float = 1.0
    max_context_chars: int = 20000
    context_chunk_budget: int = 12
    index_version: int = 1
    min_relevance_score: float = 0.0

    def __post_init__(self) -> None:
        if self.chunk_min_tokens < 1:
            raise ValueError("CHUNK_MIN_TOKENS must be positive")
        if self.chunk_max_tokens > EMBED_MAX_TOKENS:
            raise ValueError(f"CHUNK_MAX_TOKENS must be <= {EMBED_MAX_TOKENS} for {EMBED_MODEL}")
        if self.chunk_min_tokens > self.chunk_max_tokens:
            raise ValueError("CHUNK_MIN_TOKENS must be <= CHUNK_MAX_TOKENS")
        if not 0.0 <= self.chunk_overlap_ratio < 0.5:
            raise ValueError("CHUNK_OVERLAP_RATIO must be in [0, 0.5)")
        if self.top_k < 1:
            raise ValueError("TOP_K must be positive")
        if self.retrieval_method not in RETRIEVAL_METHODS:
            raise ValueError(
                f"RETRIEVAL_METHOD must be one of {RETRIEVAL_METHODS}, "
                f"got {self.retrieval_method!r}"
            )
        if self.daily_request_cap < 0:
            raise ValueError("DAILY_REQUEST_CAP must be >= 0")
        if self.min_indexable_tokens < 0:
            raise ValueError("MIN_INDEXABLE_TOKENS must be >= 0")
        if not 0.0 <= self.llm_temperature <= 2.0:
            raise ValueError("LLM_TEMPERATURE must be in [0, 2]")
        if self.llm_max_output_tokens < 1:
            raise ValueError("LLM_MAX_OUTPUT_TOKENS must be positive")
        if self.llm_timeout_seconds <= 0:
            raise ValueError("LLM_TIMEOUT_SECONDS must be positive")
        if self.llm_retry_attempts < 0:
            raise ValueError("LLM_RETRY_ATTEMPTS must be >= 0")
        if self.llm_retry_backoff_seconds < 0:
            raise ValueError("LLM_RETRY_BACKOFF_SECONDS must be >= 0")
        if self.max_context_chars < 1:
            raise ValueError("MAX_CONTEXT_CHARS must be positive")
        if self.context_chunk_budget < 1:
            raise ValueError("CONTEXT_CHUNK_BUDGET must be positive")
        if self.index_version < 1:
            raise ValueError("INDEX_VERSION must be positive")
        if self.min_relevance_score < 0:
            raise ValueError("MIN_RELEVANCE_SCORE must be >= 0")

    @property
    def llm_configured(self) -> bool:
        """True when both the API key and the model ID are present."""
        return bool(self.llm_api_key and self.llm_model)

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from the environment and Streamlit secrets."""
        return cls(
            llm_model=_lookup("LLM_MODEL"),
            llm_api_key=_lookup("LLM_API_KEY") or _lookup("GEMINI_API_KEY"),
            index_bundle_url=_lookup("INDEX_BUNDLE_URL") or INDEX_BUNDLE_URL,
            index_bundle_sha256=_lookup("INDEX_BUNDLE_SHA256") or INDEX_BUNDLE_SHA256,
            chunk_min_tokens=_as_int("CHUNK_MIN_TOKENS", 400),
            chunk_max_tokens=_as_int("CHUNK_MAX_TOKENS", 450),
            chunk_overlap_ratio=_as_float("CHUNK_OVERLAP_RATIO", 0.12),
            min_indexable_tokens=_as_int("MIN_INDEXABLE_TOKENS", 30),
            top_k=_as_int("TOP_K", 6),
            rrf_k=_as_int("RRF_K", 60),
            retrieval_method=_lookup("RETRIEVAL_METHOD") or "hybrid",
            session_cooldown_seconds=_as_float("SESSION_COOLDOWN_SECONDS", 3.0),
            daily_request_cap=_as_int("DAILY_REQUEST_CAP", 200),
            cache_size=_as_int("CACHE_SIZE", 128),
            llm_temperature=_as_float("LLM_TEMPERATURE", 0.0),
            llm_max_output_tokens=_as_int("LLM_MAX_OUTPUT_TOKENS", 700),
            llm_timeout_seconds=_as_float("LLM_TIMEOUT_SECONDS", 45.0),
            llm_retry_attempts=_as_int("LLM_RETRY_ATTEMPTS", 1),
            llm_retry_backoff_seconds=_as_float("LLM_RETRY_BACKOFF_SECONDS", 1.0),
            max_context_chars=_as_int("MAX_CONTEXT_CHARS", 20000),
            context_chunk_budget=_as_int("CONTEXT_CHUNK_BUDGET", 12),
            index_version=_as_int("INDEX_VERSION", 1),
            min_relevance_score=_as_float("MIN_RELEVANCE_SCORE", 0.0),
        )


def chunking_signature(settings: Settings) -> dict[str, float | int]:
    """The chunking parameters an index must have been built with."""
    return {
        "min_tokens": settings.chunk_min_tokens,
        "max_tokens": settings.chunk_max_tokens,
        "overlap_ratio": settings.chunk_overlap_ratio,
    }
