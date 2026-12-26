"""Rewrites short follow-up questions so retrieval keeps the earlier subject.

A chat question such as "kalau 2023?" carries no bank and no topic on its own. This
module joins it to the previous user question before retrieval, without calling the
model and without changing the message shown in the conversation.
"""

from __future__ import annotations

import re

from rag.config import BANK_ALIASES

YEAR_PATTERN = re.compile(r"\b(20\d{2})\b")
BARE_YEAR_PATTERN = re.compile(r"^\s*(?:tahun\s+)?20\d{2}\s*[?.!]*\s*$", re.IGNORECASE)
FOLLOWUP_PREFIXES = ("bagaimana dengan", "kalau", "tahun", "untuk", "yang")
MAX_FOLLOWUP_TOKENS = 8
TRAILING_PUNCTUATION = " \t.,;:?!"
SHARIA_BANK_PATTERN = re.compile(r"\b(?:bris|bsi|syariah)\b", re.IGNORECASE)
PROFIT_TOPIC_PATTERN = re.compile(r"^(?:laba|laba bersih)\b", re.IGNORECASE)
MONTH_QUALIFIER_PATTERN = re.compile(r"\b(?:pada|per|di)\s+(?:bulan\s+)?desember\b", re.IGNORECASE)
TOPIC_REPLACEMENTS = {"laba": "laba bersih", "aset": "total aset", "dpk": "dana pihak ketiga"}
METRIC_PHRASES = (
    "rasio kecukupan modal",
    "pendapatan bunga bersih",
    "dana pihak ketiga",
    "simpanan nasabah",
    "non performing loan",
    "non performing financing",
    "total loan at risk",
    "loan at risk",
    "total aset",
    "total kredit",
    "laba bersih",
    "rasio car",
    "rasio npl",
    "rasio npf",
    "rasio bopo",
    "liabilitas",
    "pendapatan",
    "ekuitas",
    "kredit",
    "modal",
    "risiko",
    "laba",
    "aset",
    "dpk",
    "car",
    "npl",
    "npf",
    "bopo",
    "roe",
    "roa",
    "nim",
    "ldr",
    "lar",
)
METRIC_QUALIFIERS = (
    "yang dilaporkan",
    "konsolidasian",
    "bank only",
    "konsolidasi",
    "coverage",
    "utama",
    "bruto",
    "neto",
    "gross",
    "net",
)
METRIC_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(re.escape(phrase) for phrase in sorted(METRIC_PHRASES, key=len, reverse=True))
    + r")\b(?:\s*\([^)]*\))?"
    + r"(?:\s+(?:dan\s+)?(?:"
    + "|".join(re.escape(phrase) for phrase in sorted(METRIC_QUALIFIERS, key=len, reverse=True))
    + r")\b)*",
    re.IGNORECASE,
)


def mentions_bank(text: str) -> bool:
    """True when the text names any bank alias, including its ticker code."""
    folded = text.casefold()
    return any(
        re.search(rf"\b{re.escape(alias)}\b", folded)
        for aliases in BANK_ALIASES.values()
        for alias in aliases
    )


def _adapt_topic(topic: str, previous: str) -> str:
    """Use NPL or NPF consistently and expand short metric aliases for retrieval."""
    target = "NPF" if SHARIA_BANK_PATTERN.search(previous) else "NPL"
    adapted = re.sub(r"\b(?:npl|npf)\b", target, topic, flags=re.IGNORECASE)
    replacement = TOPIC_REPLACEMENTS.get(adapted.casefold())
    return replacement or adapted


def _dedupe_words(text: str) -> str:
    """Collapse adjacent repeated words, e.g. ``total total aset``."""
    words = text.split()
    deduped: list[str] = []
    for word in words:
        if deduped and word.casefold() == deduped[-1].casefold():
            continue
        deduped.append(word)
    return " ".join(deduped)


def _topic_words(current: str) -> str:
    """The follow-up's own words, without its leading phrase or year."""
    folded = current.casefold()
    for prefix in FOLLOWUP_PREFIXES:
        if folded.startswith(prefix):
            current = current[len(prefix) :]
            break
    current = YEAR_PATTERN.sub(" ", current)
    return current.strip(TRAILING_PUNCTUATION)


def rewrite_followup(question: str, previous_question: str | None) -> str:
    """Join a short, subject-less follow-up to the previous question.

    A year replaces the earlier year, and a new topic replaces the previous metric phrase
    ("laba bersih", "CAR", "NPL", "aset", ...) instead of being appended to it. A bank
    name or ticker in the follow-up means it stands on its own, and long questions are
    never rewritten.
    """
    current = " ".join(question.split())
    if not current or previous_question is None:
        return current

    tokens = current.split()
    if len(tokens) > MAX_FOLLOWUP_TOKENS or mentions_bank(current):
        return current

    folded = current.casefold()
    starts_followup = any(folded.startswith(prefix) for prefix in FOLLOWUP_PREFIXES)
    year_only = bool(BARE_YEAR_PATTERN.match(current))
    if not (starts_followup or year_only):
        return current

    previous = " ".join(previous_question.split())
    if not previous:
        return current

    years = YEAR_PATTERN.findall(current)
    topic = _adapt_topic(_topic_words(current), previous)
    if topic:
        match = METRIC_PATTERN.search(previous)
        if match:
            base = f"{previous[: match.start()]}{topic}{previous[match.end() :]}"
            base = re.sub(r"^(\s*)apa\b", r"\1Berapa", base, count=1, flags=re.IGNORECASE)
        else:
            base = f"{previous} {topic}"
    else:
        base = previous

    base = _dedupe_words(base)

    def finish(text: str) -> str:
        if topic and PROFIT_TOPIC_PATTERN.match(topic):
            return MONTH_QUALIFIER_PATTERN.sub("tahun", text)
        return text

    if years:
        year = years[-1]
        if YEAR_PATTERN.search(base):
            return finish(YEAR_PATTERN.sub(year, base))
        stripped = base.rstrip()
        suffix_match = re.search(r"[?.!]+$", stripped)
        suffix = suffix_match.group(0) if suffix_match else ""
        question = stripped.rstrip(TRAILING_PUNCTUATION)
        return finish(" ".join(part for part in (question, year) if part) + suffix)
    if topic:
        return finish(" ".join(base.split()))
    return current
