# Architecture

The system answers Indonesian questions about ten annual reports (five banks, 2023 and
2024) and cites the report and PDF page behind every claim. It is a two-stage pipeline:
an offline index build, and an online request path that retrieves passages and asks a
language model to answer only from them.

## Request flow

```mermaid
flowchart LR
    Q[question] --> F[rewrite a short follow-up]
    F --> N[normalise: bank and year filters]
    N --> X[expand vague terms]
    X --> D[dense search: e5 + FAISS]
    X --> B[keyword search: BM25]
    D --> R[reciprocal rank fusion]
    B --> R
    R --> T[top 6 passages, bank-balanced when unnamed]
    T --> E[add sibling chunks of the selected pages]
    E --> P[prompt with page-labelled context]
    P --> L[Gemini]
    L --> V[citation check]
    V -->|valid| A[answer with sources]
    V -->|model refusal or no valid citation| F2[refusal with reason]
```

The interface is a single Streamlit page. `answer_question(question, banks)` is the
only entry point it uses; everything below that boundary is plain Python that can be
tested without a browser.

## Index build

```
PDF ──► PyMuPDF page text ──► token-aware chunks ──► e5-small ──► FAISS
                                      │
                                      └──────────► chunks.jsonl
```

- Text is extracted per page. A chunk is built from one page only, so a citation can
  never point at a page that does not contain the quoted text. Pages shorter than 30
  tokens are dropped because they carry no retrievable content.
- Chunks target 400–450 e5 tokens with 12% overlap. The overlap keeps a sentence that
  straddles a boundary retrievable from both sides.
- Embeddings come from `intfloat/multilingual-e5-small` (384 dimensions) through
  fastembed and ONNX Runtime. No PyTorch, no GPU. E5 expects `passage:` and `query:`
  prefixes, which `rag/embeddings.py` applies.
- Vectors are normalised, so inner product equals cosine similarity. One FAISS index
  per bank lets a filtered question search only the relevant vectors.

The output is `index/chunks.jsonl` (passages and metadata), `index/faiss/<bank>.faiss`,
and `index/manifest.json` (document checksums, chunk counts, build time, embedding model,
chunking signature, and index version).

## Retrieval

Both branches run over the same filtered candidate set:

- **Dense** handles paraphrase: "laba bersih" can match "net profit attributable to
  owners".
- **BM25** handles exact domain terms: `NPL`, `CAR`, `BOPO`, `NPF`.
- **Reciprocal rank fusion** combines the two ranked lists by position rather than raw
  score. Cosine similarity and BM25 scores are not comparable, and RRF avoids having to
  calibrate them against each other.

Two query transformations run before retrieval:

1. Vague terms are expanded with domain vocabulary. "Apa risiko utama?" becomes a
   query that also contains *risiko kredit, risiko pasar, risiko likuiditas, ...*, which
   is the language of the risk sections. Expansion applies to both branches: on the
   dense branch alone it does not surface the risk-management pages.
2. When the bank filter actually narrows the selection, the bank's name is removed from
   the query. "Bagaimana NPL Bank Mandiri?" with only BMRI selected becomes "Bagaimana
   NPL?", which stops the name from competing with the passage that holds the figure.

Each branch hands up to `max(top_k * 10, 60)` candidates to fusion: BM25 keeps positive
scoring passages up to that cap, and the dense branch keeps that many nearest hits (or
scans the whole bank index when a year is named). The result is not limited to the few
best hits of one branch alone.

A year named in the question filters candidates to that year before the top six are
chosen. The dense branch scores the whole bank index and the BM25 branch scores every
passage of the bank; the year filter then runs on those scores before truncation. This
stops a 2023 question from being crowded out by 2024 passages that merely score higher.
If no passage of the named year matches at all, the unfiltered ranking is used instead
of returning nothing.

When more than one bank is selected and the question names none, the top slots are
interleaved round-robin across the selected banks instead of taking the global top six.
A question that names a bank or its ticker (`BBCA`, `BBRI`, `BMRI`, `BBNI`, `BRIS`), or
a single-bank selection, keeps the global ranking. This
stops a generic question such as "Berapa laba bersih tahun 2024?" from spending every
slot on the bank with the most matching passages.

Short follow-ups are rewritten before retrieval without a model call. If the previous
user question exists and the new one is at most eight tokens, names no bank or ticker,
and starts like "kalau", "bagaimana dengan", "yang", "tahun", or "untuk" (or is a bare
year such as "2023?"), the earlier question supplies the missing subject. A new topic
replaces the previous metric phrase rather than being appended: "Berapa laba bersih BCA
2024?" followed by "kalau aset 2023?" searches "Berapa total aset BCA 2023?". The
replaced span includes parenthetical aliases and qualifiers such as "rasio kecukupan
modal (CAR)", "dana pihak ketiga (simpanan nasabah)", "total loan at risk (LaR)",
"risiko utama yang dilaporkan", and "NPL gross"; "aset", "laba", and "DPK" expand to
"total aset", "laba bersih", and "dana pihak ketiga", and an "Apa ..." question becomes
"Berapa ...". Any NPL/NPF in the new topic is written as NPF for the sharia bank, and a
December date becomes "tahun" when the new topic is profit. A year-only follow-up keeps
the earlier question with the year swapped, so "kalau 2023?" gives "Berapa laba bersih
BCA 2023?". A short question with its own subject, such as "Berapa NPL 2024?", is left
alone. The message shown in the chat stays as typed.

## Answer generation

The six highest-ranked passages are rendered as page-labelled blocks and sent to
Gemini with three rules: answer only from the blocks, cite every figure as
`[DOC, hlm. PAGE]` (one citation per page), and reply with a fixed refusal sentence when
the blocks do not contain the answer.

Before prompting, each selected page is expanded to its other chunks in index order, up
to `CONTEXT_CHUNK_BUDGET` chunks and `MAX_CONTEXT_CHARS` characters. The original top
results are always kept first, so expansion cannot displace them. This lets the model see
a sentence that sits in a sibling chunk of a page that was retrieved.

The reply is then validated, not trusted:

- Citation brackets may name several pages, several documents, a range such as
  `112-113`, or semicolon-separated entries. Every page is matched against the passages
  that were actually retrieved; an invalid page is dropped, and a bracket left with no
  valid page is removed. A malformed citation is therefore never printed unvalidated.
- An answer whose citations all disappear, or that begins with the refusal phrase, is
  replaced by the refusal text and returned with no sources.
- Whitespace and punctuation left behind by removed citations are cleaned up.

Every refusal carries a reason naming the rule that stopped it: `empty_question`,
`no_passages`, `below_relevance_floor`, `model_refusal`, `invalid_or_missing_citation`,
`daily_cap`, or `llm_error`. The interface ignores the reason; the evaluation report
stores it next to the refused question.

Generation runs at temperature 0. Reading a figure out of a passage has one right
answer, and at 0.2 the same prompt refused roughly one question in four that it
answered on the next attempt.

There is no relevance-score threshold. The fused score does not separate answerable
from unanswerable questions: an out-of-scope question scored as high as the best
in-scope one. Refusal is enforced by the prompt and the citation check instead.

## Deployment

The index is about 80 MB, which is too large for git and too slow to rebuild on a
hosted machine (the PDFs are not redistributed). It is published as the `index-v1`
release asset. On first start the app downloads it, verifies a SHA-256 checksum, and
unpacks it into `index/`. A failed download shows a setup message rather than a stack
trace.

An unpacked index is only served when its manifest matches the running code:
embedding model, embedding dimension, chunking signature, and `INDEX_VERSION`. A missing
version is read as version 1, so the shipped `index-v1` manifest remains valid. A stale
index makes `ensure_index` re-download the bundle; if the bundle is still incompatible,
or `Retriever.from_index` is called directly, the run fails with a setup error instead of
silently mixing old passages with new settings. The release checklist is: rebuild with
`python -m rag.ingest`, `python -m rag.index_bundle pack`, publish the asset under a new
tag, then update `INDEX_BUNDLE_URL`, `INDEX_BUNDLE_SHA256`, and `INDEX_VERSION` together
in `rag/config.py`, `.env.example`, and the bundle tests.

Settings come from environment variables locally and from `st.secrets` on Streamlit
Community Cloud. `rag/config.py` checks the environment first, so the same code runs
in both places.

The interface labels each cited source as `hlm. PDF <page>` and shows a short note
under the sources explaining that the number is a PDF page, not the printed folio.
A failed answer shows a friendly message: a daily-cap message when the request budget
is spent, an API message for other model failures, and a setup message when the index
or key is missing. Failures are logged by exception type, with a stack trace for
unexpected errors, without logging keys or prompts.

## Decisions

| Decision | Alternative | Why |
|---|---|---|
| Page-bounded chunks | Fixed-size sliding window | Citations stay truthful; a page never cites text from its neighbour |
| e5-small via ONNX | Larger model via PyTorch | CPU-only hosting, no GPU, no heavy PyTorch install |
| One FAISS index per bank | Single index with metadata filter | Filtered search reads less and stays exact |
| Reciprocal rank fusion | Weighted score blend | No calibration between cosine and BM25 scores |
| Prompt and citation check for refusal | Score threshold | Fused scores overlap between answerable and unanswerable questions |
| Temperature 0 | Default sampling | Extraction has one correct answer; sampling caused random refusals |
| Index as release asset | Commit to git, or rebuild on deploy | Keeps the repository small and the deploy fast |
| Manifest compatibility guard | File-existence check only | A stale unpacked index would silently mix old passages with new settings |
| Round-robin slots for unnamed multi-bank questions | Global top six | Keeps every selected bank in the context instead of one bank taking all slots |
| Page expansion before prompting | Top chunks only | A sentence in a sibling chunk of a retrieved page becomes visible to the model |
| Deterministic follow-up rewrite | Second model call | Keeps short follow-ups working without spending quota or adding latency |
| `MIN_RELEVANCE_SCORE=0` | Tuned cutoff | Measured on real questions and found not to separate the classes |

## Failure modes

- **Chart pages.** A page that is mostly a chart can extract as a run of numbers
  without their headers. The model may then attach a figure to the wrong period.
- **Wording mismatch.** If the question and the passage share no vocabulary, neither
  branch retrieves the page, and the app refuses a question it could have answered.
- **Free-tier quota.** Gemini's free tier allows 500 requests per day and roughly 15
  per minute. The app throttles one request every three seconds per session and caches
  repeated questions, but a busy demo can still reach the daily cap.
