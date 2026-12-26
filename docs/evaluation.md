# Evaluation

The gold set and the scoring harness exist to answer one question: does the system
answer correctly and cite the page it actually used, or does it only look plausible?
Every question was checked against the PDFs by hand.

## Gold set

`eval/gold_questions.jsonl` holds 41 rows: 30 single-bank answerable questions, 5
multi-bank questions scored by retrieval only, and 6 deliberately out of scope. The
multi-bank rows carry one target per document and are excluded from the paced answer
run, which keeps that run at 30 answerable plus 6 out-of-scope questions.

```json
{
  "id": "bbca-2023-profit",
  "question": "Berapa laba bersih BCA tahun 2023?",
  "banks": ["BBCA"],
  "doc_id": "BBCA_2023",
  "pages": [39],
  "must_contain": ["48,6", "48.658"],
  "topic": "profit"
}
```

A multi-bank row replaces `doc_id`/`pages`/`must_contain` with a `docs` list:

```json
{
  "id": "mb-car-2024",
  "question": "Bandingkan rasio CAR BBCA dan BBRI tahun 2024?",
  "banks": ["BBCA", "BBRI"],
  "docs": [
    {"doc_id": "BBCA_2024", "pages": [9], "must_contain": ["29,4"]},
    {"doc_id": "BBRI_2024", "pages": [302], "must_contain": ["24,41"]}
  ],
  "banks_expected": ["BBCA", "BBRI"],
  "retrieval_only": true
}
```

| Field | Meaning |
|---|---|
| `pages` | The page picked by hand as the best place to answer from |
| `must_contain` | Spellings of the answer figure as printed in the report |
| `docs` | Per-document `doc_id`, `pages`, and `must_contain` for a multi-bank row |
| `banks_expected` | Banks that must appear in the retrieved passages |
| `retrieval_only` | Row is scored for retrieval but skipped by the paced answer run |
| `absent_terms` | For out-of-scope questions, terms that must not appear in an answer |
| `topic` | Profit, capital, assets, NPL, deposits, and similar |

`must_contain` lists every spelling the figure really appears with, not only the
hand-picked page's: a rounded highlights form (`55,8`), the precise statement form
(`55,78`), a full and a truncated thousand form (`54.836.305`, `54.836`). Each spelling
was checked against the stored index text, and `--verify-gold` checks every entry
against the index. Numeric matches are whole-number matches: a value is ignored when a
digit touches it on either side or when a separator before it continues a larger number,
so `7,01` does not match inside `47,016,211` or `7,011`, while `Rp7,01 triliun` matches.
A trailing separator is allowed, so `54.836.305` still matches `54.836` and `1.576,95`
still matches `1.576`.

The set covers all five banks and both years, and mixes direct questions with
paraphrased ones.

## Metrics

Retrieval is measured without calling the model, so it can run as often as needed.

- **Strict hit** — the hand-picked page appears in the top k. This is the hardest
  measure: a bank states the same figure in its highlights, its management discussion,
  and its financial statements, so a correct answer can come from a page other than the
  one picked by hand.
- **Any-page hit** — any retrieved page contains one of the `must_contain` spellings.
  This is the measure that matters for answer quality, because the model can only cite
  what it was given.
- **MRR** — mean reciprocal rank of the first correct page. A page at rank 1 scores
  1.0, rank 2 scores 0.5, and so on.
- **Chunk evidence hit** — the top k retrieved chunks include at least one chunk whose
  own text contains a `must_contain` spelling. This is stricter than any-page hit: a
  page can hold the evidence in a chunk the retriever did not return, and that chunk is
  never shown to the model.
- **Chunk evidence MRR** — mean reciprocal rank of the first chunk whose text holds a
  spelling.
- **Top-1 evidence** — share of questions whose first retrieved chunk holds a spelling.
- **Bank coverage** — for rows with `banks_expected`, the share whose top k contains at
  least one passage from every expected bank. This measures whether a multi-bank
  question was answered with evidence from all the banks it asks about.

Answer quality needs model calls, so it is measured less often and paced to stay
inside the free tier:

- **Answer rate** — answered questions out of the scored answerable questions.
- **Citation hit rate** — answers that cited the hand-picked page.
- **Citation answerable rate** — answers that cited a page that really contains the
  figure. This is the honest citation measure.
- **Refusal rate on out-of-scope questions** — higher is better.

Each block of the report states `questions` (all gold questions in that block),
`scored` (questions that produced an answer or a refusal), and `errors` (the rest).
`answer_rate` is `answered / scored` and `refusal_rate` is `refused / scored`, so errors
lower neither rate. `--rescore` rebuilds those counts from the stored `details`, giving
the same numbers as a fresh run.

Each stored answer is kept in `eval/results/latest.json` with its text truncated to 400
characters at a clean boundary (an ellipsis marks a cut and an unfinished citation is
never left dangling), the pages it cited, and, when refused, the rule that refused it:
`model_refusal`, `invalid_or_missing_citation`, `no_passages`, `below_relevance_floor`,
`empty_question`, `daily_cap`, or `llm_error`. A question that never produced an answer
because of a service error or the daily cap is stored with `"error": true` and excluded
from `scored`, so it lowers neither the answer rate nor the refusal rate. The report
also carries a `run` block with the model, temperature, retrieval and chunking settings,
the context character and chunk budgets, the embedder, the index version and checksum,
and build time, so a stored report can be matched to the index that produced it.

## Running it

```bash
python -m rag.evaluate --top-k 6 --pace-seconds 5
```

Retrieval is scored for all three methods (`hybrid`, `vector`, `bm25`) over the 35
answerable/retrieval-only rows. Answer quality runs only on the 30 single-bank rows of
the shipped method. `--pace-seconds` is the gap between questions; 5 seconds keeps a run
under the 15 requests per minute limit. If the daily cap is reached during a run, the
remaining questions are recorded as `daily_cap` errors and are not retried or paced.

To rescore stored answers after changing the gold set, without spending quota:

```bash
python -m rag.evaluate --rescore eval/results/latest.json
```

## Results

Measured at temperature 0 with top-6 retrieval over 35 rows (30 single-bank, 5
multi-bank retrieval-only):

| Method | Strict hit | Strict MRR | Any-page hit | Any-page MRR | Chunk hit | Chunk MRR | Top-1 evidence | Bank coverage |
|---|---|---|---|---|---|---|---|---|
| Hybrid (shipped) | 0.657 | 0.369 | 0.971 | 0.801 | 0.971 | 0.787 | 0.657 | 0.800 |
| BM25 only | 0.400 | 0.283 | 0.914 | 0.679 | 0.886 | 0.661 | 0.571 | 0.600 |
| Vector only | 0.371 | 0.257 | 0.886 | 0.757 | 0.829 | 0.688 | 0.600 | 1.000 |

The 30 single-bank rows are unchanged by the multi-bank work: hybrid still scores
0.633 / 0.349 strict, 0.967 / 0.790 any-page, 0.967 / 0.773 chunk evidence, 0.633 top-1;
BM25 and vector are also unchanged. On the five multi-bank rows, the unnamed
`mb-profit-2024` is balanced across all five banks, while queries that name banks or
tickers keep the global ranking. As a result, bank coverage is 4/5 for hybrid (BMRI is
absent from `mb-assets-2024`), 5/5 for vector, and 3/5 for BM25 (BMRI absent from
`mb-assets-2024`, BBCA from `mb-car-2024`). Every multi-bank row retrieves an expected
value under any-page evidence for hybrid and vector; BM25 misses `mb-dpk-2023`.

Answer quality:

| Measure | Result |
|---|---|
| Answerable questions answered | 28 / 30 (0.933) |
| Answers citing the hand-picked page | 0.536 |
| Answers citing a page holding the figure | 28 / 28 (1.000) |
| Out-of-scope questions refused | 6 / 6 (1.000) |

## Reading the numbers

On the 30 single-bank rows, hybrid still puts a usable page and the evidence chunk in the
top six for 29 of 30; the one miss is `bbri-2023-assets`. BM25 alone reaches a page for
28 of 30 and a chunk for 27 of 30; vector alone reaches a page for 26 of 30 and a chunk
for 24 of 30. On the multi-bank rows, the unnamed question is balanced across all five
banks; the bank-named rows use global ranking and can therefore omit an expected bank in
one method, which is the bank-coverage drop shown in the table. The totals mix the two
sets, so any-page and chunk evidence read 0.971 rather than the single-bank 0.967.

The paced answer run answers 28 of 30 (0.933), up from 26 of 30 in the previous stored
run. Two are refused, both with `model_refusal`: `bbca-2024-profit` and
`bbri-2023-assets`. `bbri-2023-assets` remains the one retrieval miss;
`bbca-2024-profit` had the figure in the retrieved chunks, so that refusal is model-side.
`bmri-2023-car` and `bris-2023-npf`, previously refused as
`invalid_or_missing_citation`, are now answered and cite retrieved pages:
`[BMRI_2023, hlm. 9] [BMRI_2023, hlm. 1426]` and
`[BRIS_2023, hlm. 8] [BRIS_2023, hlm. 337]`. The prompt now asks for one citation per
page, and the validator normalises multi-page brackets, ranges, and semicolon-separated
entries. Reaching 0.967 would need one of the two remaining model refusals to become an
answer; each configuration has one run, so this is reported as 0.933 rather than treated
as a stable ceiling.

Every one of the 28 answers cited a page whose text really holds the figure (1.000), and
an audit of the stored answers found no bracket containing a page outside the retrieved
set. The strict citation rate rose to 0.536 because more answers now carry citations the
validator accepts. The remaining gap from the strict hit rate is still the page-choice
effect: the model often cites a highlights page while the hand-picked page is the
statement of financial position.

After top-6 retrieval, the prompt adds sibling chunks of the selected pages, up to 12
chunks and 20,000 characters. On the 30 single-bank rows, prompt-context evidence is
29 of 30 at both 14,000 and 20,000 characters: the sibling chunk for
`bbca-2023-profit` was already among the top six, so this round shows no extra evidence
hit. Average prompt size is 17,989 characters, under the 18k target. Top-k retrieval
metrics are measured before expansion and are unchanged by it.

## Cost control

- One full run spends 36 model requests (30 answerable and 6 out-of-scope), about three
  minutes at 5 seconds per question plus response time. The five multi-bank rows are
  retrieval-only and spend no quota.
- Retrieval-only scoring is free and runs on every change.
- Stored answers can be rescored offline when the gold set gains spellings.
