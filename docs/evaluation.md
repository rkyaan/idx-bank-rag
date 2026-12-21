# Evaluation

The gold set and the scoring harness exist to answer one question: does the system
answer correctly and cite the page it actually used, or does it only look plausible?
Every question was checked against the PDFs by hand.

## Gold set

`eval/gold_questions.jsonl` holds 36 questions: 30 answerable and 6 deliberately out of
scope.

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

| Field | Meaning |
|---|---|
| `pages` | The page picked by hand as the best place to answer from |
| `must_contain` | Spellings of the answer figure as printed in the report |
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
characters, the pages it cited, and, when refused, the rule that refused it:
`model_refusal`, `invalid_or_missing_citation`, `no_passages`, `below_relevance_floor`,
`empty_question`, `daily_cap`, or `llm_error`. A question that never produced an answer
because of a service error or the daily cap is stored with `"error": true` and excluded
from `scored`, so it lowers neither the answer rate nor the refusal rate. The report
also carries a `run` block with the model, temperature, retrieval and chunking settings,
the embedder, and the index checksum and build time, so a stored report can be matched
to the index that produced it.

## Running it

```bash
python -m rag.evaluate --top-k 6 --pace-seconds 5
```

Retrieval is scored for all three methods (`hybrid`, `vector`, `bm25`). Answer quality
runs only on the shipped method. `--pace-seconds` is the gap between questions; 5
seconds keeps a run under the 15 requests per minute limit. If the daily cap is reached
during a run, the remaining questions are recorded as `daily_cap` errors and are not
retried or paced.

To rescore stored answers after changing the gold set, without spending quota:

```bash
python -m rag.evaluate --rescore eval/results/latest.json
```

## Results

Measured at temperature 0 with top-6 retrieval:

| Method | Strict hit | Strict MRR | Any-page hit | Any-page MRR | Chunk hit | Chunk MRR | Top-1 evidence |
|---|---|---|---|---|---|---|---|
| Hybrid (shipped) | 0.633 | 0.349 | 0.967 | 0.790 | 0.967 | 0.773 | 0.633 |
| BM25 only | 0.433 | 0.297 | 0.933 | 0.703 | 0.900 | 0.682 | 0.600 |
| Vector only | 0.300 | 0.211 | 0.867 | 0.750 | 0.800 | 0.675 | 0.600 |

Answer quality:

| Measure | Result |
|---|---|
| Answerable questions answered | 26 / 30 (0.867) |
| Answers citing the hand-picked page | 0.346 |
| Answers citing a page holding the figure | 26 / 26 (1.000) |
| Out-of-scope questions refused | 6 / 6 (1.000) |

## Reading the numbers

Hybrid retrieval puts a usable page in the top six for 29 of 30 questions, and for the
same 29 the chunk that holds the figure is one of the six passages sent to the model.
The one retrieval miss is `bbri-2023-assets`, where the figure is not in any retrieved
chunk. That question was refused as well, but the recorded reason is `model_refusal`,
not a retrieval-specific reason. BM25 alone reaches a page for 28 of 30 and a chunk for
27 of 30; vector alone reaches a page for 26 of 30 and a chunk for 24 of 30. The strict
hit rate is lower for every method because the gold page is one of several valid places
for a figure, not the only one.

Four answerable questions were refused in the stored run: `bbca-2024-profit`,
`bbri-2023-assets`, `bmri-2023-car`, and `bris-2023-npf`. Only `bbri-2023-assets` is a
retrieval miss; the other three had the expected figure in the retrieved chunks (ranks
2, 3, and 2). The recorded reasons for the four are `model_refusal`
(`bbca-2024-profit`, `bbri-2023-assets`) and `invalid_or_missing_citation`
(`bmri-2023-car`, `bris-2023-npf`). The earlier stored run answered 27 of 30 (0.900) and
refused a different set: `bbri-2023-assets`, `bbni-2023-profit`, and `bris-2023-car`. Of
those, `bbni-2023-profit` and `bris-2023-car` had usable pages, and `bbri-2023-assets`
was already a retrieval miss. The current run answered 26 of 30 (0.867). Retrieval code
also changed between the two measurements and each configuration has only one run, so
the difference may be run-to-run model variation or an effect of the retrieval change; a
second run per configuration would be needed to separate them.

Every answer in the stored run cited a page whose text really holds the figure. The
earlier report showed two answers citing a page without the figure
(`bmri-2024-profit`, `bris-2024-profit`); both cited pages that print the same figure in
a more precise spelling (`Rp55,78 triliun`, `Rp7,01 triliun`) than the gold set listed.
The gold set now lists every spelling of a figure that was verified against the index
text, so those answers count as hits and the answerable citation rate is 1.000. The low
strict citation rate (0.346) is expected for the same reason as the low strict hit rate:
the model often cites a highlights page while the hand-picked page is the statement of
financial position. The answerable citation rate is the number that reflects whether a
reader can verify the answer.

## Cost control

- One full run spends 36 model requests (30 answerable and 6 out-of-scope), about three
  minutes at 5 seconds per question plus response time.
- Retrieval-only scoring is free and runs on every change.
- Stored answers can be rescored offline when the gold set gains spellings.
