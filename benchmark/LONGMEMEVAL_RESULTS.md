# LongMemEval results (RG_Memory)

Harness: `benchmark/longmemeval_run.py`. Dataset: LongMemEval_S (cleaned, 500 questions, each with
about 50 sessions or 500 turns of haystack). Judge: GPT-4o with the per-type LongMemEval rubric.
Answer model: gpt-5.4-mini. Retrieval: `/memory/hash-sphere/extract`, top 20. Enrichment (fact
extraction) was off for speed.

Sampling: fixed-seed stratified subsets of 60 questions, 10 per question type, with one abstention
question per type that has them. **Tuning set** = seed 42. **Held-out set** = seed 7, which
excludes every tuning question and was never inspected before the final run.

## 2026-12-05/06

| Run | Set | Overall | Evidence recall |
|---|---|---|---|
| Baseline (as deployed) | tuning | 29/60 = **0.483** | 40/60 |
| + rerank-pool fix, dates on every memory, `as_of` + time-aware ranking | tuning | 46/60 = **0.767** | 60/60 |
| + chain-of-note answer prompt, full memory text, personalized-advice rule | tuning | 56/60 = 0.933 (tuned on this set) | 60/60 |
| **Final config, unseen questions** | **held-out** | **52/60 = 0.867** | 59/60 |

Held-out results by type (abstention questions folded in):

| Type | Score |
|---|---|
| knowledge-update | 10/10 |
| single-session-assistant | 10/10 |
| single-session-user | 9/10 |
| temporal-reasoning | 9/10 |
| multi-session | 7/10 |
| single-session-preference | 7/10 |

Reweighted to the full set's type mix (temporal and multi-session make up 53% of the 500), this is
**≈ 0.86**. With only 60 questions the uncertainty is roughly ±9 points; a full 500-question run is
needed for a publishable number.

### What the benchmark found (and fixed)
1. **Reranker pool bug (main cause of the low baseline).** The cross-encoder scored the first 45
   candidates *in insertion order*. Noisy early recall paths (keyword anchors, 3-D proximity)
   filled the pool, so the best cosine matches got rerank 0 while noise was normalized to 1.0. The
   evidence was cosine rank #1 in every failure yet missing from the final top 20. The pool is now
   top cosine ∪ top BM25 ∪ facts.
2. **Undated memories.** Cosine, BM25 and shared hits came back with `timestamp=None`, so the answer
   model could not reason about time. Every memory now carries its date and metadata.
3. **Recency measured from the wall clock.** `as_of` (question time) now drives recency and
   relative dates. `temporal_query` resolves "yesterday", "N weeks ago", "last month", "in May",
   "since April", plus "currently/latest" and "first/originally" intent.
4. **Answering.** Notes-then-answer, full memory text (not 1,200 chars), "most recent wins", and
   "tailor advice to remembered preferences instead of refusing". The same principles were applied
   to RG Chat's prompt, which now also recalls across *all* conversations (it was limited to the
   current one).

### Remaining failures (held-out)
- **Multi-session counting:** over-counts by including items that were only mentioned ("thinking
  about a quarantine tank") or outside the window ("last month").
- **Preference:** advice is personalized but misses the specific remembered detail the rubric
  wants (e.g. the planned dresser replacement).
- One fact buried in a long message was not surfaced; one off-by-a-week duration.

### Context
Published LongMemEval results cited in this repo's research notes (MEMORY_AUDIT_2026.md,
unverified here): OMEGA 95.4%, Hindsight 91.4%, Mem0 roughly 49–66%. These used larger answer
models. RG's held-out ≈0.86 uses a mini answer model, top-20 retrieval and no fact enrichment.

## Full run: all 500 questions (2026-12-06)

answer = gpt-5.4-mini, judge = gpt-4o, top-K = 20, no enrichment, 2407 s.

| Type | Accuracy | Evidence recall |
|---|---|---|
| single-session-user | 62/64 = 0.969 | 63/64 |
| single-session-assistant | 53/56 = 0.946 | 56/56 |
| knowledge-update | 67/72 = 0.931 | 72/72 |
| single-session-preference | 25/30 = 0.833 | 29/30 |
| multi-session | 81/121 = 0.669 | 120/121 |
| temporal-reasoning | 85/127 = 0.669 | 125/127 |
| abstention (all `_abs`) | 24/30 = 0.800 | 29/30 |
| **Overall** | **397/500 = 0.794** | 494/500 |

Retrieval is nearly saturated (the evidence is in the top 20 for 494 of 500 questions). The remaining errors are in
answering: counting across sessions, date arithmetic, and saying "I don't know" after a fact was updated
(knowledge-update_abs 2/6).

## Held-out 60, with fact enrichment (2026-12-06)

Same settings, enrich = True, 4537 s: **53/60 = 0.883** (previous held-out run: 0.867). Enrichment roughly doubles
ingest time; its gain is within noise on 60 questions, so it stays off by default until a larger run shows more.

## Paired answerer comparison, all 500 (2026-12-07)

Same retrieval per question, two answerers, both graded by gpt-4o. v2 = memories in date order with weekdays,
top-40 for counting/time questions, a step-by-step procedure, reasoning_effort=medium.

| Type | Baseline | v2 |
|---|---|---|
| temporal-reasoning | 90/127 | **103/127** |
| multi-session | 77/121 | **85/121** |
| knowledge-update (+abs) | 68/78 | **72/78** |
| single-session-user / assistant | 114/120 | **116/120** |
| single-session-preference | **24/30** | 20/30 |
| multi-session_abs | **10/12** | 8/12 |
| **Overall** | 394/500 = 0.788 | **415/500 = 0.830** |

v2 fixed 44 questions and broke 23 (McNemar z = 2.57, p ≈ 0.01). The losses on preference questions come from v2's
"answer plainly in one line" rule, so chat (RG_Chat `app/assistant`) adopted only date-ordered recall with weekdays,
wider recall for counting/time questions and the counting/date rules.
