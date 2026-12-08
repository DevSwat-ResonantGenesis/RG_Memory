# RG Memory vs. other AI memory systems (December 2026)

## Scores

LongMemEval-S (500 questions, long multi-session chat histories). RG's figures are our own runs
(`benchmark/LONGMEMEVAL_RESULTS.md`, answer model gpt-5.4-mini, judge gpt-4o). Other figures are what each vendor
reports (collected in `MEMORY_AUDIT_2026.md`); they use different, usually larger, answer models and were not
reproduced by us, so they are indicative only.

| System | LongMemEval | Answer model | Notes |
|---|---|---|---|
| OMEGA | 95.4% (reported) | larger model | Hybrid semantic + BM25, graph, MCP-native, local embeddings |
| Hindsight | 91.4% (reported) | larger model | Four retrieval strategies, reranker, entity resolution, `reflect` synthesis |
| **RG Memory, v2 answering** | **83.0%** (measured) | gpt-5.4-mini | Paired run, 415/500 |
| Supermemory | 81.6% (reported) | | Hosted API |
| **RG Memory, baseline answering** | **79.4%** (measured) | gpt-5.4-mini | 397/500; evidence retrieved for 494/500 |
| Zep / Graphiti | 63.8% (reported) | | Temporal knowledge graph, fact validity windows |
| Mem0 | ~49-66% (reported range) | | Adoption leader; graph features in paid tier |

RG finds the right memories for 99% of questions. The remaining errors are in answering: counting across many
conversations, date arithmetic, and preference-style advice.

## What only RG Memory has

| Capability | RG | Others |
|---|---|---|
| Tamper-evident memory: every memory committed to a per-user (Class U) or per-agent (Class A) Merkle chain, round receipts signed and published to the public DSID-P log, independently witnessed | Yes | No |
| Author signatures: a write signed by an agent or MCP client (Claude Code, etc.) is verified and committed, so each memory's proof shows who wrote it | Yes | No |
| Three scopes: user, user + agent (that agent only), agent collective knowledge shared across users | Yes | Mem0 has user/agent/session isolation; no collective scope |
| Agent identities and receipts in the same protocol as memory | Yes | No |
| Self-hosted, encrypted at rest, local embeddings, no per-memory fees | Yes | Mem0 / Zep OSS can self-host; hosted tiers bill per use |
| MCP server (query, write, share, verify, rg_ask) | Yes | OMEGA, Mem0 |
| Live 3D map of a user's memory with per-memory proof | Yes | No |

## Where others are ahead

1. **Answer quality on hard questions.** Hindsight's `reflect` (an LLM synthesizes across all relevant memories)
   and larger answer models. RG's gap is mostly the answering step, not retrieval.
2. **Entity resolution.** "Alice" and "my coworker Alice" as one entity (Hindsight, Zep).
3. **Temporal fact validity.** "Lead until January, then Bob" as versioned facts (Zep). RG resolves conflicts by
   recency only.
4. **Adoption and SDK ecosystem** (Mem0).

## Recommendation: keep RG Memory

- The gap to the leaders sits in a layer we control and can improve cheaply. Retrieval is already at 99%, and
  the answering change alone gained 4 points (paired, p ≈ 0.01).
- Verifiable, signed, publicly anchored memory is the core of the ResonantGenesis / DSID-P strategy. No product on
  the market offers it, and swapping in a third-party store would give it up.
- Collective agent memory (agents that get smarter across users) depends on our scope model.
- No per-memory costs and no vendor lock-in.

Switch, or add a hosted API, only for a side product that needs memory with zero maintenance and none of the above.

## Next steps to close the gap

1. Re-run the 500 questions with a stronger answer model (the same harness), to see how much is the model.
2. Keep v2's gains without its losses on preference questions: running now as the `chat8` / `chat20` variants.
3. A `reflect` step for multi-session questions: gather, then synthesize, before answering.
4. Entity resolution on extracted facts, and validity windows (valid_from / valid_until) for changing facts.
