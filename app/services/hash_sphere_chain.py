"""
Evidence hash for confident recalls (RFC-0002 Wave 4).

A deterministic hash over the query and the (memory_id, weight) set that justified a confident
answer: same evidence, same hash. Memory proofs themselves live in services/memory_chain.py
(dual-class chains on DSID-P); the old per-memory post to the in-RAM "distributed" chain is gone.
"""
from __future__ import annotations

import hashlib
from typing import List, Tuple


def evidence_hash(query_hash: str, weighted: List[Tuple[str, float]]) -> str:
    """Deterministic evidence-ledger hash over the query + (memory_id, weight) set
    that produced a confident recall. Verifiable: same evidence → same hash."""
    parts = [query_hash or ""]
    for mid, w in sorted(weighted, key=lambda x: x[0]):
        parts.append(f"{mid}:{round(float(w), 4)}")
    return "ev_" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
