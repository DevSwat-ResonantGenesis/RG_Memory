"""Memory map: the real structure of one user's memory, for the 3D view (ORG_Frontend /resonant-memory).

One request returns everything the view needs, all from live tables:
  memories  position on the Hash Sphere (meaning-based coordinates), date, source, chat, agent overlay, cluster,
            short decrypted text, facts count, chain status (pending / sealed / published to the DSID-P log), author
  edges     the self-organizing mesh (memories retrieved together get linked; weight = strength)
  entities  what the facts are about (people, places, projects…) and which memories mention them
  stats     totals, plus where the chain's round receipts are published
Browser requests arrive through the gateway with user_id bound to the signed-in user (app/identity.py), so a user only
ever sees their own memories.
"""
from __future__ import annotations

import hashlib
import math
import uuid
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .db import get_session
from .models import (MemoryAnchor, MemoryChainBatch, MemoryChainBlock, MemoryChainEntry, MemoryEdge, MemoryFact, MemoryRecord)
from . import memory_physics
from .services.hash_sphere_core import core_from_stored
from .services.memory_chain import log_url
from .services.memory_encryption import decrypt_memory_content

router = APIRouter(prefix="/memory", tags=["memory-map"])


def _fallback_pos(mid: str) -> List[float]:
    """Deterministic point on the unit sphere for memories written before coordinates existed."""
    h = hashlib.sha256(mid.encode()).digest()
    u, v = h[0] / 255, h[1] / 255
    theta, phi = 2 * math.pi * u, math.acos(2 * v - 1)
    return [math.sin(phi) * math.cos(theta), math.cos(phi), math.sin(phi) * math.sin(theta)]


@router.get("/map")
async def memory_map(user_id: str = Query(...), limit: int = Query(600, ge=10, le=2000),
                     session: AsyncSession = Depends(get_session)) -> Dict[str, Any]:
    try:
        uid = uuid.UUID(user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="bad user_id")

    recs = (await session.execute(
        select(MemoryRecord).where(MemoryRecord.user_id == uid).order_by(MemoryRecord.created_at.desc()).limit(limit)
    )).scalars().all()
    ids = [r.id for r in recs]
    if not ids:
        return {"memories": [], "edges": [], "entities": [], "stats": {"memories": 0}}

    # chain status per memory: entry -> block -> round batch (published once it has a log index)
    chain_rows = (await session.execute(
        select(MemoryChainEntry.memory_id, MemoryChainEntry.chain_class, MemoryChainBlock.id, MemoryChainBatch.log_index)
        .select_from(MemoryChainEntry)
        .join(MemoryChainBlock, MemoryChainBlock.id == MemoryChainEntry.block_id, isouter=True)
        .join(MemoryChainBatch, MemoryChainBatch.id == MemoryChainBlock.batch_id, isouter=True)
        .where(MemoryChainEntry.memory_id.in_(ids))
    )).all()
    chain = {str(m): {"class": c, "status": "published" if li is not None else ("sealed" if b is not None else "pending"),
                      "log_index": li} for m, c, b, li in chain_rows}

    facts = (await session.execute(
        select(MemoryFact.memory_id, MemoryFact.entity, MemoryFact.attribute, MemoryFact.value)
        .where(MemoryFact.memory_id.in_(ids))
    )).all()
    facts_by_mem: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    entity_mems: Dict[str, set] = defaultdict(set)
    for mid, ent, attr, val in facts:
        facts_by_mem[str(mid)].append({"entity": ent or "", "attribute": attr or "", "value": (val or "")[:160]})
        if ent:
            entity_mems[ent.strip().lower()].add(str(mid))

    id_set = {str(i) for i in ids}
    edges = (await session.execute(
        select(MemoryEdge.src_id, MemoryEdge.dst_id, MemoryEdge.weight, MemoryEdge.coretrieval_count, MemoryEdge.last_reinforced)
        .where(MemoryEdge.user_id == uid).order_by(MemoryEdge.weight.desc()).limit(4000)
    )).all()
    # Mesh links at their real strength today: weight · 0.97^(days since last reinforced), as recall reads them.
    edge_list = []
    for s, d, w, c, lr in edges:
        if str(s) in id_set and str(d) in id_set:
            ew = memory_physics.effective_weight(w, lr)
            if ew >= 0.02:
                edge_list.append({"a": str(s), "b": str(d), "w": round(ew, 3), "w0": round(float(w or 0), 3), "n": int(c or 1)})

    memories = []
    cores: Dict[str, List[float]] = {}
    for r in recs:
        mid = str(r.id)
        pos = [r.xyz_x, r.xyz_y, r.xyz_z]
        if any(p is None for p in pos) or not any(pos):
            pos = _fallback_pos(mid)
        norm = math.sqrt(sum(p * p for p in pos)) or 1.0
        try:
            text = decrypt_memory_content(r.content) or ""
        except Exception:
            text = ""
        meta = r.extra_metadata if isinstance(r.extra_metadata, dict) else {}
        memories.append({
            "id": mid, "text": text[:280], "date": r.created_at.isoformat() if r.created_at else None,
            "source": r.source, "chat": str(r.chat_id) if r.chat_id else None, "agent": r.agent_hash,
            "cluster": r.cluster_name, "pos": [round(p / norm, 4) for p in pos],
            "weight": round(float(r.meaning_score or 0.5), 3), "facts": facts_by_mem.get(mid, []),
            "chain": chain.get(mid, {"status": "none"}), "author": meta.get("signed_by"),
            "physics": memory_physics.axes_of(r.hash_sphere_coords),
        })
        core = core_from_stored(r.hash_sphere_coords)
        if core:
            cores[mid] = core

    entities = sorted(({"name": e, "memories": sorted(m)} for e, m in entity_mems.items() if e not in ("user", "i")),
                      key=lambda x: -len(x["memories"]))[:60]
    # The live gravity wells (emergent anchors) and the physics computed from the same model recall uses.
    anchor_rows = (await session.execute(select(MemoryAnchor).where(
        MemoryAnchor.user_id == uid, MemoryAnchor.anchor_type == "emergent", MemoryAnchor.is_archived == False)  # noqa: E712
        .limit(300))).scalars().all()
    anchors = [{"id": str(a.id), "text": (a.anchor_text or "")[:80], "importance": round(float(a.importance_score or 0), 3),
                "members": int((a.extra_metadata or {}).get("member_count", 1)),
                "core": (a.extra_metadata or {}).get("metric_vector")} for a in anchor_rows]
    piece_list = []
    try:   # pieces of long memories (their own Hash Sphere points)
        from .memory_pieces import MemoryPiece
        from .services.hash_sphere_core import core_from_stored as _cfs
        prow = (await session.execute(select(MemoryPiece).where(MemoryPiece.user_id == uid).limit(3000))).scalars().all()
        piece_list = [{"memory": str(p.memory_id), "idx": p.idx, "start": p.start, "len": p.length, "core": _cfs(p.core)} for p in prow]
    except Exception:
        piece_list = []
    try:
        physics = memory_physics.compute(memories, cores, anchors, edge_list, facts_by_mem, piece_list)
    except Exception as e:  # the map still works without the physics layer
        physics = {"available": False, "reason": f"physics unavailable: {type(e).__name__}"}
    total = (await session.execute(select(func.count()).select_from(MemoryRecord).where(MemoryRecord.user_id == uid))).scalar()
    status = Counter(m["chain"]["status"] for m in memories)
    return {
        "memories": memories, "edges": edge_list, "entities": entities, "physics": physics,
        "stats": {"memories": int(total or 0), "shown": len(memories), "facts": len(facts), "links": len(edge_list),
                  "entities": len(entity_mems), "chats": len({m["chat"] for m in memories if m["chat"]}),
                  "chain": dict(status), "log": log_url()},
    }
