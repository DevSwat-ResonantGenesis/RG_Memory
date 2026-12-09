import os
import re as _re
import time
import uuid
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, Depends, Request
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from .db import get_session
from .embeddings import embeddings_generator
from .models import MemoryRecord, MemoryEmbedding, MemoryFact
from .services import resonance_hasher, memory_anchor_service
from .services.resonance_hashing import ResonanceHasher
from .services.memory_encryption import decrypt_memory_content
from .services.pgvector_search import pgvector_search
from .services.hash_sphere_core import encode_core, gravity as hs_gravity, core_from_stored
from .services.hash_sphere_model import hash_sphere_model
from .services import hash_sphere_anchors, hash_sphere_mesh, hash_sphere_chain, reranker, hash_sphere_graph, temporal_query
from .schemas import (
    HashSphereExtractRequest,
    HashSphereExtractResponse,
    HashSphereMemory,
    HashRequest,
    HashResponse,
    ResonanceRequest,
    ResonanceResponse,
    AnchorCreateRequest,
    AnchorResponse,
    AnchorSearchRequest,
    ArchiveRequest,
    ArchiveResponse,
    HashSphereTokenRequest,
    HashSphereTokenResponse,
)

logger = logging.getLogger(__name__)

# Time-aware ranking (multiplicative on hybrid_score); env-tunable for benchmark sweeps.
TIME_WINDOW_BOOST = float(os.getenv("MEMORY_TIME_WINDOW_BOOST", "0.5"))
TIME_ORDER_BOOST = float(os.getenv("MEMORY_TIME_ORDER_BOOST", "0.35"))
TIME_WINDOW_ADD = float(os.getenv("MEMORY_TIME_WINDOW_ADD", "0.35"))
TIME_OUTSIDE_FACTOR = float(os.getenv("MEMORY_TIME_OUTSIDE_FACTOR", "0.5"))

hash_sphere_router = APIRouter(prefix="/memory", tags=["hash-sphere"])
public_router = APIRouter(prefix="/public", tags=["public"])


_FACT_WORD = _re.compile(r"[A-Za-z0-9]{2,}")


def _fact_with_time(f) -> str:
    """A fact as recall shows it: with when it was true and whether it still is."""
    d = lambda x: x.date().isoformat() if x else None
    parts = []
    if f.valid_from or f.valid_to:
        parts.append(f"true {('from ' + d(f.valid_from)) if f.valid_from else ''}{(' until ' + d(f.valid_to)) if f.valid_to else ''}".replace("true  until", "true until"))
    if f.status == "superseded":
        parts.append("no longer current" + (f" since {d(f.valid_to)}" if f.valid_to and not f.valid_from else ""))
    if f.said_at:
        parts.append(f"said {d(f.said_at)}")
    return f.fact + (f" ({'; '.join(parts)})" if parts else "")


def _fact_tsquery(query: str) -> Optional[str]:
    """OR-query of the question's words for Postgres full text (english config drops stopwords)."""
    words = list(dict.fromkeys(w.lower() for w in _FACT_WORD.findall(query or "")))[:24]
    return " | ".join(words) or None


async def _date_facts_from_sources(session: AsyncSession, entries) -> None:
    """A fact was distilled from a memory: give it that memory's date (event time) and metadata, not
    the moment extraction ran. Falls back to the fact's own created_at."""
    want = {}
    for e in entries:
        sid = e.get("source_memory_id")
        if sid:
            want.setdefault(sid, []).append(e)
    if not want:
        return
    rows = await session.execute(
        select(MemoryRecord.id, MemoryRecord.created_at, MemoryRecord.extra_metadata)
        .where(MemoryRecord.id.in_([uuid.UUID(k) for k in want]))
    )
    for rid, created, meta in rows.all():
        for e in want.get(str(rid), []):
            if created:
                e["timestamp"] = created.isoformat()
            if isinstance(meta, dict):
                e["metadata"] = meta


@hash_sphere_router.post("/hash-sphere/extract", response_model=HashSphereExtractResponse)
async def extract_hash_sphere_memories(
    request: HashSphereExtractRequest,
    session: AsyncSession = Depends(get_session),
):
    """
    FULL Hash Sphere Memory Extraction - Production Ready
    
    This is the main endpoint for multi-layer memory retrieval using the
    complete 9-Layer Hash Sphere Architecture:
    
    - Layer 1: Input Processing (normalization)
    - Layer 2: Hash Generation (meaning + energy + spin)
    - Layer 3: Universe ID (SHA-256)
    - Layer 4: Anchor Energy calculation
    - Layer 5: Coordinate calculation (XYZ + hyperspherical)
    - Layer 6: Resonance scoring
    - Layer 7: Evidence aggregation
    - Layer 8: Multi-LLM routing (handled by chat service)
    - Layer 9: Output correction (handled by chat service)
    
    Extraction Methods (in priority order):
    1. Anchor-based lookup (fast keyword matching)
    2. Proximity search (3D XYZ distance)
    3. Resonance filtering (hash similarity)
    4. Cluster retrieval (context-based)
    5. RAG fallback (vector similarity - LAST RESORT)
    
    Scoring uses Hybrid Memory Ranker with weights:
    - RAG: 0.30 (fallback)
    - Resonance: 0.25
    - Resonance Function: 0.15
    - Anchor Energy: 0.10
    - Proximity: 0.10
    - Recency: 0.05
    - Anchor: 0.05
    """
    start_time = time.perf_counter()
    methods_used = []
    
    # Generate query embedding FIRST so coordinates are semantic
    query_embedding = None
    try:
        query_embeddings = await embeddings_generator.generate([request.query], task="search_query")
        if query_embeddings:
            query_embedding = query_embeddings[0]
    except Exception:
        pass
    
    # Generate query hash and coordinates (embedding-driven XYZ)
    query_hash = ResonanceHasher.hash_text(request.query)
    query_coords = ResonanceHasher.compute_full_coordinates(
        request.query,
        embedding=query_embedding,
    )
    query_xyz = (query_coords.x, query_coords.y, query_coords.z)
    query_resonance = query_coords.resonance_score
    
    # Collect all memories from different methods
    all_memories: Dict[str, Dict] = {}
    
    # Convert user_id/org_id to UUID if provided
    user_uuid = uuid.UUID(request.user_id) if request.user_id else None
    org_uuid = uuid.UUID(request.org_id) if request.org_id else None
    # Agent scope: an agent sees the user's general memories and its own, never another agent's.
    request_agent = getattr(request, "agent_hash", None) or None
    as_of_dt = datetime.now(timezone.utc)
    if getattr(request, "as_of", None):
        try:
            as_of_dt = datetime.fromisoformat(str(request.as_of).replace("Z", "+00:00"))
            if as_of_dt.tzinfo is None:
                as_of_dt = as_of_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    if user_uuid is None:
        # Every recall method below falls back to "all users" without a user filter: never allow that.
        return HashSphereExtractResponse(
            memories=[], query=request.query, query_hash="", query_xyz=[0.0, 0.0, 0.0],
            query_resonance=0.0, total_found=0, extraction_methods_used=[], extraction_time_ms=0.0,
        )

    # PATCH B: session scoping — narrow candidates to this conversation when provided
    session_uuid = None
    if getattr(request, "session_id", None):
        try:
            session_uuid = uuid.UUID(request.session_id)
        except (ValueError, TypeError):
            session_uuid = None

    # Relevance floor (env override) — discards low-relevance noise.
    # NOTE: this gates on SEMANTIC similarity (rag/resonance cosine, 0-1 range),
    # NOT the RRF hybrid_score. RRF fusion scores max out around ~0.05, so the old
    # 0.35 hybrid floor silently rejected 100% of results. RRF is used only for
    # ordering; relevance is decided by actual cosine similarity.
    min_score = request.min_score
    if min_score is None:
        try:
            min_score = float(os.getenv("MIN_SEMANTIC_SCORE", "0.25"))
        except (ValueError, TypeError):
            min_score = 0.25
    
    # ============================================
    # METHOD 1: Anchor-based lookup (PRIORITY 1)
    # ============================================
    if request.use_anchors:
        try:
            keywords = resonance_hasher.extract_anchors(request.query)
            if keywords:
                stmt = select(MemoryRecord).where(
                    MemoryRecord.source == "anchor"
                )
                if user_uuid:
                    stmt = stmt.where(MemoryRecord.user_id == user_uuid)
                if session_uuid:
                    stmt = stmt.where(MemoryRecord.chat_id == session_uuid)
                
                result = await session.execute(stmt)
                anchor_records = result.scalars().all()
                
                for record in anchor_records:
                    content_lower = record.content.lower()
                    for keyword in keywords:
                        if keyword.lower() in content_lower:
                            mem_id = str(record.id)
                            if mem_id not in all_memories:
                                importance = record.extra_metadata.get("importance_score", 0.5) if record.extra_metadata else 0.5
                                all_memories[mem_id] = {
                                    "id": mem_id,
                                    "content": decrypt_memory_content(record.content),
                                    "type": "anchor",
                                    "hash": record.hash,
                                    "xyz": [record.xyz_x, record.xyz_y, record.xyz_z] if record.xyz_x else None,
                                    "anchor_score": importance,
                                    "timestamp": record.created_at.isoformat() if record.created_at else None,
                                }
                            break
                
                if all_memories:
                    methods_used.append("anchor")
        except Exception:
            pass
    
    # ============================================
    # METHOD 2: Proximity search (PRIORITY 2)
    # ============================================
    if request.use_proximity:
        try:
            stmt = select(MemoryRecord).where(
                MemoryRecord.xyz_x.isnot(None)
            ).limit(200)
            if user_uuid:
                stmt = stmt.where(MemoryRecord.user_id == user_uuid)
            if session_uuid:
                stmt = stmt.where(MemoryRecord.chat_id == session_uuid)
            
            result = await session.execute(stmt)
            records = result.scalars().all()
            
            for record in records:
                if record.xyz_x is not None:
                    mem_xyz = (record.xyz_x, record.xyz_y, record.xyz_z)
                    proximity = ResonanceHasher.calculate_proximity_score(query_xyz, mem_xyz)
                    
                    content = decrypt_memory_content(record.content)
                    if not content or len(content) < 10 or content.startswith("ENC2:"):
                        continue
                    
                    mem_id = str(record.id)
                    if mem_id not in all_memories:
                        all_memories[mem_id] = {
                            "id": mem_id,
                            "content": content,
                            "type": record.source or "memory",
                            "hash": record.hash,
                            "xyz": [record.xyz_x, record.xyz_y, record.xyz_z],
                            "proximity_score": proximity,
                            "timestamp": record.created_at.isoformat() if record.created_at else None,
                        }
                    else:
                        all_memories[mem_id]["proximity_score"] = proximity
            
            if records:
                methods_used.append("proximity")
        except Exception:
            pass
    
    # ============================================
    # METHOD 3: Resonance filtering (PRIORITY 3)
    # Uses EMBEDDING cosine similarity (semantic) instead of hash Hamming (noise)
    # ============================================
    if request.use_resonance:
        try:
            if query_embedding:
                emb_stmt = select(MemoryEmbedding).limit(200)
                if user_uuid:
                    emb_stmt = emb_stmt.where(MemoryEmbedding.user_id == user_uuid)
                if session_uuid and hasattr(MemoryEmbedding, "chat_id"):
                    emb_stmt = emb_stmt.where(MemoryEmbedding.chat_id == session_uuid)
                
                emb_result = await session.execute(emb_stmt)
                emb_records = emb_result.scalars().all()
                
                mem_embedding_map = {}
                for emb_rec in emb_records:
                    mem_embedding_map[str(emb_rec.memory_id)] = emb_rec.embedding
                
                if mem_embedding_map:
                    mem_ids_to_load = [
                        uuid.UUID(mid) for mid in mem_embedding_map.keys()
                        if mid not in all_memories
                    ]
                    if mem_ids_to_load:
                        rec_stmt = select(MemoryRecord).where(
                            MemoryRecord.id.in_(mem_ids_to_load)
                        )
                        if session_uuid:
                            rec_stmt = rec_stmt.where(MemoryRecord.chat_id == session_uuid)
                        rec_result = await session.execute(rec_stmt)
                        rec_records = rec_result.scalars().all()
                        
                        for record in rec_records:
                            content = decrypt_memory_content(record.content)
                            if not content or len(content) < 10 or content.startswith("ENC2:"):
                                continue
                            
                            mem_id = str(record.id)
                            mem_emb = mem_embedding_map.get(mem_id)
                            resonance = ResonanceHasher.calculate_resonance_from_embeddings(
                                query_embedding, mem_emb
                            ) if mem_emb else 0.0
                            
                            if mem_id not in all_memories:
                                all_memories[mem_id] = {
                                    "id": mem_id,
                                    "content": content,
                                    "type": record.source or "memory",
                                    "hash": record.hash,
                                    "xyz": [record.xyz_x, record.xyz_y, record.xyz_z] if record.xyz_x else None,
                                    "resonance_score": resonance,
                                    "timestamp": record.created_at.isoformat() if record.created_at else None,
                                }
                            else:
                                all_memories[mem_id]["resonance_score"] = resonance
                    
                    for mem_id, mem_data in all_memories.items():
                        if mem_id in mem_embedding_map:
                            mem_emb = mem_embedding_map[mem_id]
                            mem_data["resonance_score"] = ResonanceHasher.calculate_resonance_from_embeddings(
                                query_embedding, mem_emb
                            )
                    
                    if emb_records:
                        methods_used.append("resonance_embedding")
            else:
                stmt = select(MemoryRecord).where(
                    MemoryRecord.hash.isnot(None)
                ).limit(200)
                if user_uuid:
                    stmt = stmt.where(MemoryRecord.user_id == user_uuid)
                if session_uuid:
                    stmt = stmt.where(MemoryRecord.chat_id == session_uuid)
                
                result = await session.execute(stmt)
                records = result.scalars().all()
                
                for record in records:
                    if record.hash:
                        resonance = resonance_hasher.calculate_resonance(query_hash, record.hash)
                        
                        content = decrypt_memory_content(record.content)
                        if not content or len(content) < 10 or content.startswith("ENC2:"):
                            continue
                        
                        mem_id = str(record.id)
                        if mem_id not in all_memories:
                            all_memories[mem_id] = {
                                "id": mem_id,
                                "content": content,
                                "type": record.source or "memory",
                                "hash": record.hash,
                                "xyz": [record.xyz_x, record.xyz_y, record.xyz_z] if record.xyz_x else None,
                                "resonance_score": resonance,
                                "timestamp": record.created_at.isoformat() if record.created_at else None,
                            }
                        else:
                            all_memories[mem_id]["resonance_score"] = resonance
                
                if records:
                    methods_used.append("resonance_hash_legacy")
        except Exception:
            pass
    
    # ============================================
    # METHOD 4: RAG Semantic Search (ALWAYS RUN)
    # RAG has the highest hybrid weight (0.30) — it MUST always run
    # to provide semantic similarity scores for proper ranking.
    # ============================================
    if request.use_rag_fallback:
        try:
            if query_embedding:
                pgvector_results = await pgvector_search.search_similar(
                    session=session,
                    query_embedding=query_embedding,
                    user_id=request.user_id,
                    limit=request.limit * 2,
                )
                
                for r in pgvector_results:
                    if not r.content or len(r.content) < 10:
                        continue
                    
                    mem_id = r.memory_id
                    if mem_id not in all_memories:
                        all_memories[mem_id] = {
                            "id": mem_id,
                            "content": r.content,
                            "type": "memory",
                            "hash": r.hash,
                            "xyz": list(r.xyz) if r.xyz else None,
                            "rag_score": r.similarity,
                            "resonance_score": r.resonance_score or 0.0,
                            "timestamp": None,
                        }
                    else:
                        all_memories[mem_id]["rag_score"] = r.similarity
                
                if pgvector_results:
                    methods_used.append("rag_semantic")
        except Exception:
            pass
    
    # ============================================
    # SHARED AGENT MEMORY (collective): what this agent learned across all of its users.
    # Records with this agent_hash and no user; general knowledge only (enforced at ingest).
    # ============================================
    if request_agent and query_embedding:
        try:
            shared = await pgvector_search.search_similar(
                session=session,
                query_embedding=query_embedding,
                agent_hash=request_agent,
                require_user_id_null=True,
                limit=request.limit,
            )
            for r in shared:
                if not r.content or len(r.content) < 10 or r.memory_id in all_memories:
                    continue
                all_memories[r.memory_id] = {
                    "id": r.memory_id, "content": r.content, "type": "shared", "scope": "shared",
                    "hash": r.hash, "xyz": list(r.xyz) if r.xyz else None,
                    "rag_score": r.similarity, "resonance_score": r.resonance_score or 0.0, "timestamp": None,
                }
            if shared:
                methods_used.append("agent_shared")
        except Exception as e:
            logger.debug("Shared agent recall skipped: %s", e)

    # ============================================
    # METHOD 5: BM25 full-text search (keyword matching)
    # ============================================
    try:
        bm25_results = await pgvector_search.search_bm25(
            session=session,
            query=request.query,
            user_id=request.user_id,
            limit=request.limit * 2,
        )
        for r in bm25_results:
            if not r.content or len(r.content) < 10:
                continue
            mem_id = r.memory_id
            if mem_id not in all_memories:
                all_memories[mem_id] = {
                    "id": mem_id,
                    "content": r.content,
                    "type": "memory",
                    "hash": r.hash,
                    "xyz": list(r.xyz) if r.xyz else None,
                    "bm25_score": r.similarity,
                    "resonance_score": r.resonance_score or 0.0,
                    "timestamp": None,
                }
            else:
                all_memories[mem_id]["bm25_score"] = r.similarity
        if bm25_results:
            methods_used.append("bm25_fulltext")
    except Exception:
        pass

    # ============================================
    # METHOD 6: Temporal search (time-based queries)
    # ============================================
    try:
        from .services.temporal_memory import extract_temporal_memories
        temporal_results = await extract_temporal_memories(
            session=session,
            user_id=request.user_id,
            query=request.query,
            limit=request.limit,
        )
        for mem in temporal_results:
            mem_id = mem.get("id")
            if mem_id and mem_id not in all_memories:
                all_memories[mem_id] = {
                    "id": mem_id,
                    "content": mem["content"],
                    "type": "temporal",
                    "hash": None,
                    "xyz": None,
                    "rag_score": 0.5,
                    "resonance_score": 0.0,
                    "timestamp": mem.get("timestamp"),
                }
        if temporal_results:
            methods_used.append("temporal")
    except Exception:
        pass

    # ============================================
    # HYBRID RANKING with all scores
    # ============================================
    from .services.hybrid_memory_ranker import rank_memories
    
    # Session scope filter: drop any memory not in the current chat session
    if session_uuid and all_memories:
        try:
            mem_uuids = []
            for mid in all_memories.keys():
                if not mid:
                    continue
                try:
                    mem_uuids.append(uuid.UUID(mid))
                except (ValueError, TypeError):
                    continue
            if mem_uuids:
                scope_stmt = select(MemoryRecord.id).where(
                    MemoryRecord.id.in_(mem_uuids),
                    MemoryRecord.chat_id == session_uuid,
                )
                scope_result = await session.execute(scope_stmt)
                allowed_ids = {str(row[0]) for row in scope_result.all()}
                all_memories = {
                    mid: m for mid, m in all_memories.items()
                    if mid in allowed_ids
                }
        except Exception:
            pass

    # ============================================
    # ASSOCIATIVE RECALL (RFC-0002 Wave 3c mesh): pull in memories strongly wired
    # to the current best hits, even if direct cosine/gravity missed them.
    # ============================================
    try:
        if user_uuid and all_memories:
            # Seeds are only STRONG hits — so a weak-but-mesh-linked candidate
            # (which would otherwise also be a seed and get self-excluded) can be
            # rescued as their neighbor.
            ranked_by_rag = sorted(
                all_memories.values(),
                key=lambda m: float(m.get("rag_score", 0.0) or 0.0),
                reverse=True,
            )
            strong = [m for m in ranked_by_rag if float(m.get("rag_score", 0.0) or 0.0) >= 0.5]
            seeds = (strong or ranked_by_rag[:1])[:3]
            seed_ids = [s["id"] for s in seeds if s.get("id")]
            # exclude only the seeds — a neighbor already weakly present must still
            # get its assoc_weight so the relevance gate keeps it.
            neighbors = await hash_sphere_mesh.associative_neighbors(
                session, user_uuid=user_uuid, seed_ids=seed_ids, limit=5,
            )
            if neighbors:
                wmap = dict(neighbors)
                # tag existing weak candidates that are mesh-neighbors
                for mid, w in neighbors:
                    if mid in all_memories:
                        all_memories[mid]["assoc_weight"] = max(
                            float(all_memories[mid].get("assoc_weight", 0.0) or 0.0), w)
                # fetch + add neighbors not currently in the pool
                missing = [uuid.UUID(nid) for nid, _ in neighbors if nid not in all_memories]
                if missing:
                    nrows = await session.execute(
                        select(MemoryRecord).where(MemoryRecord.id.in_(missing))
                    )
                    for rec in nrows.scalars().all():
                        content = decrypt_memory_content(rec.content)
                        if not content or len(content) < 10:
                            continue
                        mid = str(rec.id)
                        all_memories[mid] = {
                            "id": mid,
                            "content": content,
                            "type": rec.source or "memory",
                            "hash": rec.hash,
                            "xyz": [rec.xyz_x, rec.xyz_y, rec.xyz_z] if rec.xyz_x is not None else None,
                            "rag_score": 0.0,
                            "resonance_score": 0.0,
                            "assoc_weight": wmap.get(mid, 0.0),
                            "timestamp": rec.created_at.isoformat() if rec.created_at else None,
                        }
                methods_used.append("associative_mesh")
    except Exception as e:
        logger.debug("Associative recall skipped: %s", e)

    # ============================================
    # FACTS (Mem0-level precision, #3): inject the user's distilled atomic facts
    # as candidates. They answer identity/attribute questions precisely and cover
    # concept gaps cosine misses (e.g. "family" → "the user's child is Lily").
    # Facts have no embedding/12-D core — they rely on the cross-encoder rerank.
    # ============================================
    try:
        if user_uuid:
            # Facts relevant to THIS question (full-text OR match, ranked), not just the most
            # confident ones: a real user has thousands of facts and nearly all have confidence 1.0.
            tsq = _fact_tsquery(request.query)
            fact_rows = []
            if tsq:
                tsv = func.to_tsvector("english", MemoryFact.fact)
                q = func.to_tsquery("english", tsq)
                frows = await session.execute(
                    select(MemoryFact).where(
                        MemoryFact.user_id == user_uuid,
                        MemoryFact.status.in_(["active", "superseded"]),   # past values answer "as of" questions
                        tsv.op("@@")(q),
                        *([or_(MemoryFact.agent_hash.is_(None), MemoryFact.agent_hash == request_agent)]
                          if request_agent else []),
                    ).order_by(func.ts_rank(tsv, q).desc(), MemoryFact.confidence.desc()).limit(20)
                )
                fact_rows = frows.scalars().all()
            injected = 0
            new_facts = []
            for f in fact_rows:
                if not f.fact or len(f.fact) < 4:
                    continue
                fid = f"fact_{f.id}"
                if fid in all_memories:
                    continue
                all_memories[fid] = {
                    "id": fid,
                    "content": _fact_with_time(f),
                    "type": "fact",
                    "fts_match": True,   # chosen by a word match with the question: already relevant
                    "hash": f.fact_hash,
                    "rag_score": 0.0,
                    "resonance_score": 0.0,
                    "is_fact": True,
                    "timestamp": f.created_at.isoformat() if f.created_at else None,
                    "source_memory_id": str(f.memory_id) if f.memory_id else None,
                }
                new_facts.append(all_memories[fid])
                injected += 1
            await _date_facts_from_sources(session, new_facts)
            if injected:
                methods_used.append("facts")
            # Profiles (written by the memory caretaker): the subject's summary when it comes up in the question
            from .memory_caretaker import MemoryProfile
            ql = f" {(request.query or '').lower()} "
            for p in (await session.execute(select(MemoryProfile).where(MemoryProfile.user_id == user_uuid))).scalars().all():
                ent = (p.entity or "").lower()
                mine = ent == "user" and any(w in ql for w in (" i ", " me ", " my ", " i'm ", " myself "))
                if mine or (ent and ent != "user" and ent in ql):
                    all_memories[f"profile_{p.id}"] = {"id": f"profile_{p.id}", "content": f"Profile of {p.entity}: {p.text}",
                                                       "type": "fact", "is_fact": True, "fts_match": True, "rag_score": 0.0,
                                                       "resonance_score": 0.0, "timestamp": p.updated_at.isoformat() if p.updated_at else None}
    except Exception as e:
        logger.warning("Fact injection skipped: %s", e)

    # Time: a question that names a time ("a year ago", "yesterday", "in November", "last week") brings in the
    # memories from that window directly, even if they share no words with the question.
    try:
        _ti = temporal_query.parse(request.query, as_of_dt)
        if _ti.window and user_uuid:
            _lo, _hi = _ti.window
            _q = select(MemoryRecord).where(MemoryRecord.user_id == user_uuid, MemoryRecord.created_at >= _lo,
                                            MemoryRecord.created_at < _hi)
            if session_uuid:
                _q = _q.where(MemoryRecord.chat_id == session_uuid)
            for r in (await session.execute(_q.order_by(MemoryRecord.created_at.desc()).limit(25))).scalars().all():
                mid = str(r.id)
                if mid not in all_memories:
                    from .services.memory_encryption import decrypt_memory_content as _dec
                    all_memories[mid] = {"id": mid, "content": _dec(r.content) if r.content else "", "rag_score": 0.0,
                                         "resonance_score": 0.0, "timestamp": r.created_at.isoformat() if r.created_at else None,
                                         "hash": r.hash, "time_window_candidate": True}
            methods_used.append("time_window")
    except Exception as e:
        logger.warning("Time-window recall skipped: %s", e)

    # Agent scope filter (covers every recall path above: cosine, BM25, proximity, mesh).
    if request_agent and all_memories:
        try:
            record_ids = []
            for mid in all_memories:
                try:
                    record_ids.append(uuid.UUID(mid))
                except (ValueError, TypeError):
                    continue  # facts ("fact_…") are scoped in their own query
            if record_ids:
                rows = await session.execute(
                    select(MemoryRecord.id).where(
                        MemoryRecord.id.in_(record_ids),
                        MemoryRecord.agent_hash.isnot(None),
                        MemoryRecord.agent_hash != request_agent,
                    )
                )
                foreign = {str(r[0]) for r in rows.all()}
                if foreign:
                    all_memories = {k: v for k, v in all_memories.items() if k not in foreign}
        except Exception as e:
            # Fail closed: without a working scope check, keep only facts (already scoped).
            logger.warning("Agent scope filter failed, returning facts only: %s", e)
            all_memories = {k: v for k, v in all_memories.items() if str(k).startswith("fact_")}

    # Dates + metadata for every recalled record: several recall paths (cosine, BM25, shared) don't
    # carry them, and without the date the caller can't reason about time ("when", "before", "how long ago").
    try:
        need = []
        for mid, m in all_memories.items():
            if m.get("timestamp") and "metadata" in m:
                continue
            try:
                need.append(uuid.UUID(mid))
            except (ValueError, TypeError):
                continue
        if need:
            rows = await session.execute(
                select(MemoryRecord.id, MemoryRecord.created_at, MemoryRecord.extra_metadata)
                .where(MemoryRecord.id.in_(need))
            )
            for rid, created, meta in rows.all():
                m = all_memories.get(str(rid))
                if m is None:
                    continue
                if not m.get("timestamp") and created:
                    m["timestamp"] = created.isoformat()
                if "metadata" not in m and isinstance(meta, dict):
                    m["metadata"] = meta
    except Exception as e:
        logger.debug("Date/metadata fill skipped: %s", e)

    memories_list = list(all_memories.values())

    # ============================================
    # HASH SPHERE PRIMARY RANKING — 12-D gravity (RFC-0002 Wave 1)
    # Candidates were recalled by cosine+BM25 (the floor); the hash sphere now
    # does the real ranking: gravity = exp(-β·||q_core - m_core||²) in 12-D.
    # ============================================
    q_axes = None
    try:
        await hash_sphere_model.ensure_built(embeddings_generator)
        q_axes = await hash_sphere_model.axes_for_text(request.query, embeddings_generator)
    except Exception:
        q_axes = None
    query_core = encode_core(request.query, embedding=query_embedding, axes=q_axes)
    query_metric = query_core.metric_vector()
    candidate_ids = []
    for m in memories_list:
        try:
            candidate_ids.append(uuid.UUID(m["id"]))
        except (ValueError, TypeError, KeyError):
            continue
    core_by_id: Dict[str, list] = {}
    if candidate_ids:
        try:
            core_rows = await session.execute(
                select(MemoryRecord.id, MemoryRecord.hash_sphere_coords).where(
                    MemoryRecord.id.in_(candidate_ids)
                )
            )
            for row in core_rows:
                mv = core_from_stored(row[1])
                if mv is not None:
                    core_by_id[str(row[0])] = mv
        except Exception as e:
            logger.warning("Hash-sphere core fetch failed: %s", e)
    # Live gravity field (Wave 3b): wells the query falls into pull nearby memories up.
    wells = []
    try:
        wells = await hash_sphere_anchors.gravity_boosts(
            session,
            user_uuid=user_uuid,
            agent_hash=getattr(request, "agent_hash", None),
            query_core_metric=query_metric,
        )
    except Exception as e:
        logger.debug("Anchor gravity_boosts skipped: %s", e)

    # Long memories: their pieces have their own points; gravity takes the memory's closest point to the question.
    pieces_by_id: Dict[str, list] = {}
    try:
        from .memory_pieces import piece_cores
        pieces_by_id = await piece_cores(session, candidate_ids)
    except Exception as e:
        logger.debug("piece cores skipped: %s", e)

    gravity_hits = 0
    for mem in memories_list:
        mv = core_by_id.get(mem.get("id"))
        if mv is not None:
            g = hs_gravity(query_metric, mv)
            for pv in pieces_by_id.get(mem.get("id"), []):
                pg = hs_gravity(query_metric, pv)
                if pg > g:
                    g, mv = pg, pv      # the piece is closer: its point (and well) count
            # Anchor pull: if the memory sits in a well the query also falls into,
            # add a fraction of that well's weight (dense/important regions surface).
            if wells:
                pull = max((w["weight"] * hs_gravity(mv, w["core"])) for w in wells)
                g = min(1.0, g + 0.3 * pull)
            mem["gravity_score"] = g
            gravity_hits += 1
        else:
            mem["gravity_score"] = 0.0
    if gravity_hits:
        methods_used.append("hash_sphere_gravity")
    if wells:
        methods_used.append("anchor_field")

    # CROSS-ENCODER precision rerank over the candidate pool — the sharpest
    # relevance signal (joint query-memory encoding). Bounded to cap latency.
    try:
        # The pool must be the STRONGEST candidates, not the first ones inserted: earlier recall
        # methods (keyword anchors, 3-D proximity) can add dozens of weak candidates before cosine
        # runs, which used to push the best semantic matches out of the pool entirely (they then got
        # rerank 0 while noise was normalized up to 1.0). Pool = top cosine ∪ top BM25 ∪ facts.
        def _top(key, n):
            ranked = sorted((m for m in memories_list if float(m.get(key, 0.0) or 0.0) > 0),
                            key=lambda m: float(m.get(key, 0.0) or 0.0), reverse=True)
            return ranked[:n]
        pool, seen = [], set()
        for m in _top("rag_score", 30) + _top("bm25_score", 10) + [m for m in memories_list if m.get("is_fact")][:10]:
            if id(m) not in seen:
                seen.add(id(m))
                pool.append(m)
        if not pool:
            pool = memories_list[:45]
        docs = [m.get("content", "") or "" for m in pool]
        rr = await reranker.rerank_scores(request.query, docs)
        if rr:
            # ms-marco scores order correctly but are tiny in absolute terms for
            # short first-person text. Normalize within the pool (best → 1.0) so it
            # CO-LEADS ranking with cosine (it helps when confident, doesn't hurt
            # when flat). Not solely authoritative — the model is imperfect here.
            raw_max = max(rr)
            if raw_max > 0:
                for m, s in zip(pool, rr):
                    m["rerank_raw"] = s
                    m["rerank_score"] = s / raw_max
                methods_used.append("cross_encoder")
    except Exception as e:
        logger.debug("Rerank skipped: %s", e)

    # Normalize BM25 scores to 0-1 range
    raw_bm25 = [m.get("bm25_score", 0.0) for m in memories_list]
    max_bm25 = max(raw_bm25) if raw_bm25 else 1.0
    max_bm25 = max(max_bm25, 0.001)
    
    for mem in memories_list:
        if "rag_score" not in mem:
            mem["rag_score"] = 0.0
        if "resonance_score" not in mem:
            mem["resonance_score"] = 0.0
        
        mem["bm25_score"] = mem.get("bm25_score", 0.0) / max_bm25
        
        if "recency_score" not in mem:
            if mem.get("timestamp"):
                try:
                    ts = datetime.fromisoformat(mem["timestamp"].replace('Z', '+00:00'))
                    age_days = ((as_of_dt if as_of_dt.tzinfo else as_of_dt.replace(tzinfo=timezone.utc))
                                .astimezone(ts.tzinfo or timezone.utc) - ts).days
                    mem["recency_score"] = np.exp(-age_days / 30.0)
                except Exception:
                    mem["recency_score"] = 0.5
            else:
                mem["recency_score"] = 0.5
    
    ranked_memories = rank_memories(memories_list)

    # TIME-AWARE RANKING: resolve time expressions against the question date and favor memories in
    # the window it points at; for "currently/latest" questions order relevant memories newest-first,
    # for "first/originally" oldest-first (knowledge updates, first occurrences).
    try:
        intent = temporal_query.parse(request.query, as_of_dt)
        if intent.any and ranked_memories:
            def _ts(m):
                try:
                    t = datetime.fromisoformat(str(m.get("timestamp")).replace("Z", "+00:00"))
                    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
                except (ValueError, TypeError):
                    return None
            relevant = [m for m in ranked_memories[:40] if _ts(m) is not None]
            if intent.window:
                lo, hi = intent.window
                for m in [x for x in ranked_memories[:300] if _ts(x) is not None]:   # every candidate, incl. window ones
                    if not (lo <= _ts(m) < hi):
                        # the user named a time: memories from other times step back (still there if nothing fits)
                        m["hybrid_score"] = float(m.get("hybrid_score", 0.0)) * TIME_OUTSIDE_FACTOR
                        continue
                    if lo <= _ts(m) < hi:
                        # in the window the question points at: a real signal, added (a memory sharing no words with
                        # "what did we talk about a year ago" still has to surface)
                        m["hybrid_score"] = float(m.get("hybrid_score", 0.0)) * (1.0 + TIME_WINDOW_BOOST) + TIME_WINDOW_ADD
                        m["in_time_window"] = True
            if (intent.latest or intent.earliest) and len(relevant) > 1:
                order = sorted(relevant, key=_ts, reverse=intent.latest)
                for rank, m in enumerate(order):
                    m["hybrid_score"] = float(m.get("hybrid_score", 0.0)) * (
                        1.0 + TIME_ORDER_BOOST * (1.0 - rank / (len(order) - 1)))
            ranked_memories.sort(key=lambda m: float(m.get("hybrid_score", 0.0) or 0.0), reverse=True)
            methods_used.append("temporal")
    except Exception as e:
        logger.debug("Temporal ranking skipped: %s", e)

    # ============================================
    # MULTI-HOP KNOWLEDGE GRAPH (GAP 3): from the top query-relevant facts, traverse
    # the fact graph to pull in CONNECTED facts single-shot retrieval can't reach
    # (e.g. daughter→Lily→grade→kindergarten). This is the OMEGA/Hindsight capability.
    # ============================================
    try:
        if user_uuid and "facts" in methods_used:
            seed_dicts = [m for m in ranked_memories[:8] if m.get("is_fact") and not m.get("is_graph")]
            seed_ids = []
            for m in seed_dicts:
                try:
                    seed_ids.append(uuid.UUID(str(m["id"]).replace("fact_", "")))
                except (ValueError, TypeError, KeyError):
                    continue
            if seed_ids:
                srows = await session.execute(select(MemoryFact).where(MemoryFact.id.in_(seed_ids)))
                seeds = list(srows.scalars().all())
                connected = await hash_sphere_graph.traverse(
                    session, user_uuid=user_uuid, seed_facts=seeds,
                )
                base = max((float(m.get("hybrid_score", 0.0) or 0.0) for m in seed_dicts), default=0.6)
                touched = 0
                for f, hop in connected:
                    if request_agent and f.agent_hash and f.agent_hash != request_agent:
                        continue  # another agent's fact
                    fid = f"fact_{f.id}"
                    graph_score = base * (0.7 ** hop)  # elevated: connected to a top seed
                    existing = all_memories.get(fid)
                    if existing is not None:
                        # BOOST an already-present connected fact (the multi-hop answer)
                        if graph_score > float(existing.get("hybrid_score", 0.0) or 0.0):
                            existing["hybrid_score"] = graph_score
                        existing["is_graph"] = True
                        existing["hop"] = hop
                        touched += 1
                    else:
                        entry = {
                            "id": fid, "content": _fact_with_time(f), "type": "fact",
                            "is_fact": True, "is_graph": True, "hop": hop,
                            "rag_score": 0.0, "gravity_score": 0.0,
                            "hybrid_score": graph_score,
                            "timestamp": f.created_at.isoformat() if f.created_at else None,
                            "source_memory_id": str(f.memory_id) if f.memory_id else None,
                        }
                        await _date_facts_from_sources(session, [entry])
                        all_memories[fid] = entry
                        ranked_memories.append(entry)
                        touched += 1
                if touched:
                    methods_used.append("knowledge_graph")
                    ranked_memories.sort(key=lambda m: float(m.get("hybrid_score", 0.0) or 0.0), reverse=True)
    except Exception as e:
        logger.debug("Knowledge-graph expansion skipped: %s", e)

    # Relevance floor (RFC-0002): hash sphere is PRIMARY, RAG is the fallback floor.
    # Keep a memory if its 12-D gravity clears the gravity floor OR (fallback) its
    # RAG cosine clears min_score. This drops true noise while letting either the
    # brain (gravity) or the floor (cosine) admit a memory. XYZ/proximity and the
    # unbounded resonance-function column are never used as gates.
    GRAVITY_FLOOR = float(os.getenv("MIN_GRAVITY_SCORE", "0.12"))
    have_gravity = "hash_sphere_gravity" in methods_used
    have_rag = "rag_semantic" in methods_used
    have_rerank = "cross_encoder" in methods_used
    RERANK_FLOOR = float(os.getenv("MIN_RERANK_SCORE", "0.5"))
    if have_gravity or have_rerank or (min_score and min_score > 0 and have_rag):
        ranked_memories = [
            m for m in ranked_memories
            if (have_rerank and float(m.get("rerank_score", 0.0) or 0.0) >= RERANK_FLOOR)
            or (have_gravity and float(m.get("gravity_score", 0.0) or 0.0) >= GRAVITY_FLOOR)
            or (have_rag and float(m.get("rag_score", 0.0) or 0.0) >= (min_score or 0.0))
            or float(m.get("assoc_weight", 0.0) or 0.0) >= 0.2  # associative-mesh hit
            or bool(m.get("is_graph"))  # multi-hop knowledge-graph fact
            or bool(m.get("fts_match"))  # a fact matching the question's words (carries its time range)
            or bool(m.get("in_time_window"))  # from the time the question asks about ("a month ago", "yesterday")
        ]

    # Session scope, final pass: mesh, facts and knowledge-graph recall run after the early filter, so
    # re-check everything here. A fact belongs to the chat of the memory it was distilled from.
    # Fails closed: if the check errors, a scoped request returns nothing rather than other chats.
    if session_uuid and ranked_memories:
        try:
            def _src(m):
                return m.get("source_memory_id") if m.get("is_fact") else m.get("id")
            ids = []
            for m in ranked_memories:
                try:
                    ids.append(uuid.UUID(str(_src(m))))
                except (ValueError, TypeError):
                    continue
            allowed = set()
            if ids:
                rows = await session.execute(select(MemoryRecord.id).where(
                    MemoryRecord.id.in_(ids), MemoryRecord.chat_id == session_uuid))
                allowed = {str(r[0]) for r in rows.all()}
            ranked_memories = [m for m in ranked_memories if str(_src(m)) in allowed]
        except Exception as e:
            logger.warning("Session scope check failed, returning no memories: %s", e)
            ranked_memories = []

    top_memories = ranked_memories[:request.limit]

    # Self-organizing mesh (Wave 3c): co-retrieved memories wire together.
    try:
        if user_uuid and len(top_memories) >= 2:
            await hash_sphere_mesh.reinforce_coretrieval(
                session,
                user_uuid=user_uuid,
                org_uuid=(uuid.UUID(request.org_id) if getattr(request, "org_id", None) else None),
                agent_hash=getattr(request, "agent_hash", None),
                memory_ids=[m["id"] for m in top_memories if m.get("id")],
            )
    except Exception as e:
        logger.debug("Mesh reinforce skipped: %s", e)

    response_memories = []
    for mem in top_memories:
        response_memories.append(HashSphereMemory(
            id=mem["id"],
            content=mem["content"],
            type=mem.get("type", "memory"),
            hash=mem.get("hash"),
            xyz=mem.get("xyz"),
            hybrid_score=mem.get("hybrid_score", 0.0),
            rag_score=mem.get("rag_score", 0.0),
            resonance_score=mem.get("resonance_score", 0.0),
            proximity_score=mem.get("proximity_score", 0.0),
            anchor_score=mem.get("anchor_score", 0.0),
            recency_score=mem.get("recency_score", 0.0),
            anchor_energy=mem.get("anchor_energy", 0.0),
            resonance_function_score=mem.get("resonance_function_score", 0.0),
            magnetic_score=mem.get("magnetic_score", 0.0),
            gravity_force=mem.get("gravity_score", 0.0),  # 12-D hash-sphere gravity
            timestamp=mem.get("timestamp"),
            metadata=mem.get("metadata"),
        ))
    
    extraction_time = (time.perf_counter() - start_time) * 1000

    # ============================================
    # CONFIDENCE GATE (RFC-0002 Wave 3)
    # The hash sphere is confident when the top memory sits in a strong gravity
    # well AND/OR has high semantic (RAG) corroboration. When confident, the
    # caller can answer directly from memory with NO LLM call ("no-LLM recall").
    # Blend: gravity is primary, RAG corroborates.
    # ============================================
    confidence = 0.0
    if response_memories:
        top = response_memories[0]
        top_gravity = float(top.gravity_force or 0.0)
        top_rag = float(top.rag_score or 0.0)
        # The cross-encoder fixes WHICH memory is #1 (ordering); cosine gives the
        # absolute grounding for HOW confident we are. rag leads, gravity corroborates.
        confidence = round(0.6 * top_rag + 0.4 * top_gravity, 4)
    conf_threshold = float(os.getenv("MEMORY_CONFIDENCE_THRESHOLD", "0.55"))
    answer_from_memory = confidence >= conf_threshold

    # Evidence ledger (Wave 4b): on a confident recall, hash the (query, memories,
    # weights) that justified it and anchor on-chain as verifiable provenance.
    evidence_hash_val = None
    if answer_from_memory and response_memories:
        weighted = [(m.id, float(m.hybrid_score or 0.0)) for m in response_memories]
        evidence_hash_val = hash_sphere_chain.evidence_hash(query_hash, weighted)

    return HashSphereExtractResponse(
        memories=response_memories,
        query=request.query,
        query_hash=query_hash,
        query_xyz=list(query_xyz),
        query_resonance=query_resonance,
        total_found=len(response_memories),
        extraction_methods_used=methods_used,
        extraction_time_ms=extraction_time,
        confidence=confidence,
        answer_from_memory=answer_from_memory,
        evidence_hash=evidence_hash_val,
    )


@hash_sphere_router.post("/hash-sphere/hash", response_model=HashResponse)
async def hash_text(request: HashRequest):
    """Hash text using Hash Sphere."""
    hash_value = resonance_hasher.hash_text(request.text, request.context)
    energy = resonance_hasher._calculate_energy(request.text)
    spin = resonance_hasher._calculate_spin(request.text)
    anchors = resonance_hasher.extract_anchors(request.text)
    xyz = resonance_hasher.to_xyz(hash_value)
    
    return HashResponse(
        hash=hash_value,
        energy_score=energy,
        spin_score=spin,
        anchors=anchors,
        xyz=list(xyz)
    )


@hash_sphere_router.post("/hash-sphere/resonance", response_model=ResonanceResponse)
async def calculate_resonance(request: ResonanceRequest):
    """Calculate resonance between two hashes."""
    resonance = resonance_hasher.calculate_resonance(request.hash1, request.hash2)
    boosted = resonance_hasher.magnetic_pull(resonance)
    
    return ResonanceResponse(
        resonance_score=resonance,
        boosted_score=boosted,
        hash1=request.hash1,
        hash2=request.hash2
    )


@hash_sphere_router.post("/hash-sphere/anchors", response_model=AnchorResponse)
async def create_anchor(
    request: AnchorCreateRequest,
    req: Request,
    session: AsyncSession = Depends(get_session),
):
    """Create a memory anchor."""
    raw_user_id = req.headers.get("x-user-id")
    raw_org_id = req.headers.get("x-org-id")

    user_uuid: Optional[uuid.UUID] = None
    org_uuid: Optional[uuid.UUID] = None
    try:
        if raw_user_id:
            user_uuid = uuid.UUID(raw_user_id)
    except Exception:
        user_uuid = None
    try:
        if raw_org_id:
            org_uuid = uuid.UUID(raw_org_id)
    except Exception:
        org_uuid = None
    
    anchor_hash = resonance_hasher.hash_text(request.anchor_text, request.context)
    xyz = resonance_hasher.to_xyz(anchor_hash)
    anchor_id = str(uuid.uuid4())
    
    record = MemoryRecord(
        id=uuid.UUID(anchor_id),
        user_id=user_uuid,
        org_id=org_uuid,
        source="anchor",
        content=request.anchor_text,
        hash=anchor_hash,
        xyz_x=xyz[0] if xyz else None,
        xyz_y=xyz[1] if xyz else None,
        xyz_z=xyz[2] if xyz else None,
        resonance_score=request.importance_score,
        extra_metadata={
            "type": "anchor",
            "hash": anchor_hash,
            "context": request.context or "",
            "importance_score": request.importance_score,
            "anchor_type": "chat",
        }
    )
    session.add(record)
    await session.commit()
    await session.refresh(record)
    
    return AnchorResponse(
        id=anchor_id,
        anchor_text=request.anchor_text,
        anchor_hash=anchor_hash,
        context=request.context or "",
        importance_score=request.importance_score,
        user_id=str(record.user_id) if record.user_id else (raw_user_id or None),
        xyz_x=record.xyz_x,
        xyz_y=record.xyz_y,
        xyz_z=record.xyz_z,
        anchor_type=record.extra_metadata.get("anchor_type") if record.extra_metadata else None,
        resonance_score=record.resonance_score,
        created_at=record.created_at.isoformat() if record.created_at else None,
    )


@hash_sphere_router.get("/hash-sphere/anchors", response_model=List[AnchorResponse])
async def list_anchors(
    user_id: Optional[str] = None,
    limit: int = 2000,
    req: Request = None,
    session: AsyncSession = Depends(get_session),
):
    """List memory anchors."""
    if not user_id and req:
        user_id = req.headers.get("x-user-id")

    user_uuid: Optional[uuid.UUID] = None
    try:
        if user_id:
            user_uuid = uuid.UUID(user_id)
    except Exception:
        user_uuid = None

    stmt = select(MemoryRecord).order_by(MemoryRecord.created_at.desc()).limit(limit)
    
    if user_uuid:
        stmt = stmt.where(MemoryRecord.user_id == user_uuid)
    
    result = await session.execute(stmt)
    records = result.scalars().all()
    
    return [
        AnchorResponse(
            id=str(r.id),
            anchor_text=(decrypt_memory_content(r.content) if r.content else "")[:100],
            anchor_hash=r.hash or (r.extra_metadata.get("hash", "") if r.extra_metadata else ""),
            context=decrypt_memory_content(r.content) if r.content else "",
            importance_score=r.meaning_score if r.meaning_score is not None else (r.extra_metadata.get("importance_score", 0.5) if r.extra_metadata else 0.5),
            user_id=str(r.user_id) if r.user_id else None,
            xyz_x=r.xyz_x,
            xyz_y=r.xyz_y,
            xyz_z=r.xyz_z,
            anchor_type=r.source or (r.extra_metadata.get("anchor_type") if r.extra_metadata else None),
            resonance_score=r.resonance_score,
            created_at=r.created_at.isoformat() if r.created_at else None,
            sphere_r=r.sphere_r,
            sphere_phi=r.sphere_phi,
            sphere_theta=r.sphere_theta,
            normalized_resonance=r.normalized_resonance,
            anchor_energy=r.anchor_energy,
            spin_x=r.spin_x,
            spin_y=r.spin_y,
            spin_z=r.spin_z,
            spin_magnitude=r.spin_magnitude,
            meaning_score=r.meaning_score,
            intensity_score=r.intensity_score,
            sentiment_score=r.sentiment_score,
            meaning_hash=r.meaning_hash,
            energy_hash=r.energy_hash,
            spin_hash=r.spin_hash,
            universe_id=r.universe_id,
            cluster_name=r.cluster_name,
        )
        for r in records
    ]


@hash_sphere_router.post("/hash-sphere/search", response_model=List[AnchorResponse])
async def search_anchors(
    request: AnchorSearchRequest,
    req: Request = None,
    session: AsyncSession = Depends(get_session),
):
    """Search anchors by resonance."""
    search_user_id = request.user_id
    if not search_user_id and req:
        search_user_id = req.headers.get("x-user-id")

    search_user_uuid: Optional[uuid.UUID] = None
    try:
        if search_user_id:
            search_user_uuid = uuid.UUID(search_user_id)
    except Exception:
        search_user_uuid = None

    stmt = select(MemoryRecord).where(MemoryRecord.source == "anchor")
    if search_user_uuid:
        stmt = stmt.where(MemoryRecord.user_id == search_user_uuid)
    result = await session.execute(stmt)
    records = result.scalars().all()

    record_map: Dict[str, MemoryRecord] = {str(r.id): r for r in records}
    
    anchors = [
        {
            "id": str(r.id),
            "text": r.content,
            "hash": r.hash or (r.extra_metadata.get("hash", "") if r.extra_metadata else ""),
            "context": r.extra_metadata.get("context", "") if r.extra_metadata else "",
            "importance_score": r.extra_metadata.get("importance_score", 0.5) if r.extra_metadata else 0.5
        }
        for r in records
    ]
    
    ranked = memory_anchor_service.rank_by_resonance(request.query, anchors, request.limit)
    
    responses: List[AnchorResponse] = []
    for a in ranked:
        r = record_map.get(a["id"])
        responses.append(
            AnchorResponse(
                id=a["id"],
                anchor_text=a["text"],
                anchor_hash=a["hash"],
                context=a["context"],
                importance_score=a["importance_score"],
                user_id=str(r.user_id) if r and r.user_id else None,
                xyz_x=r.xyz_x if r else None,
                xyz_y=r.xyz_y if r else None,
                xyz_z=r.xyz_z if r else None,
                anchor_type=r.extra_metadata.get("anchor_type") if (r and r.extra_metadata) else None,
                resonance_score=r.resonance_score if r else None,
                created_at=r.created_at.isoformat() if (r and r.created_at) else None,
            )
        )

    return responses


# ============================================
# ARCHIVE ENDPOINTS
# Hash Sphere is immutable - use archive to hide anchors instead of delete
# ============================================

@hash_sphere_router.post("/archive/file", response_model=ArchiveResponse)
async def archive_file(
    request: ArchiveRequest,
    req: Request,
    session: AsyncSession = Depends(get_session),
):
    """Archive a file - sets is_archived=True on all anchors with this file_path.
    
    Hash Sphere is immutable - data stays but won't be loaded when archived.
    """
    user_id = req.headers.get("x-user-id")
    file_path = request.file_path
    
    if not file_path:
        return ArchiveResponse(
            success=False,
            archived_count=0,
            file_path=file_path,
            message="file_path is required"
        )
    
    stmt = select(MemoryRecord).where(
        MemoryRecord.extra_metadata.contains({"file_path": file_path})
    )
    if user_id:
        stmt = stmt.where(MemoryRecord.user_id == user_id)
    
    result = await session.execute(stmt)
    records = result.scalars().all()
    
    archived_count = 0
    for record in records:
        if record.extra_metadata:
            record.extra_metadata["is_archived"] = True
            record.extra_metadata["archived_at"] = datetime.now().isoformat()
            archived_count += 1
    
    await session.commit()
    
    return ArchiveResponse(
        success=True,
        archived_count=archived_count,
        file_path=file_path,
        message=f"Archived {archived_count} anchors for file: {file_path}"
    )


@hash_sphere_router.post("/unarchive/file", response_model=ArchiveResponse)
async def unarchive_file(
    request: ArchiveRequest,
    req: Request,
    session: AsyncSession = Depends(get_session),
):
    """Unarchive a file - sets is_archived=False to restore visibility."""
    user_id = req.headers.get("x-user-id")
    file_path = request.file_path
    
    if not file_path:
        return ArchiveResponse(
            success=False,
            archived_count=0,
            file_path=file_path,
            message="file_path is required"
        )
    
    stmt = select(MemoryRecord).where(
        MemoryRecord.extra_metadata.contains({"file_path": file_path, "is_archived": True})
    )
    if user_id:
        stmt = stmt.where(MemoryRecord.user_id == user_id)
    
    result = await session.execute(stmt)
    records = result.scalars().all()
    
    unarchived_count = 0
    for record in records:
        if record.extra_metadata:
            record.extra_metadata["is_archived"] = False
            record.extra_metadata["archived_at"] = None
            unarchived_count += 1
    
    await session.commit()
    
    return ArchiveResponse(
        success=True,
        archived_count=unarchived_count,
        file_path=file_path,
        message=f"Unarchived {unarchived_count} anchors for file: {file_path}"
    )


@hash_sphere_router.get("/archived/files")
async def list_archived_files(
    req: Request,
    session: AsyncSession = Depends(get_session),
):
    """List all archived files for the current user."""
    user_id = req.headers.get("x-user-id")
    
    stmt = select(MemoryRecord).where(
        MemoryRecord.extra_metadata.contains({"is_archived": True})
    )
    if user_id:
        stmt = stmt.where(MemoryRecord.user_id == user_id)
    
    result = await session.execute(stmt)
    records = result.scalars().all()
    
    file_paths = set()
    for record in records:
        if record.extra_metadata and record.extra_metadata.get("file_path"):
            file_paths.add(record.extra_metadata["file_path"])
    
    return {
        "archived_files": list(file_paths),
        "count": len(file_paths)
    }


# ============================================
# PUBLIC HASH SPHERE ENDPOINTS
# No authentication required - for public pages
# ============================================

@public_router.post("/hash-sphere/token", response_model=HashSphereTokenResponse)
async def get_hash_sphere_token(
    payload: HashSphereTokenRequest,
):
    """Get a Hash Sphere access token for public pages.
    
    - Owner token: unlimited memory, 30-day expiration
    - Guest token: limited memory, 1-hour expiration
    """
    import secrets
    from datetime import timedelta
    
    if payload.is_owner:
        expires_in_hours = 24 * 30
    else:
        expires_in_hours = 1
    
    expires_at = datetime.utcnow() + timedelta(hours=expires_in_hours)
    token = f"hs_{secrets.token_urlsafe(32)}"
    
    return HashSphereTokenResponse(
        token=token,
        expires_at=expires_at.isoformat(),
        expires_in_hours=expires_in_hours,
    )
