"""Pieces of long memories in the Hash Sphere.

A memory has one 12-D point, computed from its main embedding, and that embedding only reads about the first page.
A long text (a report, a pasted document) covers many topics, so each overlapping ~800-character piece also gets its
own 12-D point here:
  - recall gravity uses the memory's closest point (main or piece), so a question about page 30 pulls it in;
  - each piece joins (or starts) the gravity well of its own topic, so the document belongs to every topic it covers;
  - the memory map shows the pieces as satellite points linked to their memory.
The memory itself stays ONE record (verbatim, encrypted, sealed); pieces only hold positions and offsets, no text.
"""
from __future__ import annotations

import logging
import uuid
from typing import Dict, List, Optional

from sqlalchemy import JSON, Column, DateTime, Integer, func, select
from sqlalchemy.dialects.postgresql import UUID

from .db import Base

logger = logging.getLogger(__name__)


class MemoryPiece(Base):
    __tablename__ = "memory_pieces"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    memory_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    idx = Column(Integer, nullable=False)
    start = Column(Integer, nullable=False)        # character offset of the piece in the memory's text
    length = Column(Integer, nullable=False)
    core = Column(JSON, nullable=False)            # the piece's 12-D core (same format as hash_sphere_coords)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


async def store_pieces(session, *, record_id, user_uuid, org_uuid, agent_hash, text: str, pieces: List[str],
                       vectors: List[Optional[list]], embeddings_generator) -> int:
    """12-D cores for the pieces of one memory, and each piece's pull on the gravity field. Best-effort."""
    from .services import hash_sphere_anchors
    from .services.hash_sphere_model import hash_sphere_model
    from .services.hash_sphere_core import encode_core
    n, pos = 0, 0
    for i, (piece, vec) in enumerate(zip(pieces, vectors)):
        if vec is None:
            continue
        start = text.find(piece[:60], max(0, pos - 200))
        start = start if start >= 0 else pos
        pos = start + len(piece)
        try:
            try:
                axes = await hash_sphere_model.axes_for_text(piece, embeddings_generator)
            except Exception:
                axes = None
            core = encode_core(piece, embedding=vec, axes=axes)
            session.add(MemoryPiece(memory_id=record_id, user_id=user_uuid, idx=i, start=start, length=len(piece),
                                    core=core.to_dict()))
            try:   # the piece joins the well of its own topic (or starts one)
                await hash_sphere_anchors.reinforce(session, user_uuid=user_uuid, org_uuid=org_uuid, agent_hash=agent_hash,
                                                    memory_id=record_id, core=core)
            except Exception as e:
                logger.debug("piece anchor reinforce skipped: %s", e)
            n += 1
        except Exception as e:
            logger.info("piece %d of %s skipped: %s", i, record_id, e)
    return n


async def piece_cores(session, memory_ids: List[uuid.UUID]) -> Dict[str, List[list]]:
    """memory id -> the 11-D metric vectors of its pieces (for recall gravity)."""
    from .services.hash_sphere_core import core_from_stored
    out: Dict[str, List[list]] = {}
    if not memory_ids:
        return out
    rows = (await session.execute(select(MemoryPiece.memory_id, MemoryPiece.core).where(MemoryPiece.memory_id.in_(memory_ids)))).all()
    for mid, core in rows:
        mv = core_from_stored(core)
        if mv is not None:
            out.setdefault(str(mid), []).append(mv)
    return out


async def backfill(user_uuid) -> Dict[str, int]:
    """Pieces (search embeddings + Hash Sphere points) for a user's existing long memories that don't have them."""
    from .db import async_session
    from .models import EMBEDDING_DIM, MemoryEmbedding, MemoryRecord
    from .routers import _pieces, embeddings_generator
    from .services.memory_encryption import decrypt_memory_content
    done, made = 0, 0
    async with async_session() as s:
        have = {r for (r,) in (await s.execute(select(MemoryPiece.memory_id).where(MemoryPiece.user_id == user_uuid).distinct())).all()}
        recs = (await s.execute(select(MemoryRecord).where(MemoryRecord.user_id == user_uuid))).scalars().all()
        for r in recs:
            if r.id in have or not r.content:
                continue
            text = decrypt_memory_content(r.content)
            pieces = _pieces(text)
            if not pieces:
                continue
            vecs = await embeddings_generator.generate(pieces, task="search_document")
            vecs = [v if (v is not None and len(v) == EMBEDDING_DIM) else None for v in (vecs or [])]
            old_piece_emb = (await s.execute(select(func.count()).select_from(MemoryEmbedding).where(
                MemoryEmbedding.memory_id == r.id, MemoryEmbedding.model == "piece"))).scalar()
            if not old_piece_emb:
                for v in vecs:
                    if v is not None:
                        s.add(MemoryEmbedding(memory_id=r.id, user_id=r.user_id, org_id=r.org_id, embedding=v, model="piece"))
            made += await store_pieces(s, record_id=r.id, user_uuid=r.user_id, org_uuid=r.org_id, agent_hash=r.agent_hash,
                                       text=text, pieces=pieces, vectors=vecs, embeddings_generator=embeddings_generator)
            await s.commit()
            done += 1
    return {"memories": done, "pieces": made}
