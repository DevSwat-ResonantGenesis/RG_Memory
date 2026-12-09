"""Facts the user confirms, and re-checking old facts with the current extractor.

- GET  /memory/facts/unconfirmed            facts waiting for the user's yes (low confidence, or contradicting a
                                             confident older fact); Resonant asks about them at a natural moment
- POST /memory/facts/{id}/confirm           {correct: bool, value?: str}: yes -> active (replaces the old value);
                                             no -> rejected; a corrected value -> a new active fact
- POST /memory/facts/recheck                re-check every stored fact against its source message (unsupported ->
                                             rejected) and re-extract each message with context and dates (background)
Identity: x-user-id (gateway / internal services).
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .db import async_session, get_session
from .models import MemoryFact, MemoryRecord
from .services.fact_extraction import _fact_hash, fact_extraction_service, verify
from .services.memory_encryption import decrypt_memory_content

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/memory/facts", tags=["facts"])
_recheck_running: set = set()


def _user(request: Request) -> uuid.UUID:
    try:
        return uuid.UUID((request.headers.get("x-user-id") or "").strip())
    except ValueError:
        raise HTTPException(status_code=401, detail="sign in")


def _view(f: MemoryFact) -> Dict[str, Any]:
    return {"id": str(f.id), "fact": f.fact, "entity": f.entity, "attribute": f.attribute, "value": f.value,
            "confidence": f.confidence, "status": f.status, "quote": f.source_quote,
            "said_at": f.said_at.isoformat() if f.said_at else None,
            "valid_from": f.valid_from.date().isoformat() if f.valid_from else None,
            "valid_to": f.valid_to.date().isoformat() if f.valid_to else None}


@router.get("/unconfirmed")
async def unconfirmed(request: Request, limit: int = 5, session: AsyncSession = Depends(get_session)):
    user = _user(request)
    rows = (await session.execute(select(MemoryFact).where(MemoryFact.user_id == user, MemoryFact.status == "unconfirmed")
                                  .order_by(MemoryFact.created_at.desc()).limit(max(1, min(limit, 50))))).scalars().all()
    out = []
    for f in rows:
        current = (await session.execute(select(MemoryFact).where(
            MemoryFact.user_id == user, MemoryFact.entity == f.entity, MemoryFact.attribute == f.attribute,
            MemoryFact.status == "active").limit(1))).scalar_one_or_none()
        out.append({**_view(f), **({"currently": current.value} if current else {})})
    return {"facts": out}


@router.post("/{fact_id}/confirm")
async def confirm(fact_id: str, request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    user = _user(request)
    try:
        f = await session.get(MemoryFact, uuid.UUID(fact_id))
    except ValueError:
        f = None
    if f is None or f.user_id != user:
        raise HTTPException(status_code=404, detail="no such fact")
    now = datetime.now(timezone.utc)
    correct, value = bool(payload.get("correct")), (payload.get("value") or "").strip()
    if not correct and not value:
        f.status = "rejected"
        await session.commit()
        return {"rejected": fact_id}
    if not correct and value:                 # the user corrected it: a new, confirmed fact with their value
        f.status = "rejected"
        new = MemoryFact(memory_id=f.memory_id, user_id=user, org_id=f.org_id, agent_hash=f.agent_hash,
                         fact=f"{f.entity} {f.attribute}: {value}", entity=f.entity, attribute=f.attribute, value=value,
                         confidence=0.99, status="active", said_at=now, valid_from=f.valid_from,
                         source_quote=f"confirmed by the user: {value}",
                         fact_hash=_fact_hash(str(user), f.entity or "", f.attribute or "", value))
        session.add(new)
        await session.flush()
        f = new
    else:
        f.status, f.confidence = "active", max(float(f.confidence or 0), 0.95)
    # the confirmed value replaces the old one (whose time ends where this one starts)
    olds = (await session.execute(select(MemoryFact).where(
        MemoryFact.user_id == user, MemoryFact.entity == f.entity, MemoryFact.attribute == f.attribute,
        MemoryFact.status == "active", MemoryFact.id != f.id))).scalars().all()
    for o in olds:
        o.status, o.superseded_by = "superseded", f.id
        o.valid_to = o.valid_to or f.valid_from or now
    await session.commit()
    return {"confirmed": _view(f)}


async def _recheck(user: uuid.UUID) -> None:
    """Old facts against their source message (unsupported -> rejected); then every message re-extracted with context
    and dates, oldest first, so the newest values end up current."""
    try:
        async with async_session() as s:
            facts = (await s.execute(select(MemoryFact).where(MemoryFact.user_id == user,
                                                               MemoryFact.status.in_(["active", "superseded"])))).scalars().all()
            sources: Dict[Any, str] = {}
            rejected = 0
            for f in facts:
                if f.memory_id is None or f.source_quote:
                    continue
                if f.memory_id not in sources:
                    rec = await s.get(MemoryRecord, f.memory_id)
                    sources[f.memory_id] = decrypt_memory_content(rec.content) if rec and rec.content else ""
                src = sources[f.memory_id]
                if src and not verify([{"quote": f.value or "", "value": f.value or ""}], src):
                    f.status = "rejected"
                    rejected += 1
            await s.commit()
            recs = (await s.execute(select(MemoryRecord.id, MemoryRecord.chat_id, MemoryRecord.created_at, MemoryRecord.content,
                                           MemoryRecord.org_id, MemoryRecord.agent_hash)
                                    .where(MemoryRecord.user_id == user).order_by(MemoryRecord.created_at))).all()
        from .routers import _context_before
        n = 0
        for rid, chat_id, created, content, org_id, agent_hash in recs:
            text = decrypt_memory_content(content) if content else ""
            if len(text) < 20:
                continue
            async with async_session() as s:
                ctx = await _context_before(s, user, chat_id, created)
            got = await fact_extraction_service.extract(text, context=ctx, said_at=created)
            if got:
                async with async_session() as s:
                    n += await fact_extraction_service.store_facts(s, got, memory_id=rid, user_id=user, org_id=org_id,
                                                                   agent_hash=agent_hash, said_at=created)
        logger.info("fact recheck for %s: %d unsupported rejected, %d facts from %d messages", user, rejected, n, len(recs))
    except Exception as e:
        logger.warning("fact recheck failed for %s: %s", user, e)
    finally:
        _recheck_running.discard(user)


@router.post("/recheck")
async def recheck(request: Request, background_tasks: BackgroundTasks):
    user = _user(request)
    if user in _recheck_running:
        return {"recheck": "already running"}
    _recheck_running.add(user)
    background_tasks.add_task(_recheck, user)
    return {"recheck": "started"}


@router.get("/profiles")
async def profiles(request: Request, session: AsyncSession = Depends(get_session)):
    from .memory_caretaker import MemoryProfile
    user = _user(request)
    rows = (await session.execute(select(MemoryProfile).where(MemoryProfile.user_id == user))).scalars().all()
    return {"profiles": [{"entity": p.entity, "text": p.text, "updated_at": p.updated_at.isoformat() if p.updated_at else None} for p in rows]}


@router.post("/caretaker")
async def caretaker_now(request: Request, background_tasks: BackgroundTasks):
    from .memory_caretaker import tidy
    background_tasks.add_task(tidy, _user(request))
    return {"caretaker": "started"}
