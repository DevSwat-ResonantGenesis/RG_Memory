"""Memory caretaker: tidies each active user's memory once a day. Never deletes or edits an original message;
it only changes the derived layer (facts, profiles), so anything it does can be undone.

  - merges duplicate facts (same subject, attribute and value written differently): keeps the strongest
  - flags contradictions: two CURRENT values for the same subject + attribute -> the less sure one waits for the user
  - expires stale guesses: facts unconfirmed for 30 days are rejected
  - writes profiles: a short summary per subject with enough facts ("user", a company, a person), which recall shows
    when that subject comes up
"""
from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Dict, List

import httpx
from sqlalchemy import Column, DateTime, String, Text, func, select
from sqlalchemy.dialects.postgresql import UUID

from .config import settings
from .db import Base, async_session
from .models import MemoryFact, MemoryRecord

logger = logging.getLogger(__name__)
EVERY = timedelta(hours=24)
PROFILE_MIN_FACTS = 3


class MemoryProfile(Base):
    __tablename__ = "memory_profiles"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    entity = Column(String(255), index=True, nullable=False)
    text = Column(Text, nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class CaretakerRun(Base):
    __tablename__ = "memory_caretaker_runs"
    user_id = Column(UUID(as_uuid=True), primary_key=True)
    ran_at = Column(DateTime(timezone=True), nullable=False)
    summary = Column(Text, nullable=True)


def _norm(v: str) -> str:
    return re.sub(r"[^\w@+.]", "", (v or "").lower())


async def _profile_text(entity: str, facts: List[MemoryFact]) -> str:
    lines = "\n".join(f"- {f.fact}" + (f" (true from {f.valid_from.date()})" if f.valid_from else "") for f in facts[:60])
    payload = {"messages": [
        {"role": "system", "content": "Write a short, factual profile (max 6 sentences) of the subject from these facts only. "
                                      "No guesses, no adjectives that aren't in the facts. Plain text."},
        {"role": "user", "content": f"Subject: {entity}\nFacts:\n{lines}"}], "temperature": 0.2, "max_tokens": 400}
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{settings.LLM_SERVICE_URL}/llm/chat/completions", json=payload)
    r.raise_for_status()
    return ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content", "").strip()


async def tidy(user: uuid.UUID) -> Dict[str, int]:
    out = {"merged": 0, "flagged": 0, "expired": 0, "profiles": 0}
    now = datetime.now(timezone.utc)
    async with async_session() as s:
        facts = (await s.execute(select(MemoryFact).where(MemoryFact.user_id == user, MemoryFact.status == "active"))).scalars().all()
        groups: Dict[tuple, List[MemoryFact]] = defaultdict(list)
        for f in facts:
            if f.entity and f.attribute:
                groups[((f.entity or "").lower(), (f.attribute or "").lower())].append(f)
        for (_, _), fs in groups.items():
            by_val: Dict[str, List[MemoryFact]] = defaultdict(list)
            for f in fs:
                by_val[_norm(f.value or "")].append(f)
            for same in by_val.values():          # duplicates: keep the strongest, the rest point to it
                if len(same) > 1:
                    same.sort(key=lambda f: (float(f.confidence or 0), f.created_at), reverse=True)
                    for d in same[1:]:
                        d.status, d.superseded_by = "superseded", same[0].id
                        out["merged"] += 1
            current = [v[0] for v in by_val.values()]
            if len(current) > 1:                  # two current values: the less sure ones wait for the user
                current.sort(key=lambda f: (float(f.confidence or 0), f.created_at), reverse=True)
                for f in current[1:]:
                    if not f.valid_to:            # a dated past value isn't a contradiction
                        f.status = "unconfirmed"
                        out["flagged"] += 1
        stale = (await s.execute(select(MemoryFact).where(
            MemoryFact.user_id == user, MemoryFact.status == "unconfirmed", MemoryFact.created_at < now - timedelta(days=30)))).scalars().all()
        for f in stale:
            f.status = "rejected"
            out["expired"] += 1
        await s.commit()
        active = (await s.execute(select(MemoryFact).where(MemoryFact.user_id == user, MemoryFact.status == "active")
                                  .order_by(MemoryFact.confidence.desc()))).scalars().all()
        by_entity: Dict[str, List[MemoryFact]] = defaultdict(list)
        for f in active:
            if f.entity:
                by_entity[f.entity].append(f)
    for entity, fs in by_entity.items():
        if len(fs) < PROFILE_MIN_FACTS:
            continue
        try:
            text = await _profile_text(entity, fs)
        except Exception as e:
            logger.info("profile for %s skipped: %s", entity, e)
            continue
        if not text:
            continue
        async with async_session() as s:
            p = (await s.execute(select(MemoryProfile).where(MemoryProfile.user_id == user, MemoryProfile.entity == entity))).scalar_one_or_none()
            if p is None:
                s.add(MemoryProfile(user_id=user, entity=entity, text=text))
            else:
                p.text = text
            await s.commit()
        out["profiles"] += 1
    async with async_session() as s:
        run = await s.get(CaretakerRun, user)
        if run is None:
            s.add(CaretakerRun(user_id=user, ran_at=now, summary=str(out)))
        else:
            run.ran_at, run.summary = now, str(out)
        await s.commit()
    logger.info("caretaker %s: %s", user, out)
    return out


async def loop() -> None:
    """Every hour: users active in the last 7 days whose memory wasn't tidied in 24 hours."""
    import os
    if os.getenv("MEMORY_CARETAKER", "1") == "0":     # off for the benchmark copy
        return
    await asyncio.sleep(120)
    while True:
        try:
            since = datetime.now(timezone.utc) - timedelta(days=7)
            async with async_session() as s:
                users = (await s.execute(select(MemoryRecord.user_id).where(MemoryRecord.created_at > since,
                                                                            MemoryRecord.user_id.isnot(None)).distinct())).scalars().all()
                runs = {r.user_id: r.ran_at for r in (await s.execute(select(CaretakerRun))).scalars().all()}
            for u in users:
                last = runs.get(u)
                if last is None or datetime.now(timezone.utc) - last > EVERY:
                    await tidy(u)
        except Exception as e:
            logger.warning("caretaker loop: %s", e)
        await asyncio.sleep(3600)
