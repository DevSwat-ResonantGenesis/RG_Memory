"""
Fact Extraction Service (Tier 2, Step 5 + 6)
============================================

Extracts atomic facts from memory content via the LLM service, and applies
contradiction detection so a newer fact supersedes an older one asserting a
different value for the same (user, entity, attribute).

A fact is a subject-attribute-value triple with a confidence:
    {"entity": "user", "attribute": "name", "value": "Louie",
     "fact": "The user's name is Louie", "confidence": 0.95}

Design notes:
- Fact extraction runs best-effort and MUST NOT block or fail an ingest.
- Uses LLM_Service POST /chat/completions (OpenAI-format), the only real
  endpoint (the old summarization service called a nonexistent /generate).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

# Crystallization: how far a corroborated fact's confidence moves toward 1.0
# on each repeat observation (asymptotic — a fact hardens but never exceeds 1.0).
CRYSTAL_STEP = 0.34
CONFIRM_AT = 0.6     # below this a new fact waits for the user's confirmation (not used in answers)

from ..config import settings
from ..models import MemoryFact

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = (
    "You extract durable, atomic facts about the user and their world from the NEW message of a conversation. "
    "Earlier messages are given only as context (to resolve 'it', 'that one', 'yes'); extract facts stated or confirmed "
    "in the NEW message. Return ONLY a compact JSON array. Each item has keys:\n"
    "  entity (the subject: 'user', a person, a company, a project), attribute (a short predicate), value (the object),\n"
    "  fact (a short natural-language statement), confidence (0-1),\n"
    "  quote (the EXACT words from the new message, or the context it confirms, that state this fact - copied verbatim),\n"
    "  valid_from and valid_to (ISO dates YYYY-MM-DD when the fact is TRUE in the world, from the words: 'since March',\n"
    "  'from 2019 to 2023', 'until last year', 'moved last week'; resolve relative dates against the message date;\n"
    "  null when not stated).\n"
    "RULES for attribute names so facts can be compared over time:\n"
    "- canonical, lowercase, singular noun (name, location, occupation, employer, goal, preference, company, phone, address).\n"
    "- NEVER prefix with current_/previous_/former_/new_; use the base attribute.\n"
    "- A past state with dates is still a fact (e.g. location=Kyiv valid_from 2019 valid_to 2023).\n"
    "Extract only stable, reusable facts, not questions, greetings, chit-chat or transient state. Transient state "
    "includes: deploy/build/test status, errors and failures, 'not done yet', run or task progress, internal ids, "
    "file paths, version numbers and tool output; never extract those. If none, return []."
)


def _fact_hash(user_id: Optional[str], entity: str, attribute: str, value: str) -> str:
    key = f"{user_id or ''}|{(entity or '').lower()}|{(attribute or '').lower()}|{(value or '').lower()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _date(v: Any) -> Optional[datetime]:
    if not v or str(v).lower() in ("null", "none", ""):
        return None
    try:
        d = datetime.fromisoformat(str(v)[:10])
        return d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s@.+-]", " ", (t or "").lower())).strip()


def verify(facts: List[Dict[str, Any]], content: str, context: str = "") -> List[Dict[str, Any]]:
    """Keep only facts the words support: the quote must really be in the message (or the context it confirms), and
    the value must appear in the quote or the message. Unsupported facts are dropped (no invented facts)."""
    hay = _norm(content + " " + context)
    out = []
    for f in facts:
        q = _norm(f.get("quote") or "")
        if not q or q not in hay:
            # tolerate small quote edits: most of its words present in order-insensitive form
            words = [w for w in q.split() if len(w) > 2]
            if not words or sum(w in hay.split() for w in words) / len(words) < 0.8:
                continue
        v = _norm(f.get("value") or "")
        vwords = [w for w in v.split() if len(w) > 2]
        if vwords and sum(w in hay for w in vwords) / len(vwords) < 0.5:
            continue
        out.append(f)
    return out


def _parse_facts(raw: str) -> List[Dict[str, Any]]:
    """Parse the LLM response into a list of fact dicts, tolerant of extra prose."""
    if not raw:
        return []
    # Pull out the first JSON array in the response.
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, list):
        return []

    facts: List[Dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        entity = str(item.get("entity") or "").strip()
        attribute = str(item.get("attribute") or "").strip()
        value = str(item.get("value") or "").strip()
        fact_text = str(item.get("fact") or "").strip()
        if not fact_text and not (entity and attribute and value):
            continue
        if not fact_text:
            fact_text = f"{entity} {attribute} {value}".strip()
        try:
            confidence = float(item.get("confidence", 0.5))
        except (ValueError, TypeError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))
        facts.append({
            "entity": entity[:255],
            "attribute": attribute[:255],
            "value": value,
            "fact": fact_text,
            "confidence": confidence,
            "quote": str(item.get("quote") or "").strip()[:500],
            "valid_from": _date(item.get("valid_from")),
            "valid_to": _date(item.get("valid_to")),
        })
    return facts


class FactExtractionService:
    def __init__(self) -> None:
        self.llm_url = settings.LLM_SERVICE_URL
        self.model = settings.FACT_EXTRACTION_MODEL or None

    async def extract(self, content: str, context: Optional[List[str]] = None,
                      said_at: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Extract facts from a message, with the conversation before it as context; checked against the words.
        Returns [] on any failure."""
        ctx_text = "\n".join(f"- {c[:600]}" for c in (context or [])[-4:])
        when = (said_at or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
        user_msg = (f"Message date: {when}\n" + (f"Earlier in the conversation (context only):\n{ctx_text}\n" if ctx_text else "")
                    + f"NEW message:\n{content[:6000]}")
        payload: Dict[str, Any] = {
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.1,
            "max_tokens": 900,
        }
        if self.model:
            payload["model"] = self.model
        try:
            resp = None
            for attempt in range(2):   # the model can be slow on a cold start: one retry, generous time limit
                try:
                    async with httpx.AsyncClient(timeout=60.0) as client:
                        resp = await client.post(f"{self.llm_url}/llm/chat/completions", json=payload)
                    if resp.status_code == 200:
                        break
                except httpx.TimeoutException:
                    logger.warning("Fact extraction timed out (attempt %d)", attempt + 1)
            if resp is None or resp.status_code != 200:
                logger.warning("Fact extraction LLM returned %s", resp.status_code if resp is not None else "no response")
                return []
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return []
            raw = (choices[0].get("message") or {}).get("content") or ""
            return verify(_parse_facts(raw), content, ctx_text)
        except Exception as e:  # network / parse / timeout — never propagate
            logger.warning("Fact extraction failed: %s", e)
            return []

    async def store_facts(
        self,
        session: AsyncSession,
        facts: List[Dict[str, Any]],
        *,
        memory_id: Optional[uuid.UUID],
        user_id: Optional[uuid.UUID],
        org_id: Optional[uuid.UUID],
        agent_hash: Optional[str] = None,
        said_at: Optional[datetime] = None,
    ) -> int:
        """Persist facts with dedup + contradiction detection. Returns count stored."""
        stored = 0
        said = said_at or datetime.now(timezone.utc)
        for f in facts:
            entity, attribute, value = f["entity"], f["attribute"], f["value"]
            # A past state ("lived in Kyiv until 2023") is history, not the current value: keep it, don't supersede.
            historical = bool(f.get("valid_to")) and f["valid_to"] < said
            fhash = _fact_hash(str(user_id) if user_id else None, entity, attribute, value)

            # Crystallization: same triple already present and active → don't
            # discard the repeat. Corroboration HARDENS the fact — bump its
            # confidence toward 1.0 and track how many times it's been observed.
            # (Immutable model: we never delete, we strengthen.)
            existing = await session.execute(
                select(MemoryFact).where(
                    MemoryFact.fact_hash == fhash,
                    MemoryFact.status.in_(["active", "unconfirmed"]),
                ).limit(1)
            )
            prior = existing.scalar_one_or_none()
            if prior is not None:
                new_conf = f.get("confidence", 0.5)
                old_conf = float(prior.confidence or 0.0)
                # Asymptotic reinforcement toward 1.0, floored by the fresh reading.
                prior.confidence = round(
                    max(old_conf + CRYSTAL_STEP * (1.0 - old_conf), float(new_conf)), 4
                )
                meta = dict(prior.extra_metadata or {})
                meta["corroboration_count"] = int(meta.get("corroboration_count", 1)) + 1
                meta["last_corroborated"] = datetime.now(timezone.utc).isoformat()
                prior.extra_metadata = meta  # reassign so ORM detects JSON change
                if prior.status == "unconfirmed" and prior.confidence >= CONFIRM_AT:
                    prior.status = "active"          # said again: confirmed by repetition
                prior.valid_from = prior.valid_from or f.get("valid_from")
                prior.valid_to = prior.valid_to or f.get("valid_to")
                stored += 1
                continue

            new_fact = MemoryFact(
                memory_id=memory_id,
                user_id=user_id,
                org_id=org_id,
                agent_hash=agent_hash,
                fact=f["fact"],
                entity=entity or None,
                attribute=attribute or None,
                value=value or None,
                confidence=f["confidence"],
                status="active" if f["confidence"] >= CONFIRM_AT else "unconfirmed",
                fact_hash=fhash,
                said_at=said,
                valid_from=f.get("valid_from"),
                valid_to=f.get("valid_to"),
                source_quote=(f.get("quote") or None),
            )
            session.add(new_fact)
            await session.flush()  # get new_fact.id for superseding link

            # Contradiction detection: supersede older active facts about the same
            # (user, entity, attribute) that assert a DIFFERENT value.
            if user_id and entity and attribute and not historical and new_fact.status == "active":
                olds = (await session.execute(select(MemoryFact).where(
                    MemoryFact.user_id == user_id,
                    MemoryFact.entity == entity,
                    MemoryFact.attribute == attribute,
                    MemoryFact.status == "active",
                    MemoryFact.id != new_fact.id,
                ))).scalars().all()
                # A confident old fact contradicted by a less certain new one: ask the user first, change nothing yet.
                if any(float(o.confidence or 0) >= 0.9 for o in olds) and float(new_fact.confidence or 0) < 0.9:
                    new_fact.status = "unconfirmed"
                    olds = []
                for old in olds:
                    # the old value stops being true when the new one starts (or when the new one was said)
                    old.status, old.superseded_by = "superseded", new_fact.id
                    if old.valid_to is None:
                        old.valid_to = new_fact.valid_from or said
            stored += 1

        if stored:
            await session.commit()
        return stored


fact_extraction_service = FactExtractionService()
