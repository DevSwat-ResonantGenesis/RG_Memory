"""Keychain: logins and private data the user lets chosen agents use, behind a 4-digit PIN.

  - Items: logins (website, username, password) and data (an address, company details, a note). Every field is
    encrypted at rest with the memory key. Kept apart from the vault, so vault search never sees them.
  - PIN: 4 digits, set and changed by the user (changing needs the old one). Stored as a salted, peppered PBKDF2
    hash. 5 wrong tries lock the keychain for 15 minutes, doubling each time after that.
  - Unlock: the PIN opens the keychain for "once" (one action by Resonant, then it locks; 5 minutes at most),
    10 minutes, 1 hour, 1 day or 30 days. While it's open the user (keychain page) and Resonant (chat, voice) can
    list items, add, grant and revoke without the PIN again. Revoking access and locking never need the PIN.
  - Pin request: Resonant asks for the PIN by setting a request; the app shows a floating PIN card. The PIN only
    ever goes from that card to this service; it never passes through chat, voice or an agent.
  - Grants: one item for one agent, until a time or until revoked. An agent can read a granted data item; a granted
    login is never shown to the agent: the cloud browser fetches it here and types it into the page, and only on
    the website the login belongs to.
  - Audit: every PIN set/change, unlock (right or wrong), lock, item change, grant, revoke, expiry and use is a
    keychain event, and each event is committed to the user's chain on DSID-P as a fingerprint only (hashes of
    the action, item and agent; never the PIN, a title or a secret).

API (prefix /memory/keychain; x-user-id from the gateway or an internal service):
  GET    /status                          has_pin, open_until, mode, locked_until, request
  PUT    /pin                 {pin, old_pin?}
  POST   /unlock              {pin, duration: once|10m|1h|1d|30d}
  POST   /lock
  POST   /request             {reason}          (Resonant) ask the app to show the PIN card
  POST   /request/deny                          (the card's "Not now")
  GET    /items                                  (open)  titles, kinds, sites, usernames; never secrets
  POST   /items               {kind, title, url?, username?, secret}      (open)
  GET    /items/{id}/reveal                      (open, user only)
  PATCH  /items/{id}          {title?, url?, username?, secret?}  (open; a new host revokes its grants)
  DELETE /items/{id}                             (open)
  GET    /grants                                 (open)
  POST   /grants              {item_id, agents:[{id,name}], duration: 10m|1h|1d|30d|forever}   (open)
  DELETE /grants/{id}                            (any time)
  POST   /grants/revoke       {agent_id?, item_id?}                     (any time)
  GET    /events                                 (open)
Internal (x-internal-service-key):
  POST   /internal/granted    {agent_id}                       what this agent may use
  POST   /internal/use        {agent_id, item_id, purpose: read|login|api, host?}   (api: the agent engine adds the
                                token to a request to that item's own host; the agent never sees it)
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text, and_, or_, select
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import AsyncSession

from .db import Base, get_session
from .services.memory_encryption import memory_encryption

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/memory/keychain", tags=["keychain"])

PREVIEW_USERS = {u.strip() for u in (os.getenv("PREVIEW_USERS") or "").split(",") if u.strip()}
INTERNAL_KEY = os.getenv("AUTH_INTERNAL_SERVICE_KEY") or os.getenv("INTERNAL_SERVICE_KEY") or ""
OPEN_FOR = {"once": timedelta(minutes=5), "10m": timedelta(minutes=10), "1h": timedelta(hours=1),
            "1d": timedelta(days=1), "30d": timedelta(days=30)}
GRANT_FOR = {"10m": timedelta(minutes=10), "1h": timedelta(hours=1), "1d": timedelta(days=1),
             "30d": timedelta(days=30), "forever": None}
MAX_TRIES = 5
REQUEST_TTL = timedelta(minutes=2)
PBKDF2_ROUNDS = 310_000


def _now() -> datetime:
    return datetime.now(timezone.utc)


class KeychainPin(Base):
    __tablename__ = "keychain_pins"
    user_id = Column(UUID(as_uuid=True), primary_key=True)
    pin_hash = Column(String(128), nullable=False)
    salt = Column(String(64), nullable=False)
    failed = Column(Integer, nullable=False, default=0)
    lockouts = Column(Integer, nullable=False, default=0)
    locked_until = Column(DateTime(timezone=True), nullable=True)
    open_until = Column(DateTime(timezone=True), nullable=True)
    open_mode = Column(String(8), nullable=True)
    request_at = Column(DateTime(timezone=True), nullable=True)     # Resonant asked for the PIN
    request_reason = Column(Text, nullable=True)                    # encrypted
    request_denied = Column(Boolean, nullable=False, default=False)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_now)


class KeychainItem(Base):
    __tablename__ = "keychain_items"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    kind = Column(String(8), nullable=False)          # login | data | api (base URL + token)
    title = Column(Text, nullable=False)              # encrypted
    url = Column(Text, nullable=True)                 # encrypted
    username = Column(Text, nullable=True)            # encrypted
    secret = Column(Text, nullable=False)             # encrypted (password, or the data itself)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_now)


class KeychainGrant(Base):
    __tablename__ = "keychain_grants"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    item_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    agent_id = Column(String(64), index=True, nullable=False)
    agent_name = Column(Text, nullable=True)
    granted_by = Column(String(16), nullable=False, default="you")
    expires_at = Column(DateTime(timezone=True), nullable=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    ended_logged = Column(Boolean, nullable=False, default=False)
    uses = Column(Integer, nullable=False, default=0)
    last_used_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_now)


class KeychainEvent(Base):
    __tablename__ = "keychain_events"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    at = Column(DateTime(timezone=True), nullable=False, default=_now, index=True)
    action = Column(String(32), nullable=False)
    actor = Column(String(16), nullable=False)        # you | resonant | agent | system
    agent_id = Column(String(64), nullable=True)
    item_id = Column(UUID(as_uuid=True), nullable=True)
    ok = Column(Boolean, nullable=False, default=True)
    detail = Column(Text, nullable=True)              # encrypted; never a PIN or a secret
    fingerprint = Column(String(64), nullable=False)  # what DSID-P holds


# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def _enc(v: Optional[str]) -> Optional[str]:
    if v is None or v == "":
        return v
    return memory_encryption.encrypt_content(str(v))[0]


def _dec(v: Optional[str]) -> Optional[str]:
    if not v:
        return v
    return memory_encryption.decrypt_content(v)[0]


def _pepper() -> bytes:
    base = os.getenv("MEMORY_ENCRYPTION_KEY") or os.getenv("MASTER_ENCRYPTION_KEY") or os.getenv("JWT_SECRET_KEY") or ""
    return hashlib.sha256(b"rg-keychain-pin:" + base.encode()).digest()


def _hash_pin(pin: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pin.encode() + _pepper(), bytes.fromhex(salt), PBKDF2_ROUNDS).hex()


def _valid_pin(pin: Any) -> str:
    p = str(pin or "")
    if not re.fullmatch(r"\d{4}", p):
        raise HTTPException(status_code=422, detail="the PIN is 4 digits")
    return p


def _user(request: Request) -> uuid.UUID:
    try:
        u = uuid.UUID((request.headers.get("x-user-id") or "").strip())
    except ValueError:
        raise HTTPException(status_code=401, detail="sign in to use your keychain")
    if PREVIEW_USERS and str(u) not in PREVIEW_USERS:
        raise HTTPException(status_code=403, detail="the keychain isn't available on this account yet")
    return u


def _internal(request: Request) -> bool:
    sent = request.headers.get("x-internal-service-key") or ""
    return bool(INTERNAL_KEY) and hmac.compare_digest(sent, INTERNAL_KEY)


def _actor(request: Request) -> str:
    """Resonant calls with the internal key and says so; everything else through the gateway is the user."""
    if _internal(request) and (request.headers.get("x-keychain-actor") or "") == "resonant":
        return "resonant"
    return "you"


def _h(*parts: Any) -> str:
    return hashlib.sha256("|".join("" if p is None else str(p) for p in parts).encode()).hexdigest()


async def _log(session: AsyncSession, user: uuid.UUID, action: str, actor: str, *, agent_id: Optional[str] = None,
               item_id: Optional[uuid.UUID] = None, ok: bool = True, detail: str = "") -> None:
    """Keep the event, and commit its fingerprint to the user's chain on DSID-P (no PIN, title or secret in it)."""
    ev_id = uuid.uuid4()
    at = _now()
    fp = _h("keychain", ev_id, at.isoformat(), action, actor, ok, _h(agent_id) if agent_id else "", _h(item_id) if item_id else "")
    session.add(KeychainEvent(id=ev_id, user_id=user, at=at, action=action, actor=actor, agent_id=agent_id,
                              item_id=item_id, ok=ok, detail=_enc(detail[:300]) if detail else None, fingerprint=fp))
    await session.commit()
    try:
        from .services import memory_chain
        await memory_chain.record(session, memory_id=ev_id, user_id=str(user), agent_hash=None, content_hash=fp,
                                  position_hash=_h("keychain-event", action))
    except Exception as e:     # the event is kept either way; the chain catches up on the next seal
        logger.warning("keychain: chain record failed: %s", e)


async def _pin_row(session: AsyncSession, user: uuid.UUID) -> Optional[KeychainPin]:
    return await session.get(KeychainPin, user)


def _is_open(row: Optional[KeychainPin]) -> bool:
    return bool(row and row.open_until and row.open_until > _now())


async def _need_open(session: AsyncSession, user: uuid.UUID) -> KeychainPin:
    row = await _pin_row(session, user)
    if not row:
        raise HTTPException(status_code=409, detail="set a keychain PIN first")
    if not _is_open(row):
        raise HTTPException(status_code=423, detail="the keychain is locked; enter the PIN")
    return row


def _host(url: Optional[str]) -> str:
    u = (url or "").strip()
    if u and "://" not in u:
        u = "https://" + u
    h = (urlparse(u).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def _active_grant(g: KeychainGrant) -> bool:
    return g.revoked_at is None and (g.expires_at is None or g.expires_at > _now())


def _grant_view(g: KeychainGrant, titles: Dict[uuid.UUID, str]) -> Dict[str, Any]:
    return {"id": str(g.id), "item_id": str(g.item_id), "item": titles.get(g.item_id, "(deleted)"), "agent_id": g.agent_id,
            "agent": g.agent_name or g.agent_id, "granted_by": g.granted_by, "created_at": g.created_at.isoformat(),
            "expires_at": g.expires_at.isoformat() if g.expires_at else None, "active": _active_grant(g),
            "revoked_at": g.revoked_at.isoformat() if g.revoked_at else None, "uses": g.uses,
            "last_used_at": g.last_used_at.isoformat() if g.last_used_at else None}


def _item_view(it: KeychainItem) -> Dict[str, Any]:
    return {"id": str(it.id), "kind": it.kind, "title": _dec(it.title), "url": _dec(it.url), "username": _dec(it.username),
            "created_at": it.created_at.isoformat()}


# ── PIN, unlock, request ─────────────────────────────────────────────────────────────────────────────────────────────

@router.get("/status")
async def status(request: Request, session: AsyncSession = Depends(get_session)):
    user = _user(request)
    row = await _pin_row(session, user)
    req = None
    if row and row.request_at and not row.request_denied and row.request_at > _now() - REQUEST_TTL and not _is_open(row):
        req = {"at": row.request_at.isoformat(), "reason": _dec(row.request_reason) or ""}
    return {"has_pin": bool(row), "open": _is_open(row), "open_until": row.open_until.isoformat() if _is_open(row) else None,
            "mode": row.open_mode if _is_open(row) else None,
            "locked_until": row.locked_until.isoformat() if row and row.locked_until and row.locked_until > _now() else None,
            "request": req, "request_denied": bool(row and row.request_denied and row.request_at and row.request_at > _now() - REQUEST_TTL)}


@router.put("/pin")
async def set_pin(request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    user = _user(request)
    if _actor(request) != "you":
        raise HTTPException(status_code=403, detail="only you can set or change the PIN, on the keychain page")
    pin = _valid_pin(payload.get("pin"))
    row = await _pin_row(session, user)
    if row:
        await _check_pin(session, user, row, payload.get("old_pin"), "pin_change")
        row.salt = secrets.token_hex(16)
        row.pin_hash = _hash_pin(pin, row.salt)
        row.updated_at = _now()
        await session.commit()
        await _log(session, user, "pin_changed", "you")
        return {"ok": True, "changed": True}
    salt = secrets.token_hex(16)
    session.add(KeychainPin(user_id=user, pin_hash=_hash_pin(pin, salt), salt=salt, failed=0, lockouts=0))
    await session.commit()
    await _log(session, user, "pin_set", "you")
    return {"ok": True, "set": True}


async def _check_pin(session: AsyncSession, user: uuid.UUID, row: KeychainPin, pin: Any, what: str) -> None:
    if row.locked_until and row.locked_until > _now():
        raise HTTPException(status_code=429, detail=f"too many wrong PINs; try again after {row.locked_until.isoformat()}")
    p = str(pin or "")
    if re.fullmatch(r"\d{4}", p) and hmac.compare_digest(_hash_pin(p, row.salt), row.pin_hash):
        row.failed = 0
        row.lockouts = 0
        row.locked_until = None
        await session.commit()
        return
    row.failed = (row.failed or 0) + 1
    left = MAX_TRIES - row.failed
    if left <= 0:
        row.lockouts = (row.lockouts or 0) + 1
        row.locked_until = _now() + timedelta(minutes=15 * (2 ** (row.lockouts - 1)))
        row.failed = 0
        row.open_until = None
    await session.commit()
    await _log(session, user, f"{what}_wrong_pin", "you", ok=False,
               detail="locked for a while" if left <= 0 else f"{left} tries left")
    if left <= 0:
        raise HTTPException(status_code=429, detail=f"too many wrong PINs; locked until {row.locked_until.isoformat()}")
    raise HTTPException(status_code=403, detail=f"wrong PIN; {left} tries left")


@router.post("/unlock")
async def unlock(request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    """Only from the app (keychain page or the PIN card); Resonant can't send a PIN."""
    user = _user(request)
    if _actor(request) != "you":
        raise HTTPException(status_code=403, detail="the PIN is entered by you, on the PIN card")
    row = await _pin_row(session, user)
    if not row:
        raise HTTPException(status_code=409, detail="set a keychain PIN first")
    mode = str(payload.get("duration") or "once")
    if mode not in OPEN_FOR:
        raise HTTPException(status_code=422, detail=f"duration is one of {list(OPEN_FOR)}")
    await _check_pin(session, user, row, payload.get("pin"), "unlock")
    row.open_until = _now() + OPEN_FOR[mode]
    row.open_mode = mode
    asked = bool(row.request_at and row.request_at > _now() - REQUEST_TTL and not row.request_denied)
    row.request_at = None
    row.request_reason = None
    row.request_denied = False
    await session.commit()
    await _log(session, user, "unlocked", "you", detail=f"{mode}{' for Resonant' if asked else ''}")
    return {"ok": True, "open_until": row.open_until.isoformat(), "mode": mode}


@router.post("/lock")
async def lock(request: Request, session: AsyncSession = Depends(get_session)):
    user = _user(request)
    row = await _pin_row(session, user)
    if row and row.open_until:
        row.open_until = None
        row.open_mode = None
        await session.commit()
        await _log(session, user, "locked", _actor(request))
    return {"ok": True}


@router.post("/request")
async def pin_request(request: Request, payload: Dict[str, Any] = Body(default={}), session: AsyncSession = Depends(get_session)):
    user = _user(request)
    row = await _pin_row(session, user)
    if not row:
        raise HTTPException(status_code=409, detail="no keychain PIN yet: set one on the keychain page")
    if _is_open(row):
        return {"open": True}
    row.request_at = _now()
    row.request_reason = _enc(str(payload.get("reason") or "")[:200])
    row.request_denied = False
    await session.commit()
    await _log(session, user, "pin_requested", _actor(request))
    return {"requested": True}


@router.post("/request/deny")
async def pin_request_deny(request: Request, session: AsyncSession = Depends(get_session)):
    user = _user(request)
    row = await _pin_row(session, user)
    if row and row.request_at:
        row.request_denied = True
        await session.commit()
        await _log(session, user, "pin_request_declined", "you")
    return {"ok": True}


# ── items ────────────────────────────────────────────────────────────────────────────────────────────────────────────

@router.get("/items")
async def list_items(request: Request, session: AsyncSession = Depends(get_session)):
    user = _user(request)
    await _need_open(session, user)
    rows = (await session.execute(select(KeychainItem).where(KeychainItem.user_id == user)
                                  .order_by(KeychainItem.created_at.desc()))).scalars().all()
    grants = (await session.execute(select(KeychainGrant).where(KeychainGrant.user_id == user))).scalars().all()
    active: Dict[uuid.UUID, int] = {}
    for g in grants:
        if _active_grant(g):
            active[g.item_id] = active.get(g.item_id, 0) + 1
    return {"items": [{**_item_view(it), "agents": active.get(it.id, 0)} for it in rows]}


@router.post("/items")
async def add_item(request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    """Only from the app: secrets are typed by the user on the keychain page, never relayed by Resonant."""
    user = _user(request)
    if _actor(request) != "you":
        raise HTTPException(status_code=403, detail="add logins and data on the keychain page")
    await _need_open(session, user)
    kind = str(payload.get("kind") or "login")
    if kind not in ("login", "data", "api"):
        raise HTTPException(status_code=422, detail="kind is login, data or api")
    title = str(payload.get("title") or "").strip()[:200]
    secret = str(payload.get("secret") or "")
    if not title or not secret:
        raise HTTPException(status_code=422, detail="a name and the password (or the data) are needed")
    url = str(payload.get("url") or "").strip()[:500] or None
    if kind == "login" and not _host(url):
        raise HTTPException(status_code=422, detail="a login needs its website, so it's only ever typed there")
    if kind == "api" and not (url or "").startswith("https://"):
        raise HTTPException(status_code=422, detail="an API key needs its https base URL, so it's only ever sent there")
    it = KeychainItem(user_id=user, kind=kind, title=_enc(title), url=_enc(url), secret=_enc(secret[:20000]),
                      username=_enc(str(payload.get("username") or "").strip()[:300] or None))
    session.add(it)
    await session.commit()
    await _log(session, user, "item_added", "you", item_id=it.id, detail=kind)
    return _item_view(it)


@router.get("/items/{item_id}/reveal")
async def reveal(item_id: str, request: Request, session: AsyncSession = Depends(get_session)):
    user = _user(request)
    if _actor(request) != "you":
        raise HTTPException(status_code=403, detail="only you can see a secret, on the keychain page")
    await _need_open(session, user)
    it = await _mine(session, user, item_id)
    await _log(session, user, "revealed", "you", item_id=it.id)
    return {"secret": _dec(it.secret)}


async def _mine(session: AsyncSession, user: uuid.UUID, item_id: str) -> KeychainItem:
    try:
        iid = uuid.UUID(str(item_id))
    except ValueError:
        raise HTTPException(status_code=404, detail="no such item")
    it = await session.get(KeychainItem, iid)
    if not it or it.user_id != user:
        raise HTTPException(status_code=404, detail="no such item")
    return it


@router.patch("/items/{item_id}")
async def update_item(item_id: str, request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    """Replace a secret (rotate a token or password) or fix the name, website/base URL or username. Only on the keychain
    page with the keychain open. If the website's host changes, existing grants are revoked (the secret would otherwise
    go somewhere the user didn't grant)."""
    user = _user(request)
    if _actor(request) != "you":
        raise HTTPException(status_code=403, detail="change keychain items on the keychain page")
    await _need_open(session, user)
    it = await _mine(session, user, item_id)
    changed = []
    if payload.get("title"):
        it.title = _enc(str(payload["title"]).strip()[:200]); changed.append("name")
    if payload.get("username") is not None and it.kind == "login":
        it.username = _enc(str(payload["username"]).strip()[:300] or None); changed.append("username")
    host_changed = False
    if payload.get("url"):
        url = str(payload["url"]).strip()[:500]
        if it.kind == "login" and not _host(url):
            raise HTTPException(status_code=422, detail="a login needs its website")
        if it.kind == "api" and not url.startswith("https://"):
            raise HTTPException(status_code=422, detail="an API key needs its https base URL")
        host_changed = _host(url) != _host(_dec(it.url))
        it.url = _enc(url); changed.append("website")
    if payload.get("secret"):
        it.secret = _enc(str(payload["secret"])[:20000]); changed.append("secret")
    if not changed:
        raise HTTPException(status_code=422, detail="nothing to change")
    it.updated_at = _now()
    revoked = 0
    if host_changed:
        for g in (await session.execute(select(KeychainGrant).where(and_(KeychainGrant.item_id == it.id, KeychainGrant.revoked_at.is_(None))))).scalars().all():
            g.revoked_at = _now(); g.ended_logged = True; revoked += 1
    await session.commit()
    await _log(session, user, "item_updated", "you", item_id=it.id, detail=", ".join(changed) + (f"; {revoked} grants revoked (new host)" if revoked else ""))
    return {**_item_view(it), "changed": changed, "grants_revoked": revoked}


@router.delete("/items/{item_id}")
async def delete_item(item_id: str, request: Request, session: AsyncSession = Depends(get_session)):
    user = _user(request)
    if _actor(request) != "you":
        raise HTTPException(status_code=403, detail="delete keychain items on the keychain page")
    await _need_open(session, user)
    it = await _mine(session, user, item_id)
    for g in (await session.execute(select(KeychainGrant).where(KeychainGrant.item_id == it.id))).scalars().all():
        if g.revoked_at is None:
            g.revoked_at = _now()
            g.ended_logged = True
    await session.delete(it)
    await session.commit()
    await _log(session, user, "item_deleted", "you", item_id=it.id)
    return {"ok": True}


# ── grants ───────────────────────────────────────────────────────────────────────────────────────────────────────────

async def _titles(session: AsyncSession, user: uuid.UUID) -> Dict[uuid.UUID, str]:
    rows = (await session.execute(select(KeychainItem.id, KeychainItem.title).where(KeychainItem.user_id == user))).all()
    return {i: _dec(t) for i, t in rows}


@router.get("/grants")
async def list_grants(request: Request, include_ended: bool = False, session: AsyncSession = Depends(get_session)):
    user = _user(request)
    await _need_open(session, user)
    rows = (await session.execute(select(KeychainGrant).where(KeychainGrant.user_id == user)
                                  .order_by(KeychainGrant.created_at.desc()).limit(300))).scalars().all()
    titles = await _titles(session, user)
    return {"grants": [_grant_view(g, titles) for g in rows if include_ended or _active_grant(g)]}


@router.post("/grants")
async def add_grants(request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    user = _user(request)
    actor = _actor(request)
    await _need_open(session, user)
    it = await _mine(session, user, str(payload.get("item_id") or ""))
    dur = str(payload.get("duration") or "1d")
    if dur not in GRANT_FOR:
        raise HTTPException(status_code=422, detail=f"duration is one of {list(GRANT_FOR)}")
    agents = [a for a in (payload.get("agents") or []) if isinstance(a, dict) and str(a.get("id") or "").strip()]
    if not agents:
        raise HTTPException(status_code=422, detail="choose at least one agent")
    until = (_now() + GRANT_FOR[dur]) if GRANT_FOR[dur] else None
    titles = {it.id: _dec(it.title)}
    out = []
    for a in agents[:50]:
        aid = str(a["id"]).strip()[:64]
        old = (await session.execute(select(KeychainGrant).where(and_(KeychainGrant.user_id == user, KeychainGrant.item_id == it.id,
                                                                     KeychainGrant.agent_id == aid, KeychainGrant.revoked_at.is_(None))))).scalars().all()
        for g in old:      # a new grant replaces the old one for the same agent and item
            g.revoked_at = _now()
            g.ended_logged = True
        g = KeychainGrant(user_id=user, item_id=it.id, agent_id=aid, agent_name=str(a.get("name") or "")[:120] or None,
                          granted_by=actor, expires_at=until)
        session.add(g)
        await session.commit()
        await _log(session, user, "granted", actor, agent_id=aid, item_id=it.id, detail=dur)
        out.append(_grant_view(g, titles))
    return {"grants": out}


@router.delete("/grants/{grant_id}")
async def revoke(grant_id: str, request: Request, session: AsyncSession = Depends(get_session)):
    """Taking access back never needs the PIN."""
    user = _user(request)
    try:
        g = await session.get(KeychainGrant, uuid.UUID(grant_id))
    except ValueError:
        g = None
    if not g or g.user_id != user:
        raise HTTPException(status_code=404, detail="no such access")
    if g.revoked_at is None:
        g.revoked_at = _now()
        g.ended_logged = True
        await session.commit()
        await _log(session, user, "revoked", _actor(request), agent_id=g.agent_id, item_id=g.item_id)
    return {"ok": True}


@router.post("/grants/revoke")
async def revoke_matching(request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    """Take access back by agent and/or item (no PIN needed). {agent_id?, item_id?}; at least one."""
    user = _user(request)
    aid = str(payload.get("agent_id") or "").strip()
    iid = str(payload.get("item_id") or "").strip()
    if not aid and not iid:
        raise HTTPException(status_code=422, detail="give agent_id, item_id or both")
    q = select(KeychainGrant).where(and_(KeychainGrant.user_id == user, KeychainGrant.revoked_at.is_(None)))
    if aid:
        q = q.where(KeychainGrant.agent_id == aid)
    if iid:
        try:
            q = q.where(KeychainGrant.item_id == uuid.UUID(iid))
        except ValueError:
            raise HTTPException(status_code=404, detail="no such item")
    n = 0
    for g in (await session.execute(q)).scalars().all():
        if not _active_grant(g):
            continue
        g.revoked_at = _now()
        g.ended_logged = True
        await session.commit()
        await _log(session, user, "revoked", _actor(request), agent_id=g.agent_id, item_id=g.item_id)
        n += 1
    return {"revoked": n}


@router.get("/events")
async def events(request: Request, limit: int = 100, session: AsyncSession = Depends(get_session)):
    user = _user(request)
    await _need_open(session, user)
    rows = (await session.execute(select(KeychainEvent).where(KeychainEvent.user_id == user)
                                  .order_by(KeychainEvent.at.desc()).limit(min(max(limit, 1), 500)))).scalars().all()
    titles = await _titles(session, user)
    names = {g.agent_id: g.agent_name for g in (await session.execute(select(KeychainGrant).where(KeychainGrant.user_id == user))).scalars().all()}
    return {"events": [{"id": str(e.id), "at": e.at.isoformat(), "action": e.action, "actor": e.actor, "ok": e.ok,
                        "agent": (names.get(e.agent_id) or e.agent_id) if e.agent_id else None,
                        "item": titles.get(e.item_id) if e.item_id else None, "detail": _dec(e.detail),
                        "fingerprint": e.fingerprint} for e in rows]}


# ── internal: agents and the cloud browser ───────────────────────────────────────────────────────────────────────────

def _internal_user(request: Request) -> uuid.UUID:
    if not _internal(request):
        raise HTTPException(status_code=401, detail="internal key required")
    return _user(request)


@router.post("/internal/granted")
async def internal_granted(request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    user = _internal_user(request)
    aid = str(payload.get("agent_id") or "")
    rows = (await session.execute(select(KeychainGrant).where(and_(KeychainGrant.user_id == user, KeychainGrant.agent_id == aid)))).scalars().all()
    out = []
    for g in rows:
        if not _active_grant(g):
            continue
        it = await session.get(KeychainItem, g.item_id)
        if it:
            out.append({"item_id": str(it.id), "kind": it.kind, "title": _dec(it.title),
                        "site": _host(_dec(it.url)) if it.kind in ("login", "api") else None,
                        "base_url": _dec(it.url) if it.kind == "api" else None,
                        "until": g.expires_at.isoformat() if g.expires_at else None})
    return {"items": out}


@router.post("/internal/use")
async def internal_use(request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    """An agent (or Resonant while the keychain is open) uses an item. Data comes back to the caller; a login comes
    back only for purpose=login, which only the cloud browser asks for, and only on the login's own website."""
    user = _internal_user(request)
    aid = str(payload.get("agent_id") or "")
    purpose = str(payload.get("purpose") or "read")
    actor = "resonant" if aid == "resonant" else "agent"
    try:
        it = await _mine(session, user, str(payload.get("item_id") or ""))
    except HTTPException:
        await _log(session, user, "use_denied", actor, agent_id=aid, ok=False, detail="no such item")
        raise
    grant = None
    if aid == "resonant":
        if not _is_open(await _pin_row(session, user)):
            await _log(session, user, "use_denied", actor, agent_id=aid, item_id=it.id, ok=False, detail="keychain locked")
            raise HTTPException(status_code=423, detail="the keychain is locked")
    else:
        grants = (await session.execute(select(KeychainGrant).where(and_(KeychainGrant.user_id == user, KeychainGrant.item_id == it.id,
                                                                        KeychainGrant.agent_id == aid)))).scalars().all()
        grant = next((g for g in grants if _active_grant(g)), None)
        if not grant:
            await _log(session, user, "use_denied", actor, agent_id=aid, item_id=it.id, ok=False, detail="no access")
            raise HTTPException(status_code=403, detail="this agent has no access to that item (or it expired)")
    if it.kind == "api":
        if purpose != "api":
            await _log(session, user, "use_denied", actor, agent_id=aid, item_id=it.id, ok=False, detail="api read")
            raise HTTPException(status_code=403, detail="API keys are added to requests by the platform, never shown")
        site, here = _host(_dec(it.url)), (str(payload.get("host") or "")).lower().removeprefix("www.")
        if here != site:
            await _log(session, user, "use_denied", actor, agent_id=aid, item_id=it.id, ok=False, detail=f"wrong host {here[:80]}")
            raise HTTPException(status_code=403, detail=f"this API key is only sent to {site}")
    if it.kind == "login":
        if purpose != "login":
            await _log(session, user, "use_denied", actor, agent_id=aid, item_id=it.id, ok=False, detail="login read")
            raise HTTPException(status_code=403, detail="logins are typed into the website by the cloud browser, never shown")
        site, here = _host(_dec(it.url)), (str(payload.get("host") or "")).lower().removeprefix("www.")
        if not here or not (here == site or here.endswith("." + site)):
            await _log(session, user, "use_denied", actor, agent_id=aid, item_id=it.id, ok=False, detail=f"wrong site {here[:80]}")
            raise HTTPException(status_code=403, detail=f"this login is only typed on {site}; the page is on {here or 'nothing'}")
    if grant:
        grant.uses = (grant.uses or 0) + 1
        grant.last_used_at = _now()
        await session.commit()
    await _log(session, user, "used", actor, agent_id=aid, item_id=it.id, detail=purpose)
    if it.kind == "api":
        return {"kind": "api", "base_url": _dec(it.url), "token": _dec(it.secret), "site": _host(_dec(it.url))}
    if it.kind == "login":
        return {"kind": "login", "username": _dec(it.username), "password": _dec(it.secret), "site": _host(_dec(it.url))}
    return {"kind": "data", "title": _dec(it.title), "text": _dec(it.secret)}


# ── expiry sweep ─────────────────────────────────────────────────────────────────────────────────────────────────────

async def sweep_once() -> int:
    from .db import async_session as factory
    n = 0
    async with factory() as session:
        rows = (await session.execute(select(KeychainGrant).where(and_(KeychainGrant.ended_logged.is_(False),
                                                                      KeychainGrant.expires_at.is_not(None),
                                                                      KeychainGrant.expires_at <= _now())))).scalars().all()
        for g in rows:
            g.ended_logged = True
            await session.commit()
            await _log(session, g.user_id, "expired", "system", agent_id=g.agent_id, item_id=g.item_id)
            n += 1
        pins = (await session.execute(select(KeychainPin).where(and_(KeychainPin.open_until.is_not(None),
                                                                    KeychainPin.open_until <= _now())))).scalars().all()
        for p in pins:
            p.open_until = None
            p.open_mode = None
            await session.commit()
            await _log(session, p.user_id, "locked", "system", detail="time ran out")
    return n


async def sweep_loop() -> None:
    await asyncio.sleep(30)
    while True:
        try:
            await sweep_once()
        except Exception as e:
            logger.warning("keychain sweep: %s", e)
        await asyncio.sleep(60)
