"""Personal vault: what the user wants kept exactly, and originals of their documents and photos.

Memory remembers meaning; the vault keeps the exact thing:
  - verbatim text: a sentence word for word, numbers, an address, names and who they belong to;
  - original files byte for byte: a company registration, an ID scan, a contract, a PDF;
  - photos with when and where, a description and the text visible in them, so they can be found and compared later.

Everything is encrypted at rest with the memory key (AES-256-GCM): the text fields in the database, the original files
on disk (/data/vault). Each item belongs to one user (x-user-id, set by the gateway from the signed-in session, or by
internal services for that user); no one else can list, read or download it.

API (prefix /memory/vault):
  POST   /items                 {kind, title, text?, description?, extracted_text?, tags?, place?, captured_at?,
                                 file: {name, type, data(base64)}?}
  GET    /items?q=&kind=        search (title, verbatim text, description, text in images, tags, place)
  GET    /items/{id}            the full item, verbatim
  GET    /items/{id}/file       the original file (decrypted)
  DELETE /items/{id}
"""
from __future__ import annotations

import base64
import hashlib
import os
import re
import secrets
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import Response
from sqlalchemy import Column, DateTime, Integer, String, Text, JSON, select
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import AsyncSession

from .db import get_session
from .db import Base
from .services.memory_encryption import memory_encryption

router = APIRouter(prefix="/memory/vault", tags=["vault"])
VAULT_DIR = Path(os.getenv("VAULT_DIR", "/data/vault"))
MAX_FILE = 25 * 1024 * 1024
KINDS = {"note", "document", "photo", "file"}


class VaultItem(Base):
    __tablename__ = "vault_items"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    kind = Column(String(16), nullable=False, default="note")
    title = Column(Text, nullable=False)                 # encrypted
    text = Column(Text, nullable=True)                   # encrypted, verbatim
    description = Column(Text, nullable=True)            # encrypted (what a photo shows)
    extracted_text = Column(Text, nullable=True)         # encrypted (text visible in the photo / document)
    tags = Column(JSON, nullable=True)
    place = Column(Text, nullable=True)                  # encrypted
    captured_at = Column(DateTime, nullable=True)
    file_name = Column(Text, nullable=True)              # encrypted
    file_type = Column(String(120), nullable=True)
    file_size = Column(Integer, nullable=True)
    file_sha256 = Column(String(64), nullable=True)
    file_key = Column(String(200), nullable=True)        # path under VAULT_DIR
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


PREVIEW_USERS = {u.strip() for u in (os.getenv("PREVIEW_USERS") or "").split(",") if u.strip()}


def _user(request: Request) -> uuid.UUID:
    uid = (request.headers.get("x-user-id") or "").strip()
    try:
        u = uuid.UUID(uid)
    except ValueError:
        raise HTTPException(status_code=401, detail="sign in to use your vault")
    if PREVIEW_USERS and str(u) not in PREVIEW_USERS:     # still in preview: only these accounts
        raise HTTPException(status_code=403, detail="the personal vault isn't available on this account yet")
    return u


def _enc(v: Optional[str]) -> Optional[str]:
    if v is None or v == "":
        return v
    out, _ = memory_encryption.encrypt_content(str(v))
    return out


def _dec(v: Optional[str]) -> Optional[str]:
    if not v:
        return v
    out, _ = memory_encryption.decrypt_content(v)
    return out


def _file_cipher():
    svc = memory_encryption
    if svc._aesgcm is None:
        raise HTTPException(status_code=503, detail="vault encryption is not configured")
    return svc._aesgcm


def _write_file(user: uuid.UUID, item_id: uuid.UUID, raw: bytes) -> str:
    nonce = secrets.token_bytes(12)
    blob = nonce + _file_cipher().encrypt(nonce, raw, str(item_id).encode())   # bound to this item
    rel = f"{user}/{item_id}.bin"
    path = VAULT_DIR / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    os.chmod(path, 0o600)
    return rel


def _read_file(item: VaultItem) -> bytes:
    blob = (VAULT_DIR / item.file_key).read_bytes()
    return _file_cipher().decrypt(blob[:12], blob[12:], str(item.id).encode())


def _view(it: VaultItem, full: bool) -> Dict[str, Any]:
    text = _dec(it.text) or ""
    out = {"id": str(it.id), "kind": it.kind, "title": _dec(it.title), "tags": it.tags or [], "place": _dec(it.place),
           "captured_at": it.captured_at.isoformat() if it.captured_at else None, "created_at": it.created_at.isoformat(),
           "has_file": bool(it.file_key), "file_name": _dec(it.file_name), "file_type": it.file_type, "file_size": it.file_size}
    if full:
        out.update(text=text, description=_dec(it.description), extracted_text=_dec(it.extracted_text),
                   file_sha256=it.file_sha256, file_url=f"/api/v1/memory/vault/items/{it.id}/file" if it.file_key else None)
    else:
        out["snippet"] = (text or _dec(it.description) or "")[:200]
    return out


@router.post("/items")
async def save_item(request: Request, payload: Dict[str, Any] = Body(...), session: AsyncSession = Depends(get_session)):
    user = _user(request)
    kind = str(payload.get("kind") or "note")
    if kind not in KINDS:
        raise HTTPException(status_code=422, detail=f"kind must be one of {sorted(KINDS)}")
    title = str(payload.get("title") or "").strip()[:300]
    text = payload.get("text")
    f = payload.get("file") or None
    if not title:
        raise HTTPException(status_code=422, detail="a title is needed (what this is, whose it is)")
    if not text and not f:
        raise HTTPException(status_code=422, detail="give the exact text, a file, or both")
    captured = None
    if payload.get("captured_at"):
        try:
            captured = datetime.fromisoformat(str(payload["captured_at"]).replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            raise HTTPException(status_code=422, detail="captured_at must be an ISO date or date-time")
    it = VaultItem(id=uuid.uuid4(), user_id=user, kind=kind, title=_enc(title), text=_enc(text),
                   description=_enc(payload.get("description")), extracted_text=_enc(payload.get("extracted_text")),
                   tags=[str(t)[:60] for t in (payload.get("tags") or [])][:20], place=_enc(payload.get("place")),
                   captured_at=captured)
    if f:
        data = str(f.get("data") or "")
        data = data.split(",", 1)[1] if data.startswith("data:") else data
        try:
            raw = base64.b64decode(data, validate=False)
        except Exception:
            raise HTTPException(status_code=422, detail="file data must be base64")
        if not raw or len(raw) > MAX_FILE:
            raise HTTPException(status_code=413, detail=f"file must be 1 byte to {MAX_FILE // (1024 * 1024)} MB")
        it.file_name, it.file_type, it.file_size = _enc(str(f.get("name") or "file")[:250]), str(f.get("type") or "application/octet-stream")[:120], len(raw)
        it.file_sha256 = hashlib.sha256(raw).hexdigest()
        it.file_key = _write_file(user, it.id, raw)
    session.add(it)
    await session.commit()
    return _view(it, full=False)


def _score(q_words: List[str], hay: str) -> int:
    return sum(1 for w in q_words if w in hay)


@router.get("/items")
async def list_items(request: Request, q: str = "", kind: Optional[str] = None, limit: int = 20,
                     session: AsyncSession = Depends(get_session)):
    user = _user(request)
    stmt = select(VaultItem).where(VaultItem.user_id == user)
    if kind in KINDS:
        stmt = stmt.where(VaultItem.kind == kind)
    rows = (await session.execute(stmt.order_by(VaultItem.created_at.desc()).limit(2000))).scalars().all()
    words = [w for w in re.findall(r"\w+", (q or "").lower()) if len(w) > 1]
    if not words:
        return {"items": [_view(r, False) for r in rows[:max(1, min(limit, 100))]], "total": len(rows)}
    scored = []
    for r in rows:   # encrypted at rest, so matching happens here, per user
        hay = " ".join(x or "" for x in (_dec(r.title), _dec(r.text), _dec(r.description), _dec(r.extracted_text),
                                          _dec(r.place), _dec(r.file_name), " ".join(r.tags or []))).lower()
        sc = _score(words, hay)
        if sc:
            scored.append((sc, r))
    scored.sort(key=lambda x: (-x[0], -x[1].created_at.timestamp()))
    return {"items": [_view(r, False) for _, r in scored[:max(1, min(limit, 100))]], "total": len(scored)}


async def _mine(session: AsyncSession, user: uuid.UUID, item_id: str) -> VaultItem:
    try:
        it = await session.get(VaultItem, uuid.UUID(item_id))
    except ValueError:
        it = None
    if it is None or it.user_id != user:
        raise HTTPException(status_code=404, detail="no such vault item")
    return it


@router.get("/items/{item_id}")
async def get_item(item_id: str, request: Request, session: AsyncSession = Depends(get_session)):
    return _view(await _mine(session, _user(request), item_id), full=True)


@router.get("/items/{item_id}/file")
async def get_file(item_id: str, request: Request, session: AsyncSession = Depends(get_session)):
    it = await _mine(session, _user(request), item_id)
    if not it.file_key:
        raise HTTPException(status_code=404, detail="this item has no file")
    name = (_dec(it.file_name) or "file").replace('"', "")
    return Response(content=_read_file(it), media_type=it.file_type or "application/octet-stream",
                    headers={"Content-Disposition": f'inline; filename="{name}"', "Cache-Control": "private, no-store"})


@router.delete("/items/{item_id}")
async def delete_item(item_id: str, request: Request, session: AsyncSession = Depends(get_session)):
    it = await _mine(session, _user(request), item_id)
    if it.file_key:
        try:
            (VAULT_DIR / it.file_key).unlink()
        except FileNotFoundError:
            pass
    await session.delete(it)
    await session.commit()
    return {"deleted": item_id}
