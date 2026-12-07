"""Memory chain: dual-class, append-only proof of every memory (RFC-0002 Wave 4, on DSID-P).

Class U  one chain per user          (memories that belong to a user, with or without an agent)
Class A  one chain per agent          (the agent's shared, collective memory: agent_hash, no user)

1. On ingest, each memory gets a commitment (hashes only: memory id, content hash, 12-D position
   hash, class, chain key) and an RFC 6962 leaf. Chain keys are HMAC(secret, "U:<user>") or
   HMAC(secret, "A:<agent>"), so neither the database export nor the public log names anyone.
2. Every MEMORY_CHAIN_SEAL_SECONDS, `seal()` turns each chain's pending entries into a block
   (Merkle root, linked to that chain's previous block), then signs one DSID-P receipt for the
   round: a Merkle root over the round's block hashes. The receipts form the memory service's own
   receipt chain (seq/prev), which the log enforces, so history can't be rewritten or forked.
3. `publish()` submits unpublished receipts, in order, to the DSID-P log (log.dsid.dev-swat.com).
4. `proof()` returns everything an owner needs to verify a memory offline: leaf → block root →
   round root → signed receipt → log index (the log serves the inclusion proof for that index).

Content never leaves the database; only the round roots are public.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import MemoryChainBatch, MemoryChainBlock, MemoryChainEntry
from ..vendor.dsid import KeyPair, ReceiptChain, make_action, merkle
from ..vendor.dsid.encoding import canonical_json

logger = logging.getLogger(__name__)

COMMITMENT_VERSION = 1
ACTION_NAME = "memory:checkpoint"
_SEAL_LOCK_ID = 7_202_612  # pg advisory lock: one sealer at a time


def _env(name: str) -> str:
    return (os.getenv(name) or "").strip()


def log_url() -> str:
    return _env("MEMORY_DSID_LOG_URL") or "https://log.dsid.dev-swat.com"


# The production log's identity (its checkpoints are signed by this key); pinned so a proof can't be
# "verified" against some other log. Override only when pointing MEMORY_DSID_LOG_URL elsewhere.
DEFAULT_LOG_ID = "dsid:z6MkgCo2sJcG1HKwNrGArqyLwAbYCiy6kroZQcYFghZNmyy2"


def log_id() -> str:
    return _env("MEMORY_DSID_LOG_ID") or DEFAULT_LOG_ID


def _secret() -> Optional[bytes]:
    s = _env("MEMORY_CHAIN_SECRET")
    return s.encode() if s else None


def signer() -> Optional[KeyPair]:
    seed = _env("MEMORY_DSID_SEED")
    if not seed:
        return None
    try:
        return KeyPair.from_seed(bytes.fromhex(seed))
    except ValueError:
        logger.error("MEMORY_DSID_SEED must be 32 bytes of hex")
        return None


def enabled() -> bool:
    return _secret() is not None and signer() is not None


def chain_for(user_id: Optional[str], agent_hash: Optional[str]) -> Optional[tuple]:
    """(class, key) for a memory: Class U if it has a user, Class A if it is an agent's shared memory."""
    secret = _secret()
    if secret is None:
        return None
    if user_id:
        owner = f"U:{user_id}"
    elif agent_hash:
        owner = f"A:{agent_hash}"
    else:
        return None
    return owner[0], hmac.new(secret, owner.encode(), hashlib.sha256).hexdigest()


def commitment(memory_id: str, content_hash: Optional[str], position_hash: Optional[str],
               chain_class: str, chain_key: str, author: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    c = {"v": COMMITMENT_VERSION, "memory": str(memory_id), "content": content_hash or "",
         "position": position_hash or "", "class": chain_class, "chain": chain_key}
    if author:
        # v2: the writer's own DSID-P signature is committed too, so the proof shows who wrote it.
        c["v"] = 2
        c["author"] = author
    return c


AUTHOR_KINDS = ("write", "share")
MAX_AUTHOR_SKEW_MS = 10 * 60 * 1000


def author_message(kind: str, raw_content_digest: str, signed_at: int) -> bytes:
    """What an author signs for a memory write (same as the MCP server's documented format)."""
    return canonical_json({"aud": "rg-memory", "content": raw_content_digest, "iat": int(signed_at),
                           "typ": f"rg/memory-{kind}"})


def check_author(content: str, metadata: Optional[Dict[str, Any]], *, now_ms: Optional[int] = None
                 ) -> Optional[Dict[str, Any]]:
    """Validate a signed write. Returns the author record to commit, None if unsigned; raises ValueError if the
    signature is present but wrong (a forged attribution must never be stored)."""
    from ..vendor.dsid.encoding import b64u_decode
    from ..vendor.dsid.keys import InvalidDSID, verify_signature
    import time as _time
    m = metadata or {}
    dsid, sig, at = m.get("signed_by"), m.get("signature"), m.get("signed_at")
    if not (dsid or sig or at):
        return None
    if not (isinstance(dsid, str) and isinstance(sig, str) and isinstance(at, int)):
        raise ValueError("signed_by, signature and signed_at must all be given")
    now = int(_time.time() * 1000) if now_ms is None else now_ms
    if abs(now - at) > MAX_AUTHOR_SKEW_MS:
        raise ValueError("signature is older than 10 minutes (or from the future)")
    kind = "share" if m.get("shared") else "write"
    digest = "sha256:" + hashlib.sha256(content.encode()).hexdigest()
    try:
        ok = verify_signature(dsid, author_message(kind, digest, at), b64u_decode(sig))
    except (InvalidDSID, ValueError) as e:
        raise ValueError(f"invalid DSID or signature: {e}") from None
    if not ok:
        raise ValueError("signature does not match signed_by and content")
    return {"dsid": dsid, "kind": kind, "content": digest, "iat": at, "sig": sig}


def verify_author(author: Dict[str, Any]) -> bool:
    """Re-check a committed author signature (needs nothing but the commitment)."""
    from ..vendor.dsid.encoding import b64u_decode
    from ..vendor.dsid.keys import verify_signature
    try:
        return verify_signature(author["dsid"], author_message(author["kind"], author["content"], author["iat"]),
                                b64u_decode(author["sig"]))
    except (KeyError, ValueError, TypeError):
        return False


def leaf_of(commit: Dict[str, Any]) -> bytes:
    return merkle.leaf_hash(canonical_json(commit))


def block_hash_of(chain_class: str, chain_key: str, height: int, prev_hash: Optional[str],
                  merkle_root: str, size: int) -> str:
    header = {"class": chain_class, "chain": chain_key, "height": height, "prev": prev_hash,
              "root": merkle_root, "size": size}
    return hashlib.sha256(canonical_json(header)).hexdigest()


async def record(session: AsyncSession, *, memory_id, user_id: Optional[str], agent_hash: Optional[str],
                 content_hash: Optional[str], position_hash: Optional[str],
                 author: Optional[Dict[str, Any]] = None) -> bool:
    """Queue a memory's commitment for the next seal. Idempotent per memory. Returns False if disabled."""
    chain = chain_for(user_id, agent_hash)
    if chain is None:
        return False
    chain_class, chain_key = chain
    commit = commitment(str(memory_id), content_hash, position_hash, chain_class, chain_key, author)
    exists = await session.get(MemoryChainEntry, memory_id if isinstance(memory_id, uuid.UUID) else uuid.UUID(str(memory_id)))
    if exists:
        return True
    session.add(MemoryChainEntry(memory_id=memory_id, chain_class=chain_class, chain_key=chain_key,
                                 commitment=commit, leaf=leaf_of(commit).hex()))
    await session.commit()
    return True


async def seal(session: AsyncSession) -> Optional[Dict[str, Any]]:
    """Seal pending entries into per-chain blocks and sign one receipt for the round."""
    key = signer()
    if key is None or _secret() is None:
        return None
    got = (await session.execute(text("SELECT pg_try_advisory_xact_lock(:k)"), {"k": _SEAL_LOCK_ID})).scalar()
    if not got:
        return None

    pending = (await session.execute(
        select(MemoryChainEntry).where(MemoryChainEntry.block_id.is_(None))
        .order_by(MemoryChainEntry.chain_class, MemoryChainEntry.chain_key, MemoryChainEntry.created_at,
                  MemoryChainEntry.memory_id)
    )).scalars().all()
    if not pending:
        await session.rollback()
        return None

    chains: Dict[tuple, List[MemoryChainEntry]] = {}
    for e in pending:
        chains.setdefault((e.chain_class, e.chain_key), []).append(e)

    blocks: List[MemoryChainBlock] = []
    for (cclass, ckey), entries in chains.items():
        last = (await session.execute(
            select(MemoryChainBlock).where(MemoryChainBlock.chain_class == cclass, MemoryChainBlock.chain_key == ckey)
            .order_by(MemoryChainBlock.height.desc()).limit(1)
        )).scalar_one_or_none()
        height = (last.height + 1) if last else 0
        prev = last.block_hash if last else None
        root = merkle.root([bytes.fromhex(e.leaf) for e in entries]).hex()
        block = MemoryChainBlock(chain_class=cclass, chain_key=ckey, height=height, prev_hash=prev,
                                 merkle_root=root, size=len(entries),
                                 block_hash=block_hash_of(cclass, ckey, height, prev, root, len(entries)))
        session.add(block)
        await session.flush()
        for e in entries:
            e.block_id = block.id
        blocks.append(block)

    blocks.sort(key=lambda b: b.id)
    round_root = merkle.root([merkle.leaf_hash(bytes.fromhex(b.block_hash)) for b in blocks]).hex()

    head = (await session.execute(
        select(MemoryChainBatch).order_by(MemoryChainBatch.receipt_seq.desc()).limit(1)
    )).scalar_one_or_none()
    chain = ReceiptChain(key, head.receipt_seq, head.receipt_id) if head else ReceiptChain(key)
    receipt = chain.append(make_action(
        "memory", ACTION_NAME, root="sha256:" + round_root, blocks=len(blocks), entries=len(pending),
        v=COMMITMENT_VERSION,
    ))
    batch = MemoryChainBatch(merkle_root=round_root, block_count=len(blocks), entry_count=len(pending),
                             receipt_seq=receipt["seq"], receipt_id=receipt.id, statement=receipt.to_dict())
    session.add(batch)
    await session.flush()
    for b in blocks:
        b.batch_id = batch.id
    await session.commit()
    logger.info("Memory chain: sealed %d entries into %d blocks (receipt seq %d)",
                len(pending), len(blocks), receipt["seq"])
    return {"batch": batch.id, "blocks": len(blocks), "entries": len(pending), "seq": receipt["seq"]}


async def publish(session: AsyncSession) -> int:
    """Submit unpublished receipts to the DSID-P log, oldest first. Stops at the first failure
    (the log requires each receipt to extend the previous one)."""
    rows = (await session.execute(
        select(MemoryChainBatch).where(MemoryChainBatch.log_index.is_(None)).order_by(MemoryChainBatch.receipt_seq)
    )).scalars().all()
    published = 0
    async with httpx.AsyncClient(timeout=15.0) as client:
        for batch in rows:
            try:
                resp = await client.post(f"{log_url()}/v0/statements", json=batch.statement)
            except httpx.HTTPError as e:
                logger.warning("Memory chain: log unreachable (%s); will retry", e)
                break
            if resp.status_code not in (200, 201):
                logger.warning("Memory chain: log rejected seq %d: %s %s", batch.receipt_seq, resp.status_code,
                               resp.text[:200])
                break
            batch.log_index = int(resp.json()["index"])
            batch.published_at = datetime.now(timezone.utc)
            await session.commit()
            published += 1
    return published


async def proof(session: AsyncSession, memory_id: str) -> Optional[Dict[str, Any]]:
    """Inclusion proof for one memory: leaf → block → round → signed receipt → log index."""
    entry = await session.get(MemoryChainEntry, uuid.UUID(str(memory_id)))
    if entry is None:
        return None
    out: Dict[str, Any] = {"memory_id": str(memory_id), "class": entry.chain_class, "chain": entry.chain_key,
                           "commitment": entry.commitment, "leaf": entry.leaf, "status": "pending"}
    if entry.block_id is None:
        return out
    block = await session.get(MemoryChainBlock, entry.block_id)
    siblings = (await session.execute(
        select(MemoryChainEntry).where(MemoryChainEntry.block_id == block.id)
        .order_by(MemoryChainEntry.created_at, MemoryChainEntry.memory_id)
    )).scalars().all()
    leaves = [bytes.fromhex(e.leaf) for e in siblings]
    idx = [e.memory_id for e in siblings].index(entry.memory_id)
    out["status"] = "sealed"
    out["block"] = {"height": block.height, "prev": block.prev_hash, "root": block.merkle_root, "size": block.size,
                    "hash": block.block_hash, "index": idx,
                    "path": [h.hex() for h in merkle.inclusion_proof(leaves, idx)]}
    if block.batch_id is None:
        return out
    batch = await session.get(MemoryChainBatch, block.batch_id)
    round_blocks = (await session.execute(
        select(MemoryChainBlock).where(MemoryChainBlock.batch_id == batch.id).order_by(MemoryChainBlock.id)
    )).scalars().all()
    bleaves = [merkle.leaf_hash(bytes.fromhex(b.block_hash)) for b in round_blocks]
    bidx = [b.id for b in round_blocks].index(block.id)
    out["round"] = {"root": batch.merkle_root, "index": bidx, "size": len(round_blocks),
                    "path": [h.hex() for h in merkle.inclusion_proof(bleaves, bidx)],
                    "receipt": batch.statement}
    if batch.log_index is not None:
        out["status"] = "published"
        out["log"] = {"url": log_url(), "index": batch.log_index,
                      "inclusion": f"{log_url()}/v0/statements/{batch.receipt_id}/inclusion"}
    return out


def verify(p: Dict[str, Any]) -> bool:
    """Check a proof from `proof()` offline (everything except the log's own inclusion proof)."""
    from ..vendor.dsid.statement import parse_statement
    try:
        leaf = leaf_of(p["commitment"])
        if leaf.hex() != p["leaf"]:
            return False
        b = p["block"]
        if not merkle.verify_inclusion(leaf, b["index"], b["size"], [bytes.fromhex(h) for h in b["path"]],
                                       bytes.fromhex(b["root"])):
            return False
        c = p["commitment"]
        if block_hash_of(c["class"], c["chain"], b["height"], b["prev"], b["root"], b["size"]) != b["hash"]:
            return False
        r = p["round"]
        if not merkle.verify_inclusion(merkle.leaf_hash(bytes.fromhex(b["hash"])), r["index"], r["size"],
                                       [bytes.fromhex(h) for h in r["path"]], bytes.fromhex(r["root"])):
            return False
        receipt = parse_statement(r["receipt"])  # checks the signature against the issuer DSID
        if c.get("author") is not None and not verify_author(c["author"]):
            return False
        return receipt["action"]["root"] == "sha256:" + r["root"]
    except (KeyError, ValueError, TypeError):
        return False


async def log_inclusion(p: Dict[str, Any]) -> Dict[str, Any]:
    """Fetch and verify the log's inclusion proof for a published round receipt.
    Returns {"verified": True, "epoch": n} or {"verified": False, "reason": "..."}."""
    from ..vendor.dsid.checkpoint import verify_inclusion
    from ..vendor.dsid.statement import VerificationError, parse_statement
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(p["log"]["inclusion"])
        if resp.status_code != 200:
            detail = (resp.json() or {}).get("detail", "") if resp.headers.get("content-type", "").startswith("application/json") else ""
            return {"verified": False, "reason": detail or f"log returned {resp.status_code}"}
        data = resp.json()
        receipt = parse_statement(p["round"]["receipt"])
        if data.get("index") != p["log"]["index"]:
            return {"verified": False, "reason": "log index mismatch"}
        cp = verify_inclusion(receipt, index=data["index"], proof_hex=data["proof"], checkpoint=data["checkpoint"],
                              trusted_logs={log_id()})
        return {"verified": True, "epoch": cp["epoch"], "tree_size": cp["size"], "log_id": log_id()}
    except (VerificationError, KeyError, TypeError, ValueError) as e:
        return {"verified": False, "reason": str(e)}
    except httpx.HTTPError as e:
        return {"verified": False, "reason": f"log unreachable: {e}"}


async def run_once(session_factory) -> Dict[str, Any]:
    async with session_factory() as s:
        sealed = await seal(s)
    async with session_factory() as s:
        published = await publish(s)
    return {"sealed": sealed, "published": published}


async def pending_count(session: AsyncSession) -> int:
    return int((await session.execute(
        select(func.count()).select_from(MemoryChainEntry).where(MemoryChainEntry.block_id.is_(None))
    )).scalar() or 0)
