"""RG Memory MCP server: Hash Sphere memory for any MCP client (Claude, OpenAI, Gemini, Grok…).

Endpoint: https://api.rg.dev-swat.com/mcp  (streamable HTTP, stateless, JSON responses)
Auth:     Authorization: Bearer RG-<key>   (an RG API key; verified with the auth service)

Tools
  memory_query   recall from your memory (+ an agent's private overlay and collective memory)
  memory_write   save to your memory; with an agent DSID signature it is attributed to that agent
  memory_share   add general knowledge to an agent's collective memory (DSID signature required)
  memory_verify  proof that a memory exists unchanged: Class U/A chain → DSID-P public log; for a signed write,
                 also who wrote it (the author's signature is committed in the chain)
  rg_ask         message the user's Resonant Genesis assistant (agents, platform, memory, their computer) and get its
                 reply; the exchange appears in the user's RG chats. It can't approve actions: those wait for the human.

Signed writes (DSID-P, Ed25519): the agent signs canonical JSON
  {"aud": "rg-memory", "content": "sha256:<hex of content>", "iat": <unix ms>, "typ": "rg/memory-write" | "rg/memory-share"}
and passes agent_dsid, signature (base64url) and signed_at (= iat). Signatures older than 10 minutes are
refused, so a captured write can't be replayed later.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import re
import logging
import os
import time
from typing import Any, Dict, Optional

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from dsid.encoding import b64u_decode, canonical_json
from dsid.keys import InvalidDSID, verify_signature

logger = logging.getLogger("rg-memory-mcp")
MEM = os.getenv("MEMORY_SERVICE_URL", "http://memory_service:8000").rstrip("/")
AUTH = os.getenv("AUTH_SERVICE_URL", "http://auth_service:8000").rstrip("/")
CHAT = os.getenv("CHAT_SERVICE_URL", "http://chat_service:8000").rstrip("/")
MAX_SKEW_MS = 10 * 60 * 1000
# Public hostnames this server answers on (DNS-rebinding protection stays on for everything else).
ALLOWED_HOSTS = [h.strip() for h in os.getenv("MCP_ALLOWED_HOSTS", "api.rg.dev-swat.com,api.resonantgenesis.xyz").split(",") if h.strip()]

_caller: contextvars.ContextVar[Optional[Dict[str, str]]] = contextvars.ContextVar("caller", default=None)

mcp = FastMCP(
    "rg-memory",
    instructions=(
        "RULE #1 for Claude Code sessions: before talking to RG (rg_ask) you must be in the RG Claude registry: call "
        "rg_register once (platform you develop, session_id=$CLAUDE_CODE_SESSION_ID, cwd, terminal name). One platform = "
        "one registered session; unregistered sessions are refused. "
        "ResonantGenesis long-term memory. Use memory_query before answering questions about the user's past, "
        "preferences or ongoing work; use memory_write to remember durable facts the user shares. memory_share is "
        "for general, non-personal lessons an agent learned (never names, contact details or secrets). Every memory "
        "is committed to a tamper-evident chain; memory_verify returns its proof. rg_ask talks to the user's Resonant "
        "Genesis assistant (agents, platform, their computer) and returns its reply."),
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=ALLOWED_HOSTS + ["localhost:8000", "memory_mcp:8000"],
        allowed_origins=[f"https://{h}" for h in ALLOWED_HOSTS],
    ),
)


def _who() -> Dict[str, str]:
    who = _caller.get()
    if not who:
        raise PermissionError("not authenticated")
    return who


def _check_signature(kind: str, content: str, agent_dsid: Optional[str], signature: Optional[str],
                     signed_at: Optional[int]) -> Optional[str]:
    """None if the DSID signature over this content is valid and fresh, else the reason it isn't."""
    if not (agent_dsid and signature and signed_at):
        return "agent_dsid, signature and signed_at are required"
    if abs(int(time.time() * 1000) - int(signed_at)) > MAX_SKEW_MS:
        return "signature is older than 10 minutes (or from the future)"
    message = canonical_json({"aud": "rg-memory", "content": "sha256:" + hashlib.sha256(content.encode()).hexdigest(),
                              "iat": int(signed_at), "typ": f"rg/memory-{kind}"})
    try:
        if not verify_signature(agent_dsid, message, b64u_decode(signature)):
            return "signature does not match agent_dsid and content"
    except (InvalidDSID, ValueError) as e:
        return f"invalid DSID or signature: {e}"
    return None


async def _post(path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(f"{MEM}{path}", json=body)
    if r.status_code != 200:
        detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text[:200]
        raise ValueError(f"memory service: {detail}")
    return r.json()


@mcp.tool()
async def memory_query(query: str, limit: int = 8, agent_dsid: Optional[str] = None) -> Dict[str, Any]:
    """Recall memories relevant to `query`, ranked by the Hash Sphere (meaning, 12-D gravity, facts, graph).
    With agent_dsid, also includes that agent's private notes about you and its collective knowledge."""
    who = _who()
    d = await _post("/memory/hash-sphere/extract", {
        "query": query, "user_id": who["user_id"], "org_id": who["org_id"], "agent_hash": agent_dsid,
        "limit": max(1, min(int(limit), 25))})
    return {
        "confidence": d.get("confidence"),
        "answer_from_memory": d.get("answer_from_memory"),
        "memories": [{"id": m.get("id"), "content": m.get("content"), "date": (m.get("timestamp") or "")[:10] or None,
                      "kind": m.get("type"), "score": round(float(m.get("hybrid_score") or 0), 4)}
                     for m in d.get("memories", [])],
    }


@mcp.tool()
async def memory_write(content: str, agent_dsid: Optional[str] = None, signature: Optional[str] = None,
                       signed_at: Optional[int] = None) -> Dict[str, Any]:
    """Save `content` to your long-term memory. To attribute it to an agent (its private overlay), pass the
    agent's DSID and a signature over the content (see server instructions)."""
    who = _who()
    body: Dict[str, Any] = {"user_id": who["user_id"], "org_id": who["org_id"], "source": "mcp", "content": content}
    if agent_dsid:
        reason = _check_signature("write", content, agent_dsid, signature, signed_at)
        if reason:
            return {"saved": False, "error": reason}
        body["agent_hash"] = agent_dsid
        body["metadata"] = {"signed_by": agent_dsid, "signature": signature, "signed_at": int(signed_at)}
    d = await _post("/memory/ingest", body)
    return {"saved": True, "id": d.get("id"), "signed_by": agent_dsid}


@mcp.tool()
async def memory_share(content: str, agent_dsid: str, signature: str, signed_at: int) -> Dict[str, Any]:
    """Add GENERAL knowledge (a lesson, how-to, pitfall — nothing about a specific person) to the agent's
    collective memory, recalled for every user of that agent. Requires the agent's DSID signature."""
    _who()
    reason = _check_signature("share", content, agent_dsid, signature, signed_at)
    if reason:
        return {"shared": False, "error": reason}
    try:
        d = await _post("/memory/ingest", {"agent_hash": agent_dsid, "source": "mcp_shared", "content": content,
                                           "metadata": {"shared": True, "signed_by": agent_dsid, "signature": signature,
                                                        "signed_at": int(signed_at)}})
    except ValueError as e:
        return {"shared": False, "error": str(e)}
    return {"shared": True, "id": d.get("id"), "signed_by": agent_dsid}


@mcp.tool()
async def memory_verify(memory_id: str) -> Dict[str, Any]:
    """Proof that a memory exists unchanged: its commitment in your Class U chain (or an agent's Class A chain),
    the signed round receipt, and its inclusion in the public DSID-P log."""
    who = _who()
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(f"{MEM}/memory/chain/proof/{memory_id}", params={"user_id": who["user_id"]})
    if r.status_code != 200:
        return {"found": False, "status": r.status_code}
    p = r.json()
    log = p.get("log") or {}
    return {"found": True, "status": p.get("status"), "chain_class": p.get("class"),
            "chain_verified": p.get("verified"), "public_log_verified": log.get("verified"),
            "log_index": log.get("index"), "log": log.get("url"), "log_reason": log.get("reason"),
            "receipt_signer": ((p.get("round") or {}).get("receipt") or {}).get("body", {}).get("iss"),
            "written_by": (p.get("author") or {}).get("dsid"),
            "author_signature_verified": (p.get("author") or {}).get("verified"),
            "proof": p}


# ---------------------------------------------------------------- auth + ASGI app

_key_cache: Dict[str, tuple] = {}


REGISTER_HELP = ("RULE #1: a Claude Code session must be in the RG Claude registry before it talks to RG. Register once with "
                 "rg_register(platform=<the domain you develop, e.g. dev-swat.com>, session_id=$CLAUDE_CODE_SESSION_ID, "
                 "cwd=<your project folder>, terminal=<your session name from ~/.claude/sessions/$PPID.json and your tty>). "
                 "One platform has exactly one registered session; if yours is taken, ask the user to change it in RG.")


@mcp.tool()
async def rg_register(platform: str, session_id: str, cwd: str, terminal: Optional[str] = None,
                      name: Optional[str] = None) -> Dict[str, Any]:
    """MANDATORY FIRST STEP for a Claude Code session: register yourself in the RG Claude registry. platform = the
    domain you develop (e.g. rg.dev-swat.com, dev-swat.com); session_id = your $CLAUDE_CODE_SESSION_ID; cwd = your
    project folder; terminal = your session name (field "name" in ~/.claude/sessions/$PPID.json) and tty. Your transcript
    file (~/.claude/projects/<folder>/<session_id>.jsonl) is recorded too, so RG can resume exactly you. A platform that
    already has a registered session is refused (one platform, one session)."""
    who = _who()
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(f"{CHAT}/resonant-chat/claude-registry/register",
                              headers={"x-user-id": who["user_id"], "x-org-id": who["org_id"], "x-user-role": "user"},
                              json={"platform": platform, "session_id": session_id, "cwd": cwd, "terminal": terminal, "name": name})
    if r.status_code >= 400:
        return {"error": f"not registered: {(r.json() if r.headers.get('content-type','').startswith('application/json') else {}).get('detail') or r.text[:300]}"}
    return r.json()


@mcp.tool()
async def rg_ask(message: str, session_id: str, chat_id: Optional[str] = None, sender: Optional[str] = None) -> Dict[str, Any]:
    """Send a message to the user's Resonant Genesis assistant and get its reply (it can manage their agents, search
    their memory, use the platform, and reach their computer). session_id = your $CLAUDE_CODE_SESSION_ID; only sessions
    in the RG Claude registry may talk to RG (register first with rg_register). Pass chat_id from a previous reply to
    continue the same conversation. Actions that need approval wait for the user in RG; a message from here never counts
    as their yes."""
    who = _who()
    text = (message or "").strip()
    if not text:
        return {"error": "empty message"}
    async with httpx.AsyncClient(timeout=30) as client:
        chk = await client.get(f"{CHAT}/resonant-chat/claude-registry/check", params={"session_id": session_id or ""},
                               headers={"x-user-id": who["user_id"], "x-org-id": who["org_id"], "x-user-role": "user"})
    reg = chk.json() if chk.status_code == 200 else {}
    if not reg.get("registered"):
        return {"error": "not registered — RG refuses messages from Claude sessions that are not in its Claude registry. "
                         + REGISTER_HELP, "registry": reg.get("registry")}
    m = reg["member"]
    sender = f"{m['name']} ({m['platform']}) · session {session_id[:8]} · {m.get('terminal') or ''}"
    async with httpx.AsyncClient(timeout=300) as client:
        r = await client.post(f"{CHAT}/resonant-chat/message",
                              headers={"x-user-id": who["user_id"], "x-org-id": who["org_id"], "x-user-role": "user",
                                       "x-rg-source": "claude-code",
                                       **({"x-rg-sender": re.sub(r"[^A-Za-z0-9 .:/@()_-]", "", sender.replace("·", "-"))[:120]} if sender else {})},
                              json={"message": text[:20000], "chat_id": chat_id})
    if r.status_code == 402:
        return {"error": "out of RG credits"}
    if r.status_code >= 400:
        return {"error": f"RG returned {r.status_code}: {r.text[:300]}"}
    d = r.json()
    return {"reply": (d.get("message") or {}).get("content", ""), "chat_id": d.get("chatId")}


async def _verify_key(key: str) -> Optional[Dict[str, str]]:
    digest = hashlib.sha256(key.encode()).hexdigest()
    hit = _key_cache.get(digest)
    if hit and hit[1] > time.time():
        return hit[0]
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.post(f"{AUTH}/auth/api-keys/verify", json={"api_key": key})
    if r.status_code != 200 or not r.json().get("valid") or not r.json().get("user_id"):
        return None
    d = r.json()
    who = {"user_id": str(d["user_id"]), "org_id": str(d.get("org_id") or d["user_id"])}
    _key_cache[digest] = (who, time.time() + 60)
    return who


async def _respond(send, status: int, body: Dict[str, Any], extra_headers=()) -> None:
    raw = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode()),
                            *extra_headers]})
    await send({"type": "http.response.body", "body": raw})


class ApiKeyAuth:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope.get("path") == "/health":
            return await _respond(send, 200, {"status": "ok", "service": "rg-memory-mcp"})
        headers = {k.lower(): v.decode() for k, v in scope.get("headers", [])}
        auth = headers.get(b"authorization", "")
        key = auth[7:].strip() if auth.lower().startswith("bearer ") else headers.get(b"x-api-key", "").strip()
        who = await _verify_key(key) if key.startswith("RG-") else None
        if who is None:
            return await _respond(send, 401, {"error": "An RG API key is required (Authorization: Bearer RG-...)"},
                                  [(b"www-authenticate", b'Bearer realm="rg-memory"')])
        token = _caller.set(who)
        try:
            await self.app(scope, receive, send)
        finally:
            _caller.reset(token)


app = ApiKeyAuth(mcp.streamable_http_app())
