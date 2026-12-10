"""Bind browser requests to the caller's verified identity.

The memory API takes user_id / org_id in request bodies and query strings, which is right for
internal callers (chat, agent engine) on the private network but must never be trusted from a
browser. The gateway marks every request it forwards with `x-rg-via-gateway: 1` (clients cannot
set it) and adds the verified `x-user-id` / `x-org-id` from the session. For those requests this
middleware:

  - rejects them (401) when there is no verified user;
  - overwrites user_id / org_id in the JSON body and query string with the verified values, so a
    caller can only ever read or write their own memories (and never the shared, user-less
    agent memory, which only internal services may write).
"""
from __future__ import annotations

import json
from urllib.parse import parse_qsl, urlencode

VIA_GATEWAY = b"x-rg-via-gateway"
_IDENTITY_KEYS = ("user_id", "org_id")


def _headers(scope) -> dict:
    return {k.lower(): v for k, v in scope.get("headers", [])}


async def _reject(send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


def _bind(obj, user_id: str, org_id: str):
    if isinstance(obj, dict):
        return {**obj, "user_id": user_id, "org_id": org_id}
    if isinstance(obj, list):  # batch payloads
        return [_bind(x, user_id, org_id) if isinstance(x, dict) else x for x in obj]
    return obj


class BindCallerIdentity:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        h = _headers(scope)
        if h.get(VIA_GATEWAY) != b"1":
            return await self.app(scope, receive, send)  # internal call on the private network

        path = scope.get("path", "")
        # Static visualizer pages carry no data (their own fetches authenticate); embedded as iframes.
        is_static_page = scope.get("method") == "GET" and path.startswith("/memory/visualizer/")
        public_status = scope.get("method") == "GET" and path == "/memory/chain/status"   # counts only (DSID page)
        if path in ("/health", "/") or path.startswith(("/docs", "/openapi", "/public/")) or is_static_page or public_status:
            return await self.app(scope, receive, send)

        user_id = (h.get(b"x-user-id") or b"").decode().strip()
        if not user_id or user_id in ("anonymous", "None", "null"):
            return await _reject(send, 401, "Sign in required")
        org_id = (h.get(b"x-org-id") or b"").decode().strip() or user_id

        scope = dict(scope)
        # Query string: force identity params.
        qs = [(k, v) for k, v in parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
              if k not in _IDENTITY_KEYS]
        qs += [("user_id", user_id), ("org_id", org_id)]
        scope["query_string"] = urlencode(qs).encode()

        content_type = (h.get(b"content-type") or b"").decode().lower()
        if scope.get("method") not in ("POST", "PUT", "PATCH") or "application/json" not in content_type:
            return await self.app(scope, receive, send)

        # JSON body: read fully, force identity fields, replay.
        chunks = []
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunks.append(message.get("body", b""))
            more = message.get("more_body", False)
        raw = b"".join(chunks)
        try:
            data = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return await _reject(send, 400, "Invalid JSON body")
        new_body = json.dumps(_bind(data, user_id, org_id)).encode()
        scope["headers"] = [(k, v) for k, v in scope["headers"] if k.lower() != b"content-length"] + \
                           [(b"content-length", str(len(new_body)).encode())]
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": new_body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
