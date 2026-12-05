"""Browser requests (marked by the gateway) can only act as the signed-in user."""
import asyncio
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "identity_mod", Path(__file__).resolve().parents[1] / "app" / "identity.py")
identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(identity)


def run(headers, body=b"", method="POST", path="/memory/hash-sphere/extract", qs=b""):
    seen = {}

    async def app(scope, receive, send):
        msg = await receive()
        seen["body"] = msg.get("body", b"")
        seen["qs"] = scope.get("query_string", b"")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    sent = []

    async def send(m):
        sent.append(m)

    chunks = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return chunks.pop(0) if chunks else {"type": "http.disconnect"}

    scope = {"type": "http", "method": method, "path": path, "query_string": qs,
             "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}
    asyncio.run(identity.BindCallerIdentity(app)(scope, receive, send))
    return sent[0]["status"], seen


GW = {"x-rg-via-gateway": "1", "content-type": "application/json"}


def test_body_identity_is_forced_to_the_session_user():
    body = json.dumps({"query": "x", "user_id": "victim", "org_id": "victim-org"}).encode()
    status, seen = run({**GW, "x-user-id": "me", "x-org-id": "my-org"}, body)
    assert status == 200
    assert json.loads(seen["body"]) == {"query": "x", "user_id": "me", "org_id": "my-org"}


def test_missing_user_id_in_body_cannot_mean_all_users():
    status, seen = run({**GW, "x-user-id": "me"}, json.dumps({"query": "x"}).encode())
    assert json.loads(seen["body"])["user_id"] == "me"


def test_shared_agent_memory_cannot_be_written_from_a_browser():
    body = json.dumps({"content": "poison", "agent_hash": "agent_x", "user_id": None}).encode()
    status, seen = run({**GW, "x-user-id": "me"}, body, path="/memory/ingest")
    assert json.loads(seen["body"])["user_id"] == "me"  # becomes the caller's own memory


def test_query_string_identity_is_forced():
    status, seen = run({"x-rg-via-gateway": "1", "x-user-id": "me"}, method="GET",
                       path="/memory/rag/memories", qs=b"user_id=victim&limit=5")
    assert b"user_id=victim" not in seen["qs"] and b"user_id=me" in seen["qs"] and b"limit=5" in seen["qs"]


def test_gateway_request_without_session_is_rejected():
    status, _ = run(GW, json.dumps({"query": "x"}).encode())
    assert status == 401


def test_internal_calls_are_untouched():
    body = json.dumps({"query": "x", "user_id": "u1"}).encode()
    status, seen = run({"content-type": "application/json"}, body)
    assert json.loads(seen["body"])["user_id"] == "u1"
