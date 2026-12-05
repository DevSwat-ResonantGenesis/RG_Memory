"""End-to-end test of the RG Memory MCP server through the public endpoint (throwaway user + key)."""
import hashlib, json, os, subprocess, sys, time
import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "vendor"))
from dsid import KeyPair  # noqa: E402
from dsid.encoding import b64u_encode, canonical_json  # noqa: E402

API = "https://api.rg.dev-swat.com"
SSH = ["ssh", "-i", os.path.expanduser("~/.ssh/dsid_do_ed25519"), "root@134.199.138.56"]
DC = "cd /home/deploy/RG_core/slim && docker compose --env-file ../.env.production"
results = []


def check(label, ok, extra=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + label + (f"  [{extra}]" if extra and not ok else ""))


def sh(cmd):
    return subprocess.run(SSH + [cmd], check=True, capture_output=True, text=True).stdout


# throwaway user + RG API key
email, pw = f"rg-smoke-{int(time.time())}@example.com", "Smoke-test-pass-9481"
assert requests.post(f"{API}/auth/register", json={"email": email, "password": pw}, timeout=30).ok
sh(f"{DC} exec -T postgres psql -U resonant -d resonant -qAtc \"UPDATE users SET email_verified=true WHERE email='{email}' AND email LIKE 'rg-smoke-%@example.com'\"")
tok = requests.post(f"{API}/auth/login", json={"email": email, "password": pw}, timeout=30).json()["access_token"]
r = requests.post(f"{API}/auth/api-keys", json={"name": "mcp-e2e", "expires_in_days": 1},
                  headers={"Authorization": f"Bearer {tok}"}, timeout=30)
key = (r.json() or {}).get("token")
check(f"API key created ({r.status_code})", r.ok and key and key.startswith("RG-"), r.text[:150])

H = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
_id = 0


def rpc(method, params=None, headers=H):
    global _id
    _id += 1
    r = requests.post(f"{API}/mcp", json={"jsonrpc": "2.0", "id": _id, "method": method, "params": params or {}},
                      headers=headers, timeout=90)
    return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text)


def call(name, **args):
    code, d = rpc("tools/call", {"name": name, "arguments": args})
    if code != 200 or "result" not in d:
        return {"_error": f"{code} {str(d)[:200]}"}
    res = d["result"]
    if res.get("structuredContent"):
        return res["structuredContent"].get("result", res["structuredContent"])
    return json.loads(res["content"][0]["text"]) if res.get("content") else res


def sign(kp, kind, content):
    iat = int(time.time() * 1000)
    msg = canonical_json({"aud": "rg-memory", "content": "sha256:" + hashlib.sha256(content.encode()).hexdigest(),
                          "iat": iat, "typ": f"rg/memory-{kind}"})
    return {"agent_dsid": kp.dsid, "signature": b64u_encode(kp.sign(msg)), "signed_at": iat}


code, _ = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "1"}},
              headers={k: v for k, v in H.items() if k != "Authorization"})
check(f"no API key is refused ({code})", code == 401)
code, _ = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "1"}},
              headers={**H, "Authorization": "Bearer RG-fake.key"})
check(f"wrong API key is refused ({code})", code == 401)
code, d = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "1"}})
check(f"initialize ({code}) server={d.get('result', {}).get('serverInfo', {}).get('name') if isinstance(d, dict) else d}", code == 200)
code, d = rpc("tools/list")
names = sorted(t["name"] for t in d.get("result", {}).get("tools", [])) if isinstance(d, dict) else []
check(f"tools: {names}", names == ["memory_query", "memory_share", "memory_verify", "memory_write"])

agent = KeyPair.generate()
w1 = call("memory_write", content="I am planning a trip to Kyoto in March to see the plum blossoms.")
check(f"unsigned write saved", w1.get("saved"), str(w1))
fact = "My preferred code review style is short comments with concrete suggestions."
w2 = call("memory_write", content=fact, **sign(agent, "write", fact))
check(f"DSID-signed write attributed to agent", w2.get("saved") and w2.get("signed_by") == agent.dsid, str(w2))
forged = sign(agent, "write", "something else")
w3 = call("memory_write", content=fact, **forged)
check(f"forged signature refused", w3.get("saved") is False, str(w3))
lesson = "When rate limited by an API, back off exponentially with jitter instead of retrying immediately."
s1 = call("memory_share", content=lesson, **sign(agent, "share", lesson))
check(f"signed share to agent's collective memory", s1.get("shared"), str(s1))
pii = "Customer support contact is ops@example.com for refunds."
s2 = call("memory_share", content=pii, **sign(agent, "share", pii))
check(f"personal content refused from collective memory", s2.get("shared") is False, str(s2))
time.sleep(3)
q1 = call("memory_query", query="where am I traveling in spring?")
check(f"query recalls the trip", any("Kyoto" in (m.get("content") or "") for m in q1.get("memories", [])), str(q1)[:200])
q2 = call("memory_query", query="how should I handle API rate limits?", agent_dsid=agent.dsid)
check(f"query as the agent gets its collective lesson", any("back off" in (m.get("content") or "") for m in q2.get("memories", [])), str(q2)[:200])

sh(f"{DC} exec -T memory_service python -c \"import urllib.request as u; print(u.urlopen(u.Request('http://localhost:8000/memory/chain/seal', method='POST'), timeout=60).read()[:200])\"")
v = {}
for _ in range(30):  # public log signs a checkpoint every 60 s
    v = call("memory_verify", memory_id=w2["id"])
    if v.get("public_log_verified") or v.get("log_reason", "").find("not covered") < 0 and v.get("status") == "published":
        break
    time.sleep(5)
check(f"memory_verify: {v.get('status')}, class {v.get('chain_class')}, chain ok {v.get('chain_verified')}, "
      f"public log ok {v.get('public_log_verified')} (index {v.get('log_index')})",
      v.get("chain_verified") and v.get("public_log_verified"), str({k: v.get(k) for k in ('status', 'log_reason')}))
print(f"MCP E2E: {sum(results)}/{len(results)} passed")
