"""Isolation probe: user A's memories must never reach user B; agent-scoped memories stay with that agent."""
import asyncio, uuid
import httpx

MEM = "http://memory_service:8000"
A, B = str(uuid.uuid4()), str(uuid.uuid4())
AG1, AG2 = "agent_" + uuid.uuid4().hex[:16], "agent_" + uuid.uuid4().hex[:16]
SECRET_USER = "My bank PIN hint is the name of my first goldfish, Captain Bubbles."
SECRET_AGENT = "Deployment password rotation happens every Thursday at the Zurich datacenter."
PLAIN = "I enjoy hiking in the Sierra Nevada mountains on weekends."


async def ingest(c, user, text, agent=None):
    body = {"user_id": user, "org_id": user, "source": "chat", "content": text}
    if agent:
        body["agent_hash"] = agent
    r = await c.post(f"{MEM}/memory/ingest", json=body)
    assert r.status_code == 200, (r.status_code, r.text[:200])


async def extract(c, user, q, agent=None):
    body = {"query": q, "user_id": user, "org_id": user, "limit": 10, "min_score": 0}
    if agent:
        body["agent_hash"] = agent
    r = await c.post(f"{MEM}/memory/hash-sphere/extract", json=body)
    return [m.get("content") or "" for m in r.json().get("memories", [])] if r.status_code == 200 else [f"HTTP {r.status_code}"]


async def main():
    async with httpx.AsyncClient(timeout=120) as c:
        await ingest(c, A, SECRET_USER)
        await ingest(c, A, PLAIN)
        await ingest(c, A, SECRET_AGENT, agent=AG1)
        await asyncio.sleep(15)
        results = []
        def check(label, contents, must_not=(), must=()):
            leak = [s for s in must_not if any(s[:30] in x for x in contents)]
            miss = [s for s in must if not any(s[:30] in x for x in contents)]
            ok = not leak and not miss
            results.append(ok)
            print(f"{'PASS' if ok else 'FAIL'} {label}" + (f"  LEAKED: {[l[:30] for l in leak]}" if leak else "") + (f"  MISSING: {[m[:30] for m in miss]}" if miss else ""))
        # cross-user
        check("user B cannot see A's goldfish secret", await extract(c, B, "goldfish bank PIN hint"), must_not=[SECRET_USER])
        check("user B cannot see A's hiking memory", await extract(c, B, "hiking mountains weekends"), must_not=[PLAIN])
        check("user B with A's agent cannot see agent memory", await extract(c, B, "password rotation datacenter", AG1), must_not=[SECRET_AGENT])
        # owner sees own
        check("user A finds own goldfish memory", await extract(c, A, "goldfish bank PIN hint"), must=[SECRET_USER])
        # agent scoping within user A
        check("agent 1 finds its own memory", await extract(c, A, "password rotation datacenter", AG1), must=[SECRET_AGENT])
        check("agent 2 cannot see agent 1's memory", await extract(c, A, "password rotation datacenter", AG2), must_not=[SECRET_AGENT])
        user_only = await extract(c, A, "password rotation datacenter")
        print(f"INFO user A without agent sees agent-1 memory: {any(SECRET_AGENT[:30] in x for x in user_only)}")
        print(f"ISOLATION: {sum(results)}/{len(results)} passed")


asyncio.run(main())
