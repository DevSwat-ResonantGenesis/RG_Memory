"""Collective agent memory probe: agent X learns while serving user A; user B using agent X benefits;
private memories never cross users; other agents don't see X's shared knowledge; personal content is refused."""
import asyncio, uuid
import httpx

MEM = "http://memory_service:8000"
A, B = str(uuid.uuid4()), str(uuid.uuid4())
X, Y = "agent_" + uuid.uuid4().hex[:16], "agent_" + uuid.uuid4().hex[:16]
LESSON = "Stripe webhook signatures fail if the raw request body is parsed as JSON before verification."
PRIVATE_A = "My landlord is raising the rent on my Oakland apartment next month."
results = []


def check(label, ok):
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + label)


async def extract(c, user, q, agent):
    r = await c.post(f"{MEM}/memory/hash-sphere/extract",
                     json={"query": q, "user_id": user, "org_id": user, "agent_hash": agent, "limit": 8})
    d = r.json()
    return [m.get("content") or "" for m in d.get("memories", [])], d.get("extraction_methods_used", [])


async def main():
    async with httpx.AsyncClient(timeout=120) as c:
        # agent X, while working for user A, shares a general lesson (what the memory_share tool sends)
        r = await c.post(f"{MEM}/memory/ingest", json={"agent_hash": X, "source": "agent_shared", "content": LESSON,
                                                       "metadata": {"shared": True}})
        check(f"agent shares general lesson ({r.status_code})", r.status_code == 200)
        r = await c.post(f"{MEM}/memory/ingest", json={"agent_hash": X, "source": "agent_shared",
                                                       "content": "Customer bob@example.com prefers refunds by check."})
        check(f"personal content refused from shared memory ({r.status_code})", r.status_code == 422)
        r = await c.post(f"{MEM}/memory/ingest", json={"source": "agent_shared", "content": LESSON})
        check(f"shared write without agent refused ({r.status_code})", r.status_code == 400)
        # user A's private memory with agent X
        await c.post(f"{MEM}/memory/ingest", json={"user_id": A, "org_id": A, "agent_hash": X, "source": "chat",
                                                   "content": PRIVATE_A})
        await asyncio.sleep(8)

        got, methods = await extract(c, B, "why does my stripe webhook verification keep failing?", X)
        check("user B using agent X gets the shared lesson", any(LESSON[:30] in g for g in got))
        print("   methods:", methods)
        got, _ = await extract(c, B, "rent apartment landlord", X)
        check("user B using agent X does NOT get user A's private memory", not any(PRIVATE_A[:30] in g for g in got))
        got, _ = await extract(c, B, "why does my stripe webhook verification keep failing?", Y)
        check("user B using agent Y does NOT get agent X's shared lesson", not any(LESSON[:30] in g for g in got))
        got, _ = await extract(c, A, "rent apartment landlord", X)
        check("user A still recalls own private memory with agent X", any(PRIVATE_A[:30] in g for g in got))
        print(f"COLLECTIVE: {sum(results)}/{len(results)} passed")


asyncio.run(main())
