"""Functional probe of RG memory (Hash Sphere v-true), run inside a service container on the server.

Ingests a few memories for a throwaway user, waits for background enrichment, runs extract queries
whose answers share meaning but not words, and prints what each layer did."""
import asyncio, json, os, sys, time, uuid
import httpx

MEM = "http://memory_service:8000"
USER = os.environ.get("PROBE_USER") or str(uuid.uuid4())
MEMORIES = [
    "My doctor told me to walk 30 minutes every day for my heart.",
    "We adopted a puppy named Biscuit last spring; he chews every shoe.",
    "The quarterly revenue report for the Rust migration is due in December.",
    "I feel anxious and exhausted about the product launch deadline.",
    "My sister lives in Lisbon and teaches mathematics at a university.",
    "I prefer green tea in the morning and never drink coffee after noon.",
    "My cardiologist said my blood pressure improved since I started walking.",
    "The nurse at the clinic checked my heart rate again this week.",
]
QUERIES = [
    ("What did the physician recommend for my cardiac health?", 0),
    ("Tell me about my dog", 1),
    ("When is the financial report for the migration due?", 2),
    ("How am I feeling about the release?", 3),
    ("Where does my sibling work?", 4),
    ("What beverages do I like?", 5),
]


async def main():
    async with httpx.AsyncClient(timeout=120) as c:
        print("user", USER)
        ids = []
        for text in MEMORIES:
            t = time.time()
            r = await c.post(f"{MEM}/memory/ingest", json={"user_id": USER, "org_id": USER, "source": "chat", "content": text})
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text[:300]
            ids.append(body.get("id") if isinstance(body, dict) else None)
            print(f"ingest {r.status_code} {time.time()-t:.1f}s", (json.dumps(body)[:160] if r.status_code >= 300 else ""))
        print("waiting 25s for background enrichment (facts, anchors, chain)...")
        await asyncio.sleep(25)
        hits = 0
        for q, want in QUERIES:
            t = time.time()
            r = await c.post(f"{MEM}/memory/hash-sphere/extract", json={"query": q, "user_id": USER, "org_id": USER, "limit": 3})
            if r.status_code >= 300:
                print("extract", r.status_code, r.text[:300]); continue
            d = r.json()
            mems = d.get("memories", [])
            top = mems[0] if mems else {}
            ok = bool(top) and MEMORIES[want][:25] in (top.get("content") or "")
            hits += ok
            print(f"\nQ: {q}\n  {'HIT ' if ok else 'MISS'} top: {(top.get('content') or '')[:70]!r}  ({time.time()-t:.1f}s)")
            print(f"  methods={d.get('extraction_methods_used')} confidence={d.get('confidence')} answer_from_memory={d.get('answer_from_memory')}")
            if top:
                print("  top scores:", {k: v for k, v in top.items() if k not in ("content", "id", "metadata", "xyz", "hash") and not isinstance(v, (dict, list))})
        print(f"\nTOP-1: {hits}/{len(QUERIES)}")
        print("response keys:", sorted(d.keys()) if 'd' in dir() else None)


asyncio.run(main())
