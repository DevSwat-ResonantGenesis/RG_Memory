"""Memory chain probe: user memory (Class U) + agent shared memory (Class A) → seal → publish →
proofs verify, the receipt is in the public DSID-P log with a valid inclusion proof, and owners only."""
import asyncio, base64, hashlib, json, uuid
import httpx

MEM = "http://memory_service:8000"
U, OTHER = str(uuid.uuid4()), str(uuid.uuid4())
AG = "agent_" + uuid.uuid4().hex[:16]
ok_all = []


def check(label, ok):
    ok_all.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + label)


async def main():
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{MEM}/memory/ingest", json={"user_id": U, "org_id": U, "source": "chat",
                                                       "content": "I am training for the Big Sur marathon in April."})
        mu = r.json()["id"]
        r = await c.post(f"{MEM}/memory/ingest", json={"agent_hash": AG, "source": "agent_shared",
                                                       "content": "Taper mileage by about 40 percent in the last two weeks before a marathon."})
        ma = r.json()["id"]
        status0 = (await c.get(f"{MEM}/memory/chain/status")).json()
        check(f"chain enabled, signer {status0.get('signer', '')[:22]}..., pending {status0.get('pending_entries')}",
              status0.get("enabled") and status0.get("pending_entries", 0) >= 2)

        r = await c.post(f"{MEM}/memory/chain/seal")
        print("   seal:", r.json())
        status = (await c.get(f"{MEM}/memory/chain/status")).json()
        check(f"sealed and published (receipts {status['receipts']}, published {status['published_receipts']})",
              status["pending_entries"] == 0 and status["published_receipts"] == status["receipts"])

        for label, mid, owner in (("user memory (Class U)", mu, U), ("shared agent memory (Class A)", ma, OTHER)):
            p = (await c.get(f"{MEM}/memory/chain/proof/{mid}", params={"user_id": owner})).json()
            check(f"{label}: class {p.get('class')}, status {p.get('status')}, verified {p.get('verified')}",
                  p.get("status") == "published" and p.get("verified") is True)
            pending_log = p["log"]
            for _ in range(30):  # the log signs a checkpoint every epoch (60 s)
                if pending_log.get("verified") or "not covered" not in pending_log.get("reason", ""):
                    break
                await asyncio.sleep(5)
                pending_log = (await c.get(f"{MEM}/memory/chain/proof/{mid}", params={"user_id": owner})).json()["log"]
            check(f"  public log: index {pending_log['index']}, verified {pending_log.get('verified')} "
                  f"(epoch {pending_log.get('epoch')}, {pending_log.get('reason', 'signed checkpoint ok')})",
                  pending_log.get("verified") is True)
        r = await c.get(f"{MEM}/memory/chain/proof/{mu}", params={"user_id": OTHER})
        check(f"another user cannot get the user's proof ({r.status_code})", r.status_code == 404)
        print(f"CHAIN: {sum(ok_all)}/{len(ok_all)} passed")


asyncio.run(main())
