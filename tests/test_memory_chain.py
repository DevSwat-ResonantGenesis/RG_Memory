"""Memory chain proofs: a valid proof verifies; any tampering fails."""
import copy
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MEMORY_CHAIN_SECRET", "test-secret")
os.environ.setdefault("MEMORY_DSID_SEED", "11" * 32)

mc = pytest.importorskip("app.services.memory_chain")
from app.vendor.dsid import ReceiptChain, make_action, merkle  # noqa: E402


def _round():
    """Two chains (a user's and an agent's), three memories, one signed round."""
    u = mc.chain_for("user-1", None)
    a = mc.chain_for(None, "agent_abc")
    commits = [mc.commitment("m1", "c1", "p1", *u), mc.commitment("m2", "c2", "p2", *u),
               mc.commitment("m3", "c3", "p3", *a)]
    blocks = []
    for chain, cs in ((u, commits[:2]), (a, commits[2:])):
        leaves = [mc.leaf_of(c) for c in cs]
        root = merkle.root(leaves).hex()
        blocks.append({"chain": chain, "commits": cs, "leaves": leaves, "root": root, "height": 0, "prev": None,
                       "hash": mc.block_hash_of(chain[0], chain[1], 0, None, root, len(cs))})
    bleaves = [merkle.leaf_hash(bytes.fromhex(b["hash"])) for b in blocks]
    round_root = merkle.root(bleaves).hex()
    receipt = ReceiptChain(mc.signer()).append(make_action("memory", mc.ACTION_NAME, root="sha256:" + round_root))
    return blocks, bleaves, round_root, receipt


def _proof(blocks, bleaves, round_root, receipt, bi, ci):
    b = blocks[bi]
    return {"commitment": b["commits"][ci], "leaf": b["leaves"][ci].hex(),
            "block": {"height": 0, "prev": None, "root": b["root"], "size": len(b["leaves"]), "hash": b["hash"],
                      "index": ci, "path": [h.hex() for h in merkle.inclusion_proof(b["leaves"], ci)]},
            "round": {"root": round_root, "index": bi, "size": len(blocks),
                      "path": [h.hex() for h in merkle.inclusion_proof(bleaves, bi)], "receipt": receipt.to_dict()}}


def test_chain_keys_are_classed_and_do_not_reveal_owner():
    u, a = mc.chain_for("user-1", None), mc.chain_for(None, "agent_abc")
    assert u[0] == "U" and a[0] == "A"
    assert "user-1" not in u[1] and "agent_abc" not in a[1]
    assert mc.chain_for("user-1", "agent_abc")[0] == "U"  # user + agent memory is the user's
    assert mc.chain_for(None, None) is None


def test_valid_proofs_verify_for_every_memory():
    r = _round()
    for bi, ci in ((0, 0), (0, 1), (1, 0)):
        assert mc.verify(_proof(*r, bi, ci))


def test_tampering_is_detected():
    r = _round()
    good = _proof(*r, 0, 1)
    for mutate in (
        lambda p: p["commitment"].__setitem__("content", "changed"),       # content edited
        lambda p: p["block"].__setitem__("height", 5),                      # block header edited
        lambda p: p["round"].__setitem__("root", "00" * 32),                # round root swapped
        lambda p: p["round"]["receipt"]["body"]["action"].__setitem__("root", "sha256:" + "00" * 32),  # receipt edited
    ):
        p = copy.deepcopy(good)
        mutate(p)
        assert not mc.verify(p)
