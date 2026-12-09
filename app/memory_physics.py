"""The physics of one user's memory, computed from the same model recall uses (for the memory map).

Real model (app/services/hash_sphere_core.py, hash_sphere_anchors.py, hash_sphere_mesh.py):
  - every memory is a point in a 12-D semantic space: world axes α…ζ (probabilities, sum 1), temperature, polarity,
    spin (intensity, complexity, abstraction), resonance; distance and gravity use the 11-D metric core (dims 0-10)
  - gravity(a, b) = exp(-β·‖a − b‖²), β = 7
  - emergent anchors are gravity wells: a memory joins a well when gravity ≥ 0.55, and the well drifts 25 % toward it
  - the mesh links memories recalled together; effective weight = weight · 0.97^(days since last reinforced)
  - recall ranks candidates with reciprocal rank fusion of vector + keyword search and recency; wells the query falls
    into (gravity ≥ 0.45) give their members a gravity boost

The map shows these quantities, not a decorative layout:
  positions = principal-component projection of the 11-D metric cores to 3-D (the same affine map for memories and
  wells), with the share of the variance it keeps; well membership, cohesion and spread are computed in 11-D.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .services.hash_sphere_anchors import BOOST_GRAVITY, DRIFT_GAMMA, JOIN_GRAVITY
from .services.hash_sphere_core import _GRAVITY_BETA, core_from_stored

AXES = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
AXIS_NAMES = {"alpha": "Living", "beta": "Inanimate", "gamma": "Abstract", "delta": "Action", "epsilon": "Quality", "zeta": "Relation"}
DECAY_PER_DAY = 0.97


def _gravity(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.exp(-_GRAVITY_BETA * float(np.sum((a - b) ** 2))))


def axes_of(coords: Optional[dict]) -> Optional[Dict[str, Any]]:
    if not isinstance(coords, dict):
        return None
    cl = coords.get("clusters") or {}
    sp = coords.get("spin") or {}
    if not cl:
        return None
    return {
        "axes": {k: round(float(cl.get(k) or 0), 4) for k in AXES},
        "temperature": round(float(coords.get("temperature") or 0), 4),
        "polarity": round(float(coords.get("polarity") or 0), 4),
        "spin": [round(float(sp.get(k) or 0), 4) for k in ("intensity", "complexity", "abstraction")],
        "resonance": round(float(coords.get("resonance") or 0), 4),
        "energy": round(float(coords.get("energy") or 0), 4),
    }


def effective_weight(weight: float, last_reinforced: Optional[datetime]) -> float:
    if not last_reinforced:
        return float(weight or 0)
    now = datetime.now(timezone.utc)
    lr = last_reinforced if last_reinforced.tzinfo else last_reinforced.replace(tzinfo=timezone.utc)
    days = max(0.0, (now - lr).total_seconds() / 86400)
    return float(weight or 0) * (DECAY_PER_DAY ** days)


def compute(memories: List[Dict[str, Any]], cores: Dict[str, List[float]], anchors: List[Dict[str, Any]],
            edges: List[Dict[str, Any]], facts_by_mem: Dict[str, List[Dict[str, str]]],
            pieces: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """memories: the map's memory dicts (mutated: proj, well, g); cores: id -> 11-D metric core;
    anchors: [{id, text, importance, members, core}]; edges: [{a, b, w(effective)}]."""
    ids = [m["id"] for m in memories if m["id"] in cores]
    if len(ids) < 3:
        return {"available": False, "reason": "fewer than three memories carry 12-D coordinates yet"}
    X = np.array([cores[i] for i in ids], dtype=float)
    mean = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    k = min(3, Vt.shape[0])
    comps = Vt[:k]
    var = (S ** 2) / max(1e-12, float(np.sum(S ** 2)))
    P = (X - mean) @ comps.T
    if k < 3:
        P = np.hstack([P, np.zeros((P.shape[0], 3 - k))])
    scale = float(np.max(np.linalg.norm(P, axis=1))) or 1.0
    proj = {i: (P[j] / scale).round(4).tolist() for j, i in enumerate(ids)}

    # wells: the user's emergent anchors, projected with the same map; membership by real 11-D gravity
    wells = []
    for a in anchors:
        if a.get("core") and len(a["core"]) >= X.shape[1]:
            c = np.array(a["core"][:X.shape[1]], dtype=float)
            p = (c - mean) @ comps.T
            if k < 3:
                p = np.concatenate([p, np.zeros(3 - k)])
            wells.append({**a, "_c": c, "proj": (p / scale).round(4).tolist()})
    member_of: Dict[str, Tuple[int, float]] = {}
    for j, i in enumerate(ids):
        best, bg = -1, 0.0
        for wi, w in enumerate(wells):
            g = _gravity(X[j], w["_c"])
            if g > bg:
                best, bg = wi, g
        if best >= 0 and bg >= JOIN_GRAVITY:
            member_of[i] = (best, bg)
    by_id = {m["id"]: m for m in memories}
    for i in ids:
        m = by_id[i]
        m["proj"] = proj[i]
        if i in member_of:
            m["well"] = wells[member_of[i][0]]["id"]
            m["g"] = round(member_of[i][1], 3)

    # nearest-neighbour gravity: how tightly packed the space is
    G = np.exp(-_GRAVITY_BETA * np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)) if len(ids) <= 1200 else None
    nn = None
    if G is not None:
        np.fill_diagonal(G, 0.0)
        nn = float(np.mean(np.max(G, axis=1)))
        top = np.argsort(-G, axis=1)[:, :5]
        for j, i in enumerate(ids):
            by_id[i]["near"] = [[ids[t], round(float(G[j, t]), 3)] for t in top[j] if G[j, t] > 0.05]

    # investigation per well
    well_of = {i: wells[w][ "id"] for i, (w, _) in member_of.items()}
    internal: Dict[str, List[float]] = defaultdict(list)
    bridges: Counter = Counter()
    for e in edges:
        wa, wb = well_of.get(e["a"]), well_of.get(e["b"])
        if wa and wa == wb:
            internal[wa].append(e["w"])
        elif wa and wb:
            bridges[tuple(sorted((wa, wb)))] += e["w"]
    idx = {i: j for j, i in enumerate(ids)}
    clusters = []
    for w in wells:
        mem = [i for i, wid in well_of.items() if wid == w["id"]]
        if not mem:
            clusters.append({"id": w["id"], "label": w["text"], "proj": w["proj"], "members": 0,
                             "anchor_members": w["members"], "importance": w["importance"], "dormant": True})
            continue
        Xm = X[[idx[i] for i in mem]]
        ax = [by_id[i].get("physics") for i in mem if by_id[i].get("physics")]
        prof = {a: round(float(np.mean([p["axes"][a] for p in ax])), 3) for a in AXES} if ax else {}
        dates = sorted(by_id[i]["date"] for i in mem if by_id[i].get("date"))
        ents = Counter(f["entity"].strip() for i in mem for f in facts_by_mem.get(i, []) if f.get("entity"))
        clusters.append({
            "id": w["id"], "label": w["text"], "proj": w["proj"], "members": len(mem), "anchor_members": w["members"],
            "importance": w["importance"],
            "cohesion": round(float(np.mean([member_of[i][1] for i in mem])), 3),
            "spread": round(float(np.mean(np.linalg.norm(Xm - w["_c"], axis=1))), 4),
            "temperature": round(float(np.mean([p["temperature"] for p in ax])), 3) if ax else None,
            "polarity": round(float(np.mean([p["polarity"] for p in ax])), 3) if ax else None,
            "spin": [round(float(np.mean([p["spin"][d] for p in ax])), 3) for d in range(3)] if ax else None,
            "profile": prof, "dominant": max(prof, key=prof.get) if prof else None,
            "first": dates[0] if dates else None, "last": dates[-1] if dates else None,
            "links_inside": len(internal.get(w["id"], [])), "link_weight_inside": round(sum(internal.get(w["id"], [])), 3),
            "entities": [e for e, _ in ents.most_common(5)],
        })
    clusters.sort(key=lambda c: -c["members"])
    # Pieces of long memories: their own points, same projection, membership by real 11-D gravity
    piece_out = []
    for pc in pieces or []:
        v = pc.get("core")
        if not v or len(v) < X.shape[1] or pc.get("memory") not in by_id:
            continue
        c = np.array(v[:X.shape[1]], dtype=float)
        p = (c - mean) @ comps.T
        if k < 3:
            p = np.concatenate([p, np.zeros(3 - k)])
        best, bg = None, 0.0
        for w in wells:
            g = _gravity(c, w["_c"])
            if g > bg:
                best, bg = w["id"], g
        piece_out.append({"memory": pc["memory"], "idx": pc["idx"], "start": pc.get("start"), "len": pc.get("len"),
                          "proj": (p / scale).round(4).tolist(),
                          **({"well": best, "g": round(bg, 3)} if best and bg >= JOIN_GRAVITY else {})})
    bridge_list = [{"a": a, "b": b, "weight": round(v, 3)} for (a, b), v in bridges.most_common(20)]
    return {
        "available": True,
        # unit = 11-D distance per projected unit, so the client can draw real radii (join radius, spread)
        "projection": {"method": "principal components of the 11-D metric cores",
                       "variance_kept": round(float(np.sum(var[:3])), 3), "per_axis": [round(float(v), 3) for v in var[:3]],
                       "unit": round(scale, 5), "join_radius": round(math.sqrt(-math.log(JOIN_GRAVITY) / _GRAVITY_BETA), 4)},
        "constants": {"gravity": "exp(-β·d²)", "beta": _GRAVITY_BETA, "join_gravity": JOIN_GRAVITY, "drift": DRIFT_GAMMA,
                      "boost_gravity": BOOST_GRAVITY, "mesh_decay_per_day": DECAY_PER_DAY},
        "space": {"memories_with_core": len(ids), "in_wells": len(member_of), "unanchored": len(ids) - len(member_of),
                  "wells": len(wells), "mean_nearest_gravity": round(nn, 3) if nn is not None else None},
        "clusters": clusters, "bridges": bridge_list, "pieces": piece_out,
        "axis_names": AXIS_NAMES,
    }
