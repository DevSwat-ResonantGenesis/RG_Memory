import asyncio, json
from app.services.semantic_encoder import CLUSTER_WORDS, WARM_WORDS, COLD_WORDS, POSITIVE_WORDS, NEGATIVE_WORDS
from app.services.hash_sphere_model import HashSphereModel
import app.services.hash_sphere_model as hsm

seed = set().union(*CLUSTER_WORDS.values())
print("seed vocabulary:", {k.name if hasattr(k,'name') else k: len(v) for k, v in CLUSTER_WORDS.items()}, "total", len(seed),
      "| warm/cold/pos/neg:", len(WARM_WORDS), len(COLD_WORDS), len(POSITIVE_WORDS), len(NEGATIVE_WORDS))
# expected axis for words NOT in the seed lists
tests = {"physician": "alpha", "giraffe": "alpha", "toddler": "alpha", "nephew": "alpha",
         "skyscraper": "beta", "laptop": "beta", "violin": "beta", "bicycle": "beta",
         "democracy": "gamma", "nostalgia": "gamma", "theorem": "gamma", "ethics": "gamma",
         "sprint": "delta", "negotiate": "delta", "assemble": "delta", "dive": "delta",
         "turquoise": "epsilon", "fragile": "epsilon", "gigantic": "epsilon", "fluffy": "epsilon",
         "beneath": "zeta", "despite": "zeta", "alongside": "zeta", "whereas": "zeta"}
print("test words already in seed:", sorted(w for w in tests if w in seed))

async def main():
    m = hsm._MODEL if hasattr(hsm, "_MODEL") else None
    from app.embeddings import embeddings_generator as eg
    model = m or HashSphereModel()
    await model.ensure_built(eg)
    ok = 0
    rows = []
    for w, want in tests.items():
        r = await model.axes_for_text(w, eg)
        cl = r["clusters"] if r else {}
        got = max(cl, key=cl.get) if cl else None
        ok += got == want
        rows.append(f"{w:11s} want {want:8s} got {got:8s} {'ok' if got == want else '--'}")
    print("\n".join(rows))
    print(f"UNSEEN-WORD ACCURACY: {ok}/{len(tests)}")

asyncio.run(main())
