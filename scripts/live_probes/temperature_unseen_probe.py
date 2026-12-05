import asyncio, re
from app.services.semantic_encoder import WARM_WORDS, COLD_WORDS, POSITIVE_WORDS, NEGATIVE_WORDS
from app.services.hash_sphere_model import HashSphereModel
seeds = WARM_WORDS | COLD_WORDS | POSITIVE_WORDS | NEGATIVE_WORDS
hot = ["The building is on fire, everyone get out this second!", "Production went down and customers are screaming at support",
       "We have ten minutes left before the auction closes!", "My boss wants the report on his desk within the hour",
       "Call an ambulance, he collapsed in the hallway", "The bridge is collapsing, stop the traffic!"]
cold = ["We strolled along the beach watching the sunset", "Grandpa naps in his armchair every afternoon",
        "The cat dozed by the fireplace all evening", "No plans this weekend, just reading and tea",
        "The garden grows a little each spring", "We might repaint the fence next year"]
async def main():
    from app.embeddings import embeddings_generator as eg
    m = HashSphereModel(); await m.ensure_built(eg)
    leaked = sorted({w for t in hot + cold for w in re.findall(r"[a-z']+", t.lower()) if w in seeds})
    print("seed words present in these sentences:", leaked)
    h = [(await m.axes_for_text(t, eg))["temperature"] for t in hot]
    c = [(await m.axes_for_text(t, eg))["temperature"] for t in cold]
    thr = (sum(h) / len(h) + sum(c) / len(c)) / 2
    ok = sum(v > thr for v in h) + sum(v <= thr for v in c)
    print(f"TEMPERATURE (no seed words): mean urgent={sum(h)/len(h):.3f} calm={sum(c)/len(c):.3f}  correct side {ok}/12  fully separable={min(h) > max(c)}")
asyncio.run(main())
