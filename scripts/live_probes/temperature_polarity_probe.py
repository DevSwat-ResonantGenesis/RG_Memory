import asyncio
from app.services.semantic_encoder import WARM_WORDS, COLD_WORDS, POSITIVE_WORDS, NEGATIVE_WORDS
from app.services.hash_sphere_model import HashSphereModel
seed = set(WARM_WORDS) | set(COLD_WORDS) | set(POSITIVE_WORDS) | set(NEGATIVE_WORDS)
pol = {"I am thrilled and grateful for this wonderful news": "pos", "This is a delightful, brilliant success": "pos",
       "My friends were so kind and supportive today": "pos", "We celebrated a fantastic victory": "pos",
       "I am devastated and heartbroken by the loss": "neg", "This disgusting failure ruined everything": "neg",
       "I feel miserable, lonely and hopeless": "neg", "The meeting was a frustrating disaster": "neg"}
temp = {"URGENT: the server is on fire, fix it immediately!!": "hot", "I am furious and panicking about the deadline": "hot",
        "Emergency! Act now before it is too late!": "hot", "This is outrageous and I demand answers now": "hot",
        "The lake was calm and still this quiet morning": "cold", "Relax, there is no rush, take your time": "cold",
        "A peaceful, slow afternoon reading in the library": "cold", "Everything is steady and routine this week": "cold"}
async def main():
    from app.embeddings import embeddings_generator as eg
    m = HashSphereModel(); await m.ensure_built(eg)
    print("polarity/temperature seed sizes:", len(POSITIVE_WORDS), len(NEGATIVE_WORDS), len(WARM_WORDS), len(COLD_WORDS))
    for name, cases, key, hi in [("POLARITY", pol, "polarity", "pos"), ("TEMPERATURE", temp, "temperature", "hot")]:
        vals = {t: (await m.axes_for_text(t, eg))[key] for t in cases}
        his = [v for t, v in vals.items() if cases[t] == hi]; los = [v for t, v in vals.items() if cases[t] != hi]
        ok = sum((v > 0.5) == (cases[t] == hi) for t, v in vals.items())
        print(f"{name}: sign accuracy {ok}/{len(cases)}  mean({hi})={sum(his)/len(his):.3f}  mean(other)={sum(los)/len(los):.3f}  separable={min(his) > max(los)}")
        for t, v in vals.items(): print(f"   {v:.3f} {cases[t]:4s} {t[:50]}")
asyncio.run(main())
