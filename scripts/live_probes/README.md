# Live memory probes

Functional checks against a running deployment (throwaway random users; nothing real is touched).
Run from the slim core directory on the server:

```
cd /home/deploy/RG_core/slim
X='docker compose --env-file ../.env.production exec -T'
$X chat_service python - < retrieval_probe.py                       # recall: 6/6 top-1 (meaning, not keywords)
$X chat_service python - < isolation_probe.py                       # user + agent isolation: 6/6
$X chat_service python - < collective_probe.py                      # shared agent memory across users: 7/7
$X chat_service python - < chain_probe.py                           # Class U/A chain → DSID-P log, verified: 7/7
$X -w /app memory_service python - < axes_unseen_words_probe.py      # vocab→12-D on unseen words (20/24 on 2026-12-05)
$X -w /app memory_service python - < temperature_polarity_probe.py   # axis 7/8 separation (8/8, 8/8)
$X -w /app memory_service python - < temperature_unseen_probe.py     # urgency axis without seed words (12/12)
```
