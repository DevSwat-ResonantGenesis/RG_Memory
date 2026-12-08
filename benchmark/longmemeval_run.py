"""
LongMemEval harness for RG_Memory (https://github.com/xiaowu0162/LongMemEval).

Per question: ingest its haystack (≈50 chat sessions, both roles, session dates as event time)
→ /memory/hash-sphere/extract → answer LLM reads the dated memories → judge LLM grades with the
LongMemEval per-type rubric (abstention questions: correct = says it can't be answered).
Also reports retrieval recall: did any retrieved memory come from a session holding the answer.

Prepare a stratified subset (fixed seed) from longmemeval_s_cleaned.json, then run inside the
memory_service container:

  python benchmark/longmemeval_run.py sample /path/longmemeval_s_cleaned.json /tmp/lme_subset.json 10
  LME=/tmp/lme_subset.json python benchmark/longmemeval_run.py run

Env (run):
  LME            subset path
  INGEST         "1" ingest haystacks (default); "0" reuse what an earlier run ingested
  LIMIT          retrieval top-K (default 20)
  CONCURRENCY    parallel ingests (default 8)
  ANSWER_MODEL   default gpt-5.4-mini      JUDGE_MODEL  default gpt-4o (LongMemEval's judge)
  OUT            per-question JSONL for failure analysis (default /tmp/lme_results.jsonl). If it exists, questions
                 already in it are skipped and counted (resume after a crash or restart).
  ENRICH         "1" turn fact extraction on at ingest and wait for the facts to settle before retrieving
  USER_SALT      namespace for benchmark user ids (use a different one per configuration, e.g. "enrich-")
  CLEANUP        "1" delete each question's benchmark user from the memory DB after grading (keeps the DB small)
  PAIRED         "1" answer every question twice from the same retrieval: the baseline answerer and the v2 answerer
                 (memories in date order with weekdays, top-40 for counting/time questions, a step-by-step procedure,
                 ANSWER_REASONING effort). Both are graded, so the comparison is paired and retrieval noise cancels.

Run against the isolated `memory_bench` service (separate database), never the production memory service.
"""
import asyncio, collections, hashlib, json, os, random, sys, time, uuid
from datetime import datetime

import httpx

MEM = os.getenv("MEM_URL", "http://localhost:8000")
OPENAI = "https://api.openai.com/v1/chat/completions"
LIMIT = int(os.getenv("LIMIT", "20"))
MAX_CHARS = int(os.getenv("MAX_CHARS", "4000"))  # per memory shown to the answer model
CONCURRENCY = int(os.getenv("CONCURRENCY", "8"))
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "gpt-5.4-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o")
OUT = os.getenv("OUT", "/tmp/lme_results.jsonl")
ENRICH = os.getenv("ENRICH", "0") == "1"
USER_SALT = os.getenv("USER_SALT", "")
CLEANUP = os.getenv("CLEANUP", "0") == "1"
PAIRED = os.getenv("PAIRED", "0") == "1"
# CHAT_VARIANTS: also answer the way RG chat does in production (app/assistant/tools.recall + prompt.build_instructions):
# memories oldest first with weekdays, K memories (2K for counting/time questions), the chat's memory rules, normal-length
# answers, no reasoning flag. "chat8" = production K=8/16; "chat20" = the same with K=20/40.
CHAT_VARIANTS = [v for v in os.getenv("CHAT_VARIANTS", "").split(",") if v]
AGG_LIMIT = int(os.getenv("AGG_LIMIT", "40"))
ANSWER_REASONING = os.getenv("ANSWER_REASONING", "medium")
USER_TABLES = ("memory_facts", "memory_anchors", "memory_chunks", "memory_edges", "memory_embeddings", "memory_records")


def qtype(q):
    return q["question_type"] + ("_abs" if q["question_id"].endswith("_abs") else "")


def sample(src, dst, per_type, seed=42, exclude=None):
    """Fixed-seed stratified subset: per_type questions for each of the 6 types; for types with
    abstention variants, one of them is an abstention question. `exclude` = a previous subset file
    whose questions must not reappear (held-out evaluation)."""
    data = json.load(open(src))
    if exclude:
        used = {q["question_id"] for q in json.load(open(exclude))}
        data = [q for q in data if q["question_id"] not in used]
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for q in data:
        by[qtype(q)].append(q)
    picked = []
    for base in sorted({q["question_type"] for q in data}):
        abs_pool = by.get(base + "_abs", [])
        n_abs = 1 if abs_pool else 0
        picked += rng.sample(abs_pool, n_abs) + rng.sample(by[base], per_type - n_abs)
    json.dump(picked, open(dst, "w"))
    print(f"wrote {len(picked)} questions to {dst}:", dict(collections.Counter(qtype(q) for q in picked)))


def bench_user(qid, salt=None):
    return str(uuid.UUID(hashlib.sha256(f"lme-{USER_SALT if salt is None else salt}{qid}".encode()).hexdigest()[:32]))


async def _sql(query, params):
    from sqlalchemy import text  # only inside the memory container
    from app.db import async_session
    async with async_session() as s:
        r = await s.execute(text(query), params)
        await s.commit()
        return r


async def wait_for_facts(user, max_wait=900):
    """Fact extraction runs as background tasks after each ingest returns; wait until the user's fact
    count stops growing (3 polls 5 s apart) before retrieving."""
    last, stable, t0 = -1, 0, time.time()
    while time.time() - t0 < max_wait:
        n = (await _sql("SELECT count(*) FROM memory_facts WHERE user_id = :u", {"u": user})).scalar()
        stable = stable + 1 if n == last else 0
        if stable >= 3:
            return n
        last = n
        await asyncio.sleep(5)
    return last


async def purge_user(user):
    """Delete one benchmark user's rows from every per-user memory table."""
    cols = await _sql("SELECT table_name FROM information_schema.columns WHERE column_name = 'user_id' "
                      "AND table_name = ANY(:t)", {"t": list(USER_TABLES)})
    have = {r[0] for r in cols}
    for t in USER_TABLES:
        if t in have:
            await _sql(f"DELETE FROM {t} WHERE user_id = :u", {"u": user})


def iso(d):
    """'2023/05/20 (Sat) 02:21' → '2023-05-20T02:21:00'"""
    try:
        return datetime.strptime(d.split(" (")[0] + " " + d.split(") ")[1], "%Y/%m/%d %H:%M").isoformat()
    except Exception:
        return None


async def openai(client, model, system, user, max_tokens=400, reasoning=None):
    key = os.environ["OPENAI_API_KEY"]
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_completion_tokens": max_tokens}
    if reasoning:
        body["reasoning_effort"] = reasoning
    for attempt in range(4):
        try:
            r = await client.post(OPENAI, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=90)
            if r.status_code == 200:
                return (r.json()["choices"][0]["message"].get("content") or "").strip()
            if r.status_code in (429, 500, 502, 503):
                await asyncio.sleep(2 ** attempt)
                continue
            return f"[llm error {r.status_code}: {r.text[:120]}]"
        except httpx.HTTPError:
            await asyncio.sleep(2 ** attempt)
    return "[llm unavailable]"


async def ingest(client, q):
    user = bench_user(q["question_id"])
    sem = asyncio.Semaphore(CONCURRENCY)
    n = 0

    async def one(content, when, sid):
        nonlocal n
        async with sem:
            for attempt in range(3):
                try:
                    r = await client.post(f"{MEM}/memory/ingest", json={
                        "user_id": user, "org_id": user, "source": "longmemeval", "content": content,
                        "skip_enrichment": not ENRICH, "event_timestamp": when, "metadata": {"session_id": sid}},
                        timeout=60)
                    if r.status_code == 200:
                        n += 1
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1 + attempt)

    tasks = []
    for sid, date, session in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
        when = iso(date)
        for turn in session:
            text = (turn.get("content") or "").strip()
            if len(text) >= 3:
                tasks.append(one(f"{turn.get('role', 'user')}: {text}", when, sid))
    await asyncio.gather(*tasks)
    return n


async def retrieve(client, q, limit=None):
    user = bench_user(q["question_id"])
    r = await client.post(f"{MEM}/memory/hash-sphere/extract", json={
        "user_id": user, "org_id": user, "query": q["question"], "limit": limit or LIMIT, "min_score": 0.0,
        "as_of": iso(q["question_date"])}, timeout=120)
    if r.status_code != 200:
        return [], {}
    d = r.json()
    return d.get("memories", []), {"confidence": d.get("confidence"), "methods": d.get("extraction_methods_used")}


ANSWER_SYSTEM = (
    "You are the user's long-term personal assistant. Below are memories from your past conversations with the user; "
    "each starts with the date it happened [YYYY-MM-DD]. Today is the question date.\n"
    "Work in two steps. First, under 'Notes:', list every memory detail relevant to the question with its date "
    "(quote numbers, names and items exactly). Then, under 'Answer:', answer.\n"
    "- Facts about the user: answer from the notes. If several memories conflict, the most recent one is the current truth.\n"
    "- Counting or 'how many': count distinct items across ALL memories, listing them in the notes first.\n"
    "- Time: compute with the dates (days between dates, what happened first, what was 'N days ago' relative to today).\n"
    "- Requests for advice or recommendations: tailor the answer to the user's remembered preferences, possessions, "
    "plans and past experiences; do not refuse just because the exact question was never discussed.\n"
    "- Only if the memories truly lack a fact the question asks for, say you don't know.")


AGGREGATE = __import__("re").compile(
    r"\b(how many|how much|total|in total|altogether|combined|number of|times|count|all the|list|each|every|"
    r"how long|days|weeks|months|years|ago|before|after|first|last|earliest|latest|order|when|since|until|between)\b", 2)

ANSWER_SYSTEM_V2 = (
    "You are the user's long-term personal assistant. Below are memories from your past conversations with the user, "
    "in date order; each starts with [YYYY-MM-DD Weekday]. 'Today' is the question date.\n"
    "Work in two steps. Under 'Notes:', gather the evidence; under 'Answer:', give the answer.\n"
    "Procedure for the notes:\n"
    "1. List every memory detail relevant to the question with its date. Quote names, numbers and items exactly.\n"
    "2. Resolve relative time in a memory against THAT memory's date ('yesterday' in a 2023-05-20 memory = 2023-05-19; "
    "'last month', 'next Friday' likewise), and write the resolved date.\n"
    "3. Counting / totals: make a numbered list of DISTINCT items across all memories (merge mentions of the same item, "
    "keep different ones even if similar), then count the list. For sums, write the arithmetic.\n"
    "4. Durations and order: write the two dates and compute the difference step by step; for 'which first', compare dates.\n"
    "5. Changing facts: if memories disagree, the latest-dated one is the current truth; say what it replaced.\n"
    "Answer rules:\n"
    "- Give the result plainly (the number, the date, the item), then one short line of justification.\n"
    "- Advice or recommendations: tailor them to the user's remembered preferences, possessions, plans and experiences.\n"
    "- If the memories do not contain what the question asks (for example a detail about something that was never "
    "mentioned), say you don't know, and mention what you do know that is closest.")


CHAT_SYSTEM = (
    "You are the user's personal assistant on Resonant Genesis. Answer the user's question.\n"
    "MEMORIES below are from this user's earlier conversations, oldest first; [date] = when it was said. "
    "Use them naturally when relevant (preferences, possessions, plans, people, constraints). If memories conflict, "
    "the most recent is the current truth.\n"
    "When a question needs these: read 'yesterday', 'last week' and similar relative to the memory's own date; for "
    "'how many' or totals, count distinct items across all memories (merge repeats); for 'how long ago' or 'which came "
    "first', work from the dates. Think it through, then answer briefly. If the memories don't contain the answer, say "
    "you don't know.")


def _weekday(d):
    try:
        return datetime.strptime(d[:10], "%Y-%m-%d").strftime("%A")
    except Exception:
        return ""


def context_v2(mems):
    ordered = sorted(mems, key=lambda m: (m.get("timestamp") or ""))
    return "\n".join(f"- [{(m.get('timestamp') or '')[:10]} {_weekday(m.get('timestamp') or '')}] "
                     f"{m.get('content', '')[:MAX_CHARS]}" for m in ordered) or "(no memories)"


def judge_prompt(q, answer):
    t, question, gold = q["question_type"], q["question"], q["answer"]
    if q["question_id"].endswith("_abs"):
        return (f"I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes "
                f"if the model correctly identifies the question as unanswerable. The model could say that the information is "
                f"incomplete, or some other information is given but the asked information is not.\n\nQuestion: {question}\n\n"
                f"Explanation: {gold}\n\nModel Response: {answer}\n\nDoes the model correctly identify the question as "
                f"unanswerable? Answer yes or no only.")
    base = (f"I will give you a question, a correct answer, and a response from a model. Please answer yes if the response "
            f"contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or "
            f"contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only "
            f"contains a subset of the information required by the answer, answer no.")
    if t == "temporal-reasoning":
        base += (" In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number "
                 "of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is "
                 "18), the model's response is still correct.")
    elif t == "knowledge-update":
        base += (" If the response contains some previous information along with an updated answer, the response should be "
                 "considered as correct as long as the updated answer is the required answer.")
    elif t == "single-session-preference":
        return (f"I will give you a question, a rubric for desired personalized response, and a response from a model. Please "
                f"answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to "
                f"reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's "
                f"personal information correctly.\n\nQuestion: {question}\n\nRubric: {gold}\n\nModel Response: {answer}\n\n"
                f"Is the model response correct? Answer yes or no only.")
    return f"{base}\n\nQuestion: {question}\n\nCorrect Answer: {gold}\n\nModel Response: {answer}\n\nIs the model response correct? Answer yes or no only."


async def run():
    qs = json.load(open(os.environ["LME"]))
    do_ingest = os.getenv("INGEST", "1") == "1"
    stats = collections.defaultdict(lambda: [0, 0, 0])  # type -> [correct, total, recall_hits]
    stats2 = collections.defaultdict(lambda: [0, 0])    # PAIRED: type -> [correct_v2, total]
    stats_v = {v: collections.defaultdict(lambda: [0, 0]) for v in CHAT_VARIANTS}
    t0 = time.time()
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            done.add(r["id"])
            st = stats[r["type"]]
            st[0] += bool(r["correct"])
            st[1] += 1
            st[2] += bool(r.get("evidence_retrieved"))
            for v in CHAT_VARIANTS:
                if f"correct_{v}" in r:
                    stats_v[v][r["type"]][0] += bool(r[f"correct_{v}"])
                    stats_v[v][r["type"]][1] += 1
            if "correct_v2" in r:
                stats2[r["type"]][0] += bool(r["correct_v2"])
                stats2[r["type"]][1] += 1
        print(f"resuming: {len(done)} questions already graded in {OUT}", flush=True)
    with open(OUT, "a") as out:
      async with httpx.AsyncClient() as client:
          for i, q in enumerate(qs, 1):
              if q["question_id"] in done:
                  continue
              if do_ingest:
                  n = await ingest(client, q)
                  facts = await wait_for_facts(bench_user(q["question_id"])) if ENRICH else None
                  print(f"[{i}/{len(qs)}] {q['question_id']} ({qtype(q)}): ingested {n} turns"
                        f"{f', {facts} facts' if ENRICH else ''} ({time.time() - t0:.0f}s elapsed)", flush=True)
              aggregate = bool(AGGREGATE.search(q["question"]))
              mems_all, info = await retrieve(client, q, limit=max(LIMIT, AGG_LIMIT) if (PAIRED or CHAT_VARIANTS) else LIMIT)
              mems = mems_all[:LIMIT]
              evidence = set(q.get("answer_session_ids") or [])
              hit = any(((m.get("metadata") or {}).get("session_id") in evidence) for m in mems) if evidence else None
              ctx = "\n".join(f"- [{(m.get('timestamp') or '')[:10]}] {m.get('content', '')[:MAX_CHARS]}" for m in mems) or "(no memories)"
              qdate = (iso(q["question_date"]) or q["question_date"])[:10]
              answer = await openai(client, ANSWER_MODEL, ANSWER_SYSTEM,
                                    f"Question date: {qdate}\n\nMemories:\n{ctx}\n\nQuestion: {q['question']}", max_tokens=2500)
              final = answer.rsplit("Answer:", 1)[-1].strip() if "Answer:" in answer else answer  # grade the answer, not the notes
              verdict = await openai(client, JUDGE_MODEL, "You are a careful grader.", judge_prompt(q, final), max_tokens=10)
              ok = verdict.strip().lower().startswith("yes")
              v2 = {}
              if PAIRED:
                  mems2 = mems_all if aggregate else mems
                  qd = f"{qdate} ({_weekday(qdate)})"
                  answer2 = await openai(client, ANSWER_MODEL, ANSWER_SYSTEM_V2,
                                         f"Question date (today): {qd}\n\nMemories:\n{context_v2(mems2)}\n\nQuestion: {q['question']}",
                                         max_tokens=6000, reasoning=ANSWER_REASONING)
                  if answer2.startswith("[llm error 400"):   # model without reasoning_effort
                      answer2 = await openai(client, ANSWER_MODEL, ANSWER_SYSTEM_V2,
                                             f"Question date (today): {qd}\n\nMemories:\n{context_v2(mems2)}\n\nQuestion: {q['question']}",
                                             max_tokens=6000)
                  final2 = answer2.rsplit("Answer:", 1)[-1].strip() if "Answer:" in answer2 else answer2
                  verdict2 = await openai(client, JUDGE_MODEL, "You are a careful grader.", judge_prompt(q, final2), max_tokens=10)
                  ok2 = verdict2.strip().lower().startswith("yes")
                  hit2 = any(((m.get("metadata") or {}).get("session_id") in evidence) for m in mems2) if evidence else None
                  v2 = {"answer_v2": final2, "correct_v2": ok2, "evidence_v2": hit2, "aggregate": aggregate}
                  stats2[qtype(q)][0] += ok2
                  stats2[qtype(q)][1] += 1
              for variant in CHAT_VARIANTS:
                  base_k = 8 if variant == "chat8" else 20
                  k = base_k * 2 if aggregate else base_k
                  mv = mems_all[:k]
                  mem_lines = "\n".join(f"- [{(m.get('timestamp') or '')[:10]} {_weekday(m.get('timestamp') or '')[:3]}] "
                                         f"{(m.get('content') or '')[:800]}"
                                         for m in sorted(mv, key=lambda m: m.get("timestamp") or ""))
                  qd = f"{qdate} ({_weekday(qdate)})"
                  ans = await openai(client, ANSWER_MODEL, CHAT_SYSTEM + f"\n\nNOW: {qd}\n\nMEMORIES:\n{mem_lines or '(none)'}",
                                     q["question"], max_tokens=4000)
                  okv = (await openai(client, JUDGE_MODEL, "You are a careful grader.", judge_prompt(q, ans),
                                      max_tokens=10)).strip().lower().startswith("yes")
                  v2[f"correct_{variant}"] = okv
                  v2[f"answer_{variant}"] = ans[:1500]
                  stats_v[variant][qtype(q)][0] += okv
                  stats_v[variant][qtype(q)][1] += 1
              s = stats[qtype(q)]
              s[0] += ok
              s[1] += 1
              s[2] += bool(hit)
              out.write(json.dumps({"id": q["question_id"], "type": qtype(q), "question": q["question"], "gold": q["answer"],
                                    "answer": final, "notes": answer[:1500], "correct": ok, "evidence_retrieved": hit, **info, **v2,
                                    "question_date": qdate,
                                    "top": [{"date": (m.get("timestamp") or "")[:10], "session": (m.get("metadata") or {}).get("session_id"),
                                             "text": (m.get("content") or "")[:200]} for m in mems[:8]]}) + "\n")
              out.flush()
              if CLEANUP:
                  await purge_user(bench_user(q["question_id"]))
              print(f"    {'CORRECT' if ok else 'WRONG  '}{(' v2=' + ('ok' if v2['correct_v2'] else 'no')) if 'correct_v2' in v2 else ''}{''.join(f' {v}=' + ('ok' if v2[f'correct_{v}'] else 'no') for v in CHAT_VARIANTS)} recall={'hit' if hit else ('miss' if hit is False else 'n/a')} "
                    f"| {q['question'][:70]}", flush=True)

    print("\n===== LongMemEval (RG_Memory) =====")
    tc = tt = 0
    for t in sorted(stats):
        c, n, h = stats[t]
        tc += c
        tt += n
        print(f"  {t:28s} {c}/{n} = {c / n:.3f}   evidence recall {h}/{n}")
    print(f"  {'OVERALL':28s} {tc}/{tt} = {tc / tt:.3f}")
    if stats2:
        print("\n===== v2 answerer (same retrieval, paired) =====")
        c2 = n2 = 0
        for t in sorted(stats2):
            c, n = stats2[t]
            c2 += c
            n2 += n
            print(f"  {t:28s} {c}/{n} = {c / n:.3f}   (baseline {stats[t][0]}/{stats[t][1]})")
        print(f"  {'OVERALL v2':28s} {c2}/{n2} = {c2 / n2:.3f}   reasoning={ANSWER_REASONING} agg-K={AGG_LIMIT}")
    for v in CHAT_VARIANTS:
        print(f"\n===== {v} (RG chat production answering) =====")
        cv = nv = 0
        for t in sorted(stats_v[v]):
            c, n = stats_v[v][t]
            cv += c
            nv += n
            print(f"  {t:28s} {c}/{n} = {c / n:.3f}   (baseline {stats[t][0]}/{stats[t][1]})")
        if nv:
            print(f"  {'OVERALL ' + v:28s} {cv}/{nv} = {cv / nv:.3f}")
    print(f"  answer={ANSWER_MODEL} judge={JUDGE_MODEL} top-K={LIMIT} enrich={ENRICH}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["sample"]:
        sample(sys.argv[2], sys.argv[3], int(sys.argv[4]), *(int(sys.argv[5]),) if len(sys.argv) > 5 else (),
               **({"exclude": sys.argv[6]} if len(sys.argv) > 6 else {}))
    else:
        asyncio.run(run())
