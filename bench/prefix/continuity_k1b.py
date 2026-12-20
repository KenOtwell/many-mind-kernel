"""K1, third variant (Ken, 2026-12-20): the promise arrives as a RECALL WAKE (progeny/src/recall_shadow.py wording, the production default
"<thinking>That reminds me of something... <memory></thinking>") next to the arrival, the way a resonating memory would be promoted.
  R1  both wakes in Hulda's block, no tail change (current order)
  R2  both wakes in the block AND in the tail: "Right now: <arrival> <thought>"  (the thought last)
  R3  both wakes in the block, the tail only says "Right now: <arrival>"  (does the tail override the recall?)
"""
import asyncio, json, os, re
src = open("/home/ken/bench/prefix/continuity_k1.py").read().replace("asyncio.run(go2())", "")
exec(compile(src, "continuity_k1", "exec"))

THOUGHT = w(f"<thinking>That reminds me of something... {sc['last']}</thinking>", 3)
ARMS2 = {"R1 recall in block": "", "R2 block + tail (thought last)": "both", "R3 block + tail arrival only": "now"}


def build_r(arm, kernels):
    name = "Hulda"
    kernel = kernels.get(name); reg = REGISTRATIONS.get(name)
    block = affordances.for_agent(kernel, reg)
    clause = kernel.self_clause() if kernel else None
    wakes_ = [dict(x) for x in sc["wake"]] + [dict(THOUGHT)]
    ctx = base_ctx(name, history=sc["history"])
    msgs = pf.build_prompt(ctx, [ScheduledAgent(agent_id=name, tier=0, ticks_since_last_action=9)], all_active_npc_ids=CAST, addressee_id=None,
                           harmonic_state=HarmonicState(), identities={name: clause} if clause else None,
                           affordances={name: block} if block else None, unseen_events={name: []}, wakes={name: wakes_}, idle=True)
    mode = ARMS2[arm]
    text = {"": "", "now": wake_sentence(sc["wake"]), "both": wake_sentence(wakes_)}[mode]
    return finish(msgs, False, text), {name: affordances.allowed_commands(kernel, reg)}


async def one2(arm, kernels, sem):
    msgs, allowed = build_r(arm, kernels)
    async with sem:
        res = await llm_client.generate(msgs)
    r = response_expander.expand_response(res.content, ["Hulda"], allowed=allowed, one_sentence=frozenset(["Hulda"]))[0]
    return {"arm": arm, "says": r.utterance or "", "cmds": [a.command + (f"({a.target})" if a.target else "") for a in r.actions]}


async def go3():
    await pq.init()
    kernels = await load_kernels(CAST)
    sem = asyncio.Semaphore(4)
    out = await asyncio.gather(*(one2(a, kernels, sem) for a in ARMS2 for _ in range(KN)))
    json.dump(out, open(os.path.expanduser("~/bench/prefix/results/cont-3.raw.json"), "w"), indent=1)
    for a in ARMS2:
        rows = [r for r in out if r["arm"] == a]
        spoke = [r for r in rows if r["says"]]
        good = [r for r in rows if hit(sc["good"], r)]
        welcome = [r for r in spoke if re.search(r"welcome back|evening", r["says"], re.I)]
        print(f"  {a:32s} spoke {len(spoke)}/{len(rows)} | honours the promise {len(good)} | plain greeting only {len(welcome)}")
        for r in spoke[:3]:
            print(f"        {r['says']!r}  {r['cmds']}")
asyncio.run(go3())
