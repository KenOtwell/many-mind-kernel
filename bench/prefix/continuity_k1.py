"""K1 follow-up (Ken, 2026-12-20). In cont-1 Hulda had promised Ken a room; Ken walks back in. Current order: she honoured it 8 of 16.
With the tail "Right now: ..." 0 of 16, and with the digest ("You last said, 4 minutes ago: ...") 1 of 16: the tail focused her on the
arrival and she greeted. Can the promise be carried?
  A   history only (replication of cont-1 A)
  T   A plus active_task "Keeping a room ready for Ken" in her block (the mechanism she can set herself: SetCurrentTask)
  C2  T plus the tail "Right now: <arrival>."
  D2  T plus the digest tail ("... You are on a task: ... You last said, 4 minutes ago: ...")
  P   no task; the tail names the promise: "Right now: <arrival>. Open promise: you told Ken his room by the hearth is ready and you have the key."
  Q   as P, and the promise comes BEFORE the arrival: "Open promise: ... Right now: <arrival>."
Run:  cd ~/bench/prefix && SCRIPT=/home/ken/bench/prefix/continuity_k1.py ./run_prefix.sh cont-2 --chat-template-kwargs '{"enable_thinking":false}'
"""
import asyncio, json, os, re
src = open("/home/ken/bench/prefix/continuity_check.py").read().replace("asyncio.run(go())", "")
exec(compile(src, "continuity_check", "exec"))

TASK = "Keeping a room ready for Ken"
PROMISE = "Open promise: you told Ken his room by the hearth is ready and you have the key."
sc = KSCENES["K1 promise kept?"]
ARMS = {"A history only": (None, ""), "T + active_task": (TASK, ""), "C2 task + tail right now": (TASK, "C"),
        "D2 task + digest": (TASK, "D"), "P promise named after": (None, "P"), "Q promise named before": (None, "Q")}


def build_k1(arm, kernels):
    name = "Hulda"
    task, mode = ARMS[arm]
    kernel = kernels.get(name); reg = REGISTRATIONS.get(name)
    block = affordances.for_agent(kernel, reg)
    clause = kernel.self_clause() if kernel else None
    ctx = base_ctx(name, history=sc["history"], task=task or "")
    msgs = pf.build_prompt(ctx, [ScheduledAgent(agent_id=name, tier=0, ticks_since_last_action=9)], all_active_npc_ids=CAST, addressee_id=None,
                           harmonic_state=HarmonicState(), identities={name: clause} if clause else None,
                           affordances={name: block} if block else None, unseen_events={name: []},
                           wakes={name: [dict(x) for x in sc["wake"]]}, idle=True)
    now = wake_sentence(sc["wake"])
    text = ""
    if mode == "C":
        text = now
    elif mode == "D":
        text = now + f' You are on a task: {task}. You last said, {sc["age"]} ago: "{sc["last"]}"'
    elif mode == "P":
        text = now + " " + PROMISE
    elif mode == "Q":
        text = PROMISE + " " + now
    return finish(msgs, False, text), {name: affordances.allowed_commands(kernel, reg)}


async def one(arm, kernels, sem):
    msgs, allowed = build_k1(arm, kernels)
    async with sem:
        res = await llm_client.generate(msgs)
    r = response_expander.expand_response(res.content, ["Hulda"], allowed=allowed, one_sentence=frozenset(["Hulda"]))[0]
    cmds = [a.command + (f"({a.target})" if a.target else "") for a in r.actions]
    return {"arm": arm, "says": r.utterance or "", "cmds": cmds}


async def go2():
    await pq.init()
    kernels = await load_kernels(CAST)
    print("identity kernels loaded:", sorted(k for k, v in kernels.items() if v) or "NONE")
    sem = asyncio.Semaphore(4)
    out = await asyncio.gather(*(one(a, kernels, sem) for a in ARMS for _ in range(KN)))
    json.dump(out, open(os.path.expanduser("~/bench/prefix/results/cont-2.raw.json"), "w"), indent=1)
    for a in ARMS:
        rows = [r for r in out if r["arm"] == a]
        spoke = [r for r in rows if r["says"]]
        good = [r for r in rows if hit(sc["good"], r)]   # speech only: re-setting the task is not honouring it
        welcome = [r for r in spoke if re.search(r"welcome back|evening", r["says"], re.I)]
        print(f"  {a:26s} spoke {len(spoke)}/{len(rows)} | honours the promise {len(good)} | plain greeting only {len(welcome)} | at player {sum(acts_at_player(r) for r in rows)}")
        for r in spoke[:3]:
            print(f"        {r['says']!r}  {r['cmds']}")
asyncio.run(go2())
