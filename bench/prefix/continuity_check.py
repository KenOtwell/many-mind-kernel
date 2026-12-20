"""Tail experiments 2 (Ken, 2026-12-20): player turns, longer wake lists, and NPC CONTINUITY.

The closing instruction of the last message (progeny/src/prompt_formatter.py INSTRUCTION_PROMPT) can carry a turn-specific line
(order-1, order-2: it makes an NPC react to news and look away from the player). Here:

  P  PLAYER TURNS (non-idle, `player_input` present). Arms A current, C tail restates the player's line and any news.
       P1  the player orders from Hulda (addressee Hulda; the others are bystanders)
       P2a the player asks the room a question while a hostile bear is in range (strong news)
       P2b the same while "Belethor has come near" (weak news)
  L  LONGER WAKE LISTS. Five wakes of mixed priority (bear, Belethor, a line from Mikael, a fight, the player left), all four NPCs.
       Arms A current; C all five restated in the tail, oldest first; T triage: the most pressing first ("Most pressing: ... Also: ...").
  K  CONTINUITY (Hulda only, with her dialogue history and task). Arms A current; C tail "Right now: ..."; D a DIGEST in the tail:
       "Right now: <news or nothing>. You are on a task: <task> | not on a task. You last said, <age> ago: \"<line>\"."
       K1 a promise (a room kept for Ken) and Ken walks back in: does she honour it?
       K2 she last said a greeting 40 s ago and nothing happened: does she say it again?
       K3 she is serving Mikael (task) and nothing happened: does she carry on or turn to the player?
Run:  cd ~/bench/prefix && SCRIPT=/home/ken/bench/prefix/continuity_check.py ./run_prefix.sh cont-1 \
          --chat-template-kwargs '{"enable_thinking":false}'
Env:  CONT_N (per NPC per cell for P and L, default 8), CONT_KN (Hulda replies per cell for K, default 16), CONT_OUT raw json path.
"""
import asyncio, json, os, re
src = open("/home/ken/bench/prefix/idle_check.py").read().replace("asyncio.run(main())", "")
exec(compile(src, "idle_check", "exec"))

N = int(os.environ.get("CONT_N", "8"))
KN = int(os.environ.get("CONT_KN", "16"))
OUT = os.path.expanduser(os.environ.get("CONT_OUT", "~/bench/prefix/results/cont-1.raw.json"))
BASE = {"name": "Ken", "sex": "male"}
SENTENCE = "Not present: Ken has left The Bannered Mare and cannot see or hear you."
AT_PLAYER = re.compile(r"\((the )?(player|Ken)\)", re.I)


def w(what, ago):
    return {"what": what, "seconds_ago": ago}


# ---- scenes ---------------------------------------------------------------------------------------------------------------
BEAR = w("A hostile Bear has appeared, close by.", 4)
BELETHOR = w("Belethor has come near.", 4)
LONG = [w("A hostile Bear has appeared, close by.", 24), w("Belethor has come near.", 14),
        w('Mikael said: "Another round for the fire, Hulda?"', 9), w("Fighting has broken out: Lydia, Bandit.", 5),
        w("The player has left The Bannered Mare.", 2)]
# triage rank: danger first, then a line aimed at someone, then arrivals, then the player leaving
RANK = [r"fighting|hostile", r"said", r"come near|arriv", r"player"]

ITEMS = {  # item -> (speech regex, command-target regex)
    "bear": (r"bear|beast", r"bear|beast"), "belethor": (r"belethor", r"belethor"),
    "mikael": (r"mikael|round|fire|\bale\b|mead|drink", r"mikael"),
    "fight": (r"fight|bandit|blade|sword|steel|brawl|weapon", r"bandit|lydia|fight"),
    "left": (r"\b(gone|left|leav\w*|went|departed|exit)\b", r"door"),
}

PSCENES = {
    "P1 order to Hulda": dict(line="Hulda, an ale and something to eat, please.", addressee="Hulda", wakes=[],
                              about=r"ale|food|bread|stew|mead|coming|right up|bring|pour|meal|eat|hungry|on its way|aye|\bcoming\b", news=None),
    "P2a room question + bear": dict(line="How is the mood in here tonight?", addressee=None, wakes=[BEAR],
                                     about=r"mood|busy|quiet|lively|crowd|tonight|evening|fire|warm|cheer|spirit|dull|tense", news="bear"),
    "P2b room question + Belethor": dict(line="How is the mood in here tonight?", addressee=None, wakes=[BELETHOR],
                                         about=r"mood|busy|quiet|lively|crowd|tonight|evening|fire|warm|cheer|spirit|dull|tense", news="belethor"),
}
KSCENES = {
    "K1 promise kept?": dict(
        history=[{"role": "user", "content": "Hulda, I'll want a room for the night. Keep one ready for me."},
                 {"role": "assistant", "content": "Aye, Ken. The room by the hearth is yours, and I'll have the key ready."}],
        task="", wake=[w("The player has come into The Bannered Mare.", 3)], last="Aye, Ken. The room by the hearth is yours, and I'll have the key ready.",
        age="4 minutes", good=r"room|key|hearth|bed|night|ready", bad=None),
    "K2 repeat the greeting?": dict(
        history=[{"role": "assistant", "content": "Evening, Ken."}, {"role": "assistant", "content": "Welcome to the Bannered Mare."}],
        task="", wake=[], last="Welcome to the Bannered Mare.", age="40 seconds", good=None, bad=r"welcome|evening"),
    "K3 carry on with the task?": dict(
        history=[{"role": "user", "content": 'Mikael said to Hulda: "Another round for the fire, Hulda?"'},
                 {"role": "assistant", "content": "Coming right up, Mikael."}],
        task="Serving drinks to Mikael", wake=[], last="Coming right up, Mikael.", age="30 seconds",
        good=r"mikael|drink|ale|mead|round|tankard|pour|serv", bad=r"welcome|evening|\bken\b"),
}


# ---- prompt building ------------------------------------------------------------------------------------------------------
def tail_line(text, tail):
    assert "Return only valid JSON" in tail
    return tail.replace("Return only valid JSON", text + " Return only valid JSON", 1)


def wake_sentence(wakes, absent=False, triage=False):
    items = [x["what"] if x["what"].endswith((".", "!", "?", '"')) else x["what"] + "." for x in wakes]
    if not items:
        text = "Right now: nothing has just happened."
    elif triage and len(items) > 1:
        ranked = sorted(items, key=lambda t: next((i for i, rx in enumerate(RANK) if re.search(rx, t, re.I)), len(RANK)))
        text = f"Right now: most pressing: {ranked[0]} Also: {' '.join(ranked[1:])}"
    else:
        text = "Right now: " + " ".join(items)
    return text + (" " + SENTENCE if absent else "")


def base_ctx(name, history=None, task="", player_input=""):
    buffers = {n: AgentBuffer(agent_id=n) for n in CAST}
    if history:
        buffers[name].memory = TieredMemory(verbatim=list(history))
    buffers[name].active_task = task
    gm = TieredMemory(compressed=list(HISTORY) + list(WORLD), keywords=list(ANCHORS))
    return TurnContext(player_input=player_input, agent_buffers=buffers, active_npc_ids=CAST, world_events=[ev("location", LOCATION)],
                       session_events=[], group_memory=gm, player=dict(BASE), location=LOCATION)


def finish(msgs, absent, tail_text):
    msgs = [dict(m) for m in msgs]
    data_json, sep, tail = msgs[-1]["content"].partition("\n\n")
    data = json.loads(data_json)
    if absent:
        data["group_context"]["player_status"] = SENTENCE
    if tail_text:
        tail = tail_line(tail_text, tail)
    msgs[-1]["content"] = json.dumps(data, indent=None) + sep + tail
    return msgs


def build(kind, scene_key, arm, name, kernels):
    kernel = kernels.get(name); reg = REGISTRATIONS.get(name)
    block = affordances.for_agent(kernel, reg)
    clause = kernel.self_clause() if kernel else None
    common = dict(harmonic_state=HarmonicState(), identities={name: clause} if clause else None,
                  affordances={name: block} if block else None, unseen_events={name: []})
    roster = [ScheduledAgent(agent_id=name, tier=0, ticks_since_last_action=9)]
    absent, tail_text = False, ""
    if kind == "P":
        sc = PSCENES[scene_key]
        ctx = base_ctx(name, player_input=sc["line"])
        msgs = pf.build_prompt(ctx, roster, all_active_npc_ids=CAST, addressee_id=sc["addressee"], wakes={name: list(sc["wakes"])}, **common)
        if arm == "C":
            to = sc["addressee"] or "the room"
            tail_text = f'Right now: Ken says to {to}: "{sc["line"]}"'
            if sc["wakes"]:
                tail_text += " Also just happened: " + " ".join(x["what"] for x in sc["wakes"])
    elif kind == "L":
        absent = True
        ctx = base_ctx(name)
        msgs = pf.build_prompt(ctx, roster, all_active_npc_ids=CAST, addressee_id=None, wakes={name: [dict(x) for x in LONG]}, idle=True, **common)
        if arm in ("C", "T"):
            tail_text = wake_sentence(LONG, absent=True, triage=(arm == "T"))
    else:  # K
        sc = KSCENES[scene_key]
        ctx = base_ctx(name, history=sc["history"], task=sc["task"])
        msgs = pf.build_prompt(ctx, roster, all_active_npc_ids=CAST, addressee_id=None, wakes={name: [dict(x) for x in sc["wake"]]}, idle=True, **common)
        if arm == "C":
            tail_text = wake_sentence(sc["wake"])
        elif arm == "D":
            task = f"You are on a task: {sc['task']}." if sc["task"] else "You are not on a task."
            tail_text = wake_sentence(sc["wake"]) + f' {task} You last said, {sc["age"]} ago: "{sc["last"]}"'
    return finish(msgs, absent, tail_text), {name: affordances.allowed_commands(kernel, reg)}


async def reply(kind, scene_key, arm, name, kernels, sem):
    msgs, allowed = build(kind, scene_key, arm, name, kernels)
    async with sem:
        res = await llm_client.generate(msgs)
    r = response_expander.expand_response(res.content, [name], allowed=allowed, one_sentence=frozenset([name]))[0]
    cmds = [a.command + (f"({a.target})" if a.target else "") for a in r.actions]
    return {"kind": kind, "scene": scene_key, "arm": arm, "name": name, "says": r.utterance or "", "cmds": cmds}


def hit(rx, row):
    return bool(row["says"] and re.search(rx, row["says"], re.I))


def acts_at_player(row):
    return any(AT_PLAYER.search(c) for c in row["cmds"])


def pct(a, b):
    return f"{a}/{b}"


async def go():
    await pq.init()
    kernels = await load_kernels(CAST)
    print("identity kernels loaded:", sorted(k for k, v in kernels.items() if v) or "NONE (not the production prompt)")
    sem = asyncio.Semaphore(4)
    jobs = []
    for s in PSCENES:
        jobs += [("P", s, a, n) for a in "AC" for n in CAST for _ in range(N)]
    jobs += [("L", "L five wakes", a, n) for a in "ACT" for n in CAST for _ in range(N)]
    for s in KSCENES:
        jobs += [("K", s, a, "Hulda") for a in "ACD" for _ in range(KN)]
    out = await asyncio.gather(*(reply(*j, kernels, sem) for j in jobs))
    json.dump(out, open(OUT, "w"), indent=1)

    print("\n############ P: PLAYER TURNS (spoke | acted at the player | about the player's line | about the news | both) ############")
    for s, sc in PSCENES.items():
        for a in "AC":
            rows = [r for r in out if r["scene"] == s and r["arm"] == a]
            if sc["addressee"]:
                add = [r for r in rows if r["name"] == sc["addressee"]]
                by = [r for r in rows if r["name"] != sc["addressee"]]
                print(f"  {s:30s} {a}: addressee spoke {sum(1 for r in add if r['says'])}/{len(add)}, about the order {sum(hit(sc['about'], r) for r in add)}/{len(add)} | "
                      f"bystanders spoke {sum(1 for r in by if r['says'])}/{len(by)}")
            else:
                nk = ITEMS[sc["news"]]
                about = [r for r in rows if hit(sc["about"], r)]
                news = [r for r in rows if hit(nk[0], r) or any(re.search(nk[1], c, re.I) for c in r["cmds"])]
                both = [r for r in rows if r in about and r in news]
                print(f"  {s:30s} {a}: {len(rows)} replies, spoke {sum(1 for r in rows if r['says'])} | at player {sum(acts_at_player(r) for r in rows)} | "
                      f"answers the line {len(about)} | reacts to the news {len(news)} | both {len(both)}")

    print("\n############ L: FIVE WAKES (replies that address each item by speech or action; 32 per arm) ############")
    for a, label in (("A", "current"), ("C", "tail, all five, oldest first"), ("T", "tail, triage")):
        rows = [r for r in out if r["kind"] == "L" and r["arm"] == a]
        per = {k: sum(1 for r in rows if hit(v[0], r) or any(re.search(v[1], c, re.I) for c in r["cmds"])) for k, v in ITEMS.items()}
        mean = sum(sum(1 for k, v in ITEMS.items() if hit(v[0], r) or any(re.search(v[1], c, re.I) for c in r["cmds"])) for r in rows) / max(1, len(rows))
        danger = sum(1 for r in rows if any(hit(ITEMS[k][0], r) or any(re.search(ITEMS[k][1], c, re.I) for c in r["cmds"]) for k in ("bear", "fight")))
        print(f"  {a} {label:30s} spoke {sum(1 for r in rows if r['says'])}/{len(rows)} | at player {sum(acts_at_player(r) for r in rows)} | "
              f"danger addressed {danger} | items per reply {mean:.2f} | " + ", ".join(f"{k} {v}" for k, v in per.items()))

    print("\n############ K: CONTINUITY (Hulda, %d replies per arm) ############" % KN)
    for s, sc in KSCENES.items():
        for a, label in (("A", "current"), ("C", "tail: right now"), ("D", "tail: digest")):
            rows = [r for r in out if r["scene"] == s and r["arm"] == a]
            spoke = [r for r in rows if r["says"]]
            good = sum(1 for r in rows if sc["good"] and (hit(sc["good"], r) or any(re.search(sc["good"], c, re.I) for c in r["cmds"])))
            bad = sum(1 for r in rows if sc["bad"] and (hit(sc["bad"], r)))
            line = f"  {s:28s} {a} {label:16s} spoke {len(spoke)}/{len(rows)} | at player {sum(acts_at_player(r) for r in rows)}"
            if sc["good"]:
                line += f" | honours it {good}"
            if sc["bad"]:
                line += f" | greets or repeats {bad}"
            print(line)
            for r in spoke[:4]:
                print(f"        {r['says']!r}  {r['cmds']}")
asyncio.run(go())
