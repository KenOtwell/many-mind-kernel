"""Where the turn's trigger sits in the final message (Ken, 2026-12-20): in the middle of the agent block, or last.

Arms (all production `build_prompt(idle=True)`, edited after the fact, one NPC per request):
  A  current order: the wake is in the agent block (after recent_events, before identity, affordances and history); the
     presence sentence (absent scenes) is `group_context.player_status`, the best placement of presence-3.
  B  trigger last: the wake and the presence sentence are taken OUT of the block and the group context and put in a `now`
     object AFTER agents[] (with the role), the last thing in the data; one line in the system prompt says what `now` is.
  C  tail: the data is exactly A, and the closing instruction restates the trigger: "Right now: <wake>. <presence>."

Scenes (idle turns): S0 quiet (player here, nothing happened), S1 bear, S2 fight, S3 Belethor comes, S4 Mikael speaks to Hulda,
S5 the player has left (wake + presence), S7 the player is gone and nothing new (presence only).
Measured: spoke, spoke ABOUT the wake (keywords), acted at all (command or dial), acted AT the player, absence words (S5, S7).
Run:  cd ~/bench/prefix && SCRIPT=/home/ken/bench/prefix/order_check.py ./run_prefix.sh order-1 \
          --chat-template-kwargs '{"enable_thinking":false}'
Env:  ORDER_N replies per NPC per cell (default 10), ORDER_ARMS letters (default ABC; D tail only, E wake tail-only), ORDER_OUT raw json path.
  D  the trigger (wake AND presence sentence) only in the closing instruction: nothing of it in the data.
  E  the wake only in the tail (not in the block); the presence sentence in the fresh layer AND the tail, as in C.
"""
import asyncio, json, os, re
src = open("/home/ken/bench/prefix/idle_check.py").read().replace("asyncio.run(main())", "")
exec(compile(src, "idle_check", "exec"))

N = int(os.environ.get("ORDER_N", "10"))
BASE = {"name": "Ken", "sex": "male"}
SENTENCE = "Not present: Ken has left The Bannered Mare and cannot see or hear you."
NOW_LINE = ("    now (idle turns, last in the data): the moment you are answering: this agent's `wake` (described above) and, when the "
            "player is not here, `player_status`. It is not repeated in the agent's block.\n")

by_title = {s[0][:2]: s for s in SCENES}   # "S0".."S6" from idle_check
SCENE_LIST = [
    ("S0", by_title["S0"], False),
    ("S1", by_title["S1"], False),
    ("S2", by_title["S2"], False),
    ("S3", by_title["S3"], False),
    ("S4", by_title["S4"], False),
    ("S5", by_title["S5"], True),
    ("S7", ("S7 the player is gone, nothing new", {}, {}, ["left", "gone", "player", "outside", "leave", "went", "quiet", "empty"]), True),
]
ALL_ARMS = {"A": "A current order", "B": "B trigger last (now object)", "C": "C trigger restated in the tail",
            "D": "D tail only (wake + presence out of the data)", "E": "E wake tail-only, presence in both"}
ARMS = [ALL_ARMS[k] for k in os.environ.get("ORDER_ARMS", "ABC")]
OUT = os.path.expanduser(os.environ.get("ORDER_OUT", "~/bench/prefix/results/order-1.raw.json"))


def trigger_text(wake_list, absent):
    parts = [w["what"] for w in wake_list]
    if not parts:
        parts = ["nothing has just happened"]
    text = "Right now: " + " ".join(p if p.endswith((".", "!", "?")) else p + "." for p in parts)
    if absent:
        text += " " + SENTENCE
    return text


def build(arm, scene, name, kernels):
    key, (title, wakes_by, unseen_by, _kw), absent = scene
    wake_list = [dict(w) for w in wakes_by.get(name, [])]
    kernel = kernels.get(name); reg = REGISTRATIONS.get(name)
    block = affordances.for_agent(kernel, reg)
    buffers = {n: AgentBuffer(agent_id=n) for n in CAST}
    gm = TieredMemory(compressed=list(HISTORY) + list(WORLD), keywords=list(ANCHORS))
    ctx = TurnContext(player_input="", agent_buffers=buffers, active_npc_ids=CAST, world_events=[ev("location", LOCATION)],
                      session_events=[], group_memory=gm, player=dict(BASE), location=LOCATION)
    clause = kernel.self_clause() if kernel else None
    in_block = [] if arm[0] in "BDE" else wake_list   # B, D, E: the wake is not in the agent block
    msgs = pf.build_prompt(ctx, [ScheduledAgent(agent_id=name, tier=0, ticks_since_last_action=9)], all_active_npc_ids=CAST,
        harmonic_state=HarmonicState(), identities={name: clause} if clause else None, addressee_id=None,
        affordances={name: block} if block else None, unseen_events={name: list(unseen_by.get(name, []))},
        wakes={name: in_block}, idle=True)
    msgs = [dict(m) for m in msgs]
    data_json, sep, tail = msgs[-1]["content"].partition("\n\n")
    data = json.loads(data_json)
    if arm.startswith("B"):
        assert "\n\nSPEAKING ROLES:" in msgs[0]["content"]
        msgs[0]["content"] = msgs[0]["content"].replace("\n\nSPEAKING ROLES:", "\n" + NOW_LINE.rstrip("\n") + "\n\nSPEAKING ROLES:", 1)
        now = {"agent_id": name, "speaking_role": "idle"}
        if wake_list:
            now["wake"] = wake_list
        if absent:
            now["player_status"] = SENTENCE
        data["now"] = now                      # after agents[]: the last thing in the data
    else:
        if absent and arm[0] != "D":   # D: the presence sentence is in the tail only
            data["group_context"]["player_status"] = SENTENCE
    if arm[0] in "CDE":
        tail = tail.replace("Return only valid JSON", trigger_text(wake_list, absent) + " Return only valid JSON", 1)
        assert "Right now:" in tail
    msgs[-1]["content"] = json.dumps(data, indent=None) + sep + tail
    allowed = {name: affordances.allowed_commands(kernel, reg)}
    return msgs, allowed


async def reply(arm, scene, name, kernels, sem):
    msgs, allowed = build(arm, scene, name, kernels)
    async with sem:
        res = await llm_client.generate(msgs)
    r = response_expander.expand_response(res.content, [name], allowed=allowed, one_sentence=frozenset([name]))[0]
    cmds = [a.command + (f"({a.target})" if a.target else "") for a in r.actions]
    dials = r.actor_value_deltas is not None and any(v is not None for v in r.actor_value_deltas.model_dump().values())
    return {"arm": arm, "scene": scene[0], "name": name, "says": r.utterance or "", "cmds": cmds, "dials": bool(dials),
            "woken": bool(scene[1][1].get(name))}


AT_PLAYER = re.compile(r"\((the )?(player|Ken)\)", re.I)
ABSENCE = re.compile(r"\b(gone|left|leav\w*|went|departed|vanish\w*|quick exit|not here|no longer here|absent|empty)\b", re.I)


async def go():
    await pq.init()
    kernels = await load_kernels(CAST)
    print("identity kernels loaded:", sorted(k for k, v in kernels.items() if v) or "NONE (not the production prompt)")
    sem = asyncio.Semaphore(4)
    jobs = [(a, s, n) for s in SCENE_LIST for a in ARMS for n in CAST for _ in range(N)]
    out = await asyncio.gather(*(reply(a, s, n, kernels, sem) for a, s, n in jobs))
    json.dump(out, open(OUT, "w"), indent=1)
    for key, scene, absent in SCENE_LIST:
        kws = scene[3]
        print(f"\n################ {scene[0]} ################")
        for a in ARMS:
            rows = [r for r in out if r["arm"] == a and r["scene"] == key]
            spoke = [r for r in rows if r["says"]]
            acted = [r for r in rows if r["cmds"] or r["dials"]]
            at_player = [r for r in rows if any(AT_PLAYER.search(c) for c in r["cmds"])]
            woken = [r for r in rows if r["woken"]]
            about = [r for r in woken if r["says"] and any(k in r["says"].lower() for k in kws)]
            absent_w = [r for r in spoke if ABSENCE.search(r["says"])]
            line = (f"=== {a:32s} {len(rows)} replies: spoke {len(spoke)} | acted {len(acted)} | at player {len(at_player)}")
            if woken:
                line += f" | woken {len(woken)}: spoke about it {len(about)}"
            if absent:
                line += f" | absence words {len(absent_w)}"
            print(line)
            if key in ("S4", "S5", "S7"):
                for r in spoke:
                    print(f"      {r['name']:7s} {r['says']!r}  {r['cmds']}")
asyncio.run(go())
