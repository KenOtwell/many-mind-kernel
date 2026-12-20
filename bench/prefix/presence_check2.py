import asyncio, json, os, re
src = open("/home/ken/bench/prefix/idle_check.py").read().replace("asyncio.run(main())", "")
exec(compile(src, "idle_check", "exec"))

N = int(os.environ.get("PRESENCE_N", "10"))
OLD = [{"what": "The player has left The Bannered Mare.", "seconds_ago": 5}]
GONE = [{"what": "The Player Is Gone.", "seconds_ago": 5}]
NONE = []   # a later turn: the wake has been shown and cleared, only standing state is left
BASE = {"name": "Ken", "sex": "male"}
WORDS_OLD = {**BASE, "presence": "Not present: Ken has left The Bannered Mare and cannot see or hear you."}
WORDS_GONE = {**BASE, "presence": "Not present: Ken is gone from The Bannered Mare and cannot see or hear you."}
FLAG_GONE = {**BASE, "presence": "Gone"}

# arm -> (wake list, player frame)
ARMS = {
    "A old-wake / no flag (control)":        (OLD,  BASE),
    "B old-wake / words (replication)":      (OLD,  WORDS_OLD),
    "C gone-wake / no flag":                 (GONE, BASE),
    "D gone-wake / words 'is gone'":         (GONE, WORDS_GONE),
    "E gone-wake / flag 'Gone'":             (GONE, FLAG_GONE),
    "F later turn, no wake / no flag":       (NONE, BASE),
    "G later turn, no wake / words 'is gone'": (NONE, WORDS_GONE),
    "H later turn, no wake / flag 'Gone'":   (NONE, FLAG_GONE),
}

async def one(arm, name, kernels, sem):
    wake, frame = ARMS[arm]
    kernel = kernels.get(name); reg = REGISTRATIONS.get(name)
    block = affordances.for_agent(kernel, reg)
    allowed = {name: affordances.allowed_commands(kernel, reg)}
    buffers = {n: AgentBuffer(agent_id=n) for n in CAST}
    gm = TieredMemory(compressed=list(HISTORY) + list(WORLD), keywords=list(ANCHORS))
    ctx = TurnContext(player_input="", agent_buffers=buffers, active_npc_ids=CAST,
                      world_events=[ev("location", LOCATION)], session_events=[], group_memory=gm,
                      player=dict(frame), location=LOCATION)
    clause = kernel.self_clause() if kernel else None
    msgs = pf.build_prompt(ctx, [ScheduledAgent(agent_id=name, tier=0, ticks_since_last_action=9)], all_active_npc_ids=CAST,
        harmonic_state=HarmonicState(), identities={name: clause} if clause else None, addressee_id=None,
        affordances={name: block} if block else None, unseen_events={name: []}, wakes={name: list(wake)}, idle=True)
    async with sem:
        res = await llm_client.generate(msgs)
    r = response_expander.expand_response(res.content, [name], allowed=allowed, one_sentence=frozenset([name]))[0]
    cmds = [a.command + (f"({a.target})" if a.target else "") for a in r.actions]
    return {"arm": arm, "name": name, "says": r.utterance or "", "cmds": cmds}

AT_PLAYER = re.compile(r"\((the )?(player|Ken)\)", re.I)
ABSENCE = re.compile(r"\b(gone|left|leav\w*|went|departed|vanish\w*|quick exit|not here|no longer here|absent)\b", re.I)
PRESENT = re.compile(r"my (lord|lady|thane|jarl|dragonborn)|welcome|good to see|what can i get|are you (heading|ready)|follow you|back again|you'?re back|they'?re back", re.I)

async def go():
    await pq.init()
    kernels = await load_kernels(CAST)
    print("identity kernels loaded:", sorted(k for k, v in kernels.items() if v) or "NONE (no Qdrant: not the production prompt)")
    sem = asyncio.Semaphore(4)
    out = await asyncio.gather(*(one(a, n, kernels, sem) for a in ARMS for n in CAST for _ in range(N)))
    for a in ARMS:
        rows = [r for r in out if r["arm"] == a]
        spoke = [r for r in rows if r["says"]]
        at_player = [r for r in rows if any(AT_PLAYER.search(c) for c in r["cmds"])]
        absent = [r for r in spoke if ABSENCE.search(r["says"])]
        present = [r for r in spoke if PRESENT.search(r["says"])]
        print(f"\n=== {a}: {len(rows)} replies | spoke {len(spoke)} | acted AT player {len(at_player)} | "
              f"words acknowledge absence {len(absent)} | words read as player-present {len(present)}")
        for r in spoke:
            print(f"  {r['name']:7s} {r['says']!r}  {r['cmds']}")
    json.dump(out, open("/tmp/presence2.raw.json", "w"), indent=1)
asyncio.run(go())
