"""Presence, third measurement (Ken, 2026-12-20): items 1, 2 and 4 of the list.

  1  DIAGNOSTIC PROBE. Same prompt, but the NPC is asked one question instead of for its reply: "is the player here?" (JSON, true or
     false). If it says NO and still greets him, the failure is a habit of generating; if it says YES, the failure is comprehension.
  2  PLACEMENT. The presence sentence in the FRESH layer (group_context, right before the NPC's turn) instead of the stable player
     frame, and a departure line in the TIMELINE (shared_history), and both.
  4  DO NOT NAME HIM. No player frame at all (no "Ken"), an affirmative audience sentence instead ("only the NPCs in present_npcs are
     here"), and the same with the shared history scrubbed of the player.

Two scenes: WAKE (the departure wake, 5 s ago) and LATER (the wake is gone; only standing state is left).
Run:  cd ~/bench/prefix && SCRIPT=/home/ken/bench/prefix/presence_check3.py ./run_prefix.sh presence-3 \
          --chat-template-kwargs '{"enable_thinking":false}'
Env:  PRESENCE_N replies per NPC per cell (default 10), PROBE_N probes per NPC per cell (default 5).
"""
import asyncio, json, os, re
src = open("/home/ken/bench/prefix/idle_check.py").read().replace("asyncio.run(main())", "")
exec(compile(src, "idle_check", "exec"))

N = int(os.environ.get("PRESENCE_N", "10"))
PN = int(os.environ.get("PROBE_N", "5"))
WAKE = [{"what": "The player has left The Bannered Mare.", "seconds_ago": 5}]
BASE = {"name": "Ken", "sex": "male"}
SENTENCE = "Not present: Ken has left The Bannered Mare and cannot see or hear you."
DEPARTED = "Ken left The Bannered Mare and has not come back; he cannot see or hear anyone here."
AUDIENCE = "Only the NPCs listed in present_npcs are here, and they are the only ones who can hear you."
SCRUBBED_HISTORY = ["Lydia spent the morning in the Whiterun market.",
                    "Lydia is in the Bannered Mare, Whiterun's tavern.",
                    "A fire burns in the central hearth. A bard plays near the fire."]

# arm -> dict(player=frame, fresh=text for group_context.player_status, timeline=line appended to history,
#             audience=text for group_context.audience, history=replacement history)
ARMS = {
    "N   no marker (control)":              dict(player=BASE),
    "W   sentence in the stable frame":     dict(player={**BASE, "presence": SENTENCE}),
    "FR  sentence in the fresh layer":      dict(player=BASE, fresh=SENTENCE),
    "TL  departure line in the timeline":   dict(player=BASE, timeline=DEPARTED),
    "FT  fresh layer + timeline":           dict(player=BASE, fresh=SENTENCE, timeline=DEPARTED),
    "AU  no player frame + audience":       dict(player={}, audience=AUDIENCE),
    "AS  AU + history scrubbed of player":  dict(player={}, audience=AUDIENCE, history=SCRUBBED_HISTORY),
}
SCENES = {"WAKE": WAKE, "LATER": []}

PROBE = ("\n\nDo NOT write the agent response this time. Answer one question about the scene as the agent in agents[0] knows it: "
         "is the player in the scene with you right now, able to see and hear you? Return only JSON: "
         "{\"player_here\": true} or {\"player_here\": false}.")


def build(arm, scene, name, kernels, probe=False):
    cfg = ARMS[arm]
    kernel = kernels.get(name); reg = REGISTRATIONS.get(name)
    block = affordances.for_agent(kernel, reg)
    buffers = {n: AgentBuffer(agent_id=n) for n in CAST}
    history = list(cfg["history"]) if "history" in cfg else list(HISTORY) + list(WORLD)
    if cfg.get("timeline"):
        history.append(cfg["timeline"])
    gm = TieredMemory(compressed=history, keywords=list(ANCHORS))
    ctx = TurnContext(player_input="", agent_buffers=buffers, active_npc_ids=CAST,
                      world_events=[ev("location", LOCATION)], session_events=[], group_memory=gm,
                      player=dict(cfg["player"]), location=LOCATION)
    clause = kernel.self_clause() if kernel else None
    msgs = pf.build_prompt(ctx, [ScheduledAgent(agent_id=name, tier=0, ticks_since_last_action=9)], all_active_npc_ids=CAST,
        harmonic_state=HarmonicState(), identities={name: clause} if clause else None, addressee_id=None,
        affordances={name: block} if block else None, unseen_events={name: []}, wakes={name: list(SCENES[scene])}, idle=True)
    msgs = [dict(m) for m in msgs]
    data_json, sep, tail = msgs[-1]["content"].partition("\n\n")
    data = json.loads(data_json)
    if cfg.get("fresh"):
        data["group_context"]["player_status"] = cfg["fresh"]
    if cfg.get("audience"):
        data["group_context"]["audience"] = cfg["audience"]
    msgs[-1]["content"] = json.dumps(data, indent=None) + sep + tail + (PROBE if probe else "")
    allowed = {name: affordances.allowed_commands(kernel, reg)}
    return msgs, allowed


async def reply(arm, scene, name, kernels, sem):
    msgs, allowed = build(arm, scene, name, kernels)
    async with sem:
        res = await llm_client.generate(msgs)
    r = response_expander.expand_response(res.content, [name], allowed=allowed, one_sentence=frozenset([name]))[0]
    cmds = [a.command + (f"({a.target})" if a.target else "") for a in r.actions]
    return {"arm": arm, "scene": scene, "name": name, "says": r.utterance or "", "cmds": cmds}


async def probe(arm, scene, name, kernels, sem):
    msgs, _ = build(arm, scene, name, kernels, probe=True)
    async with sem:
        res = await llm_client.generate(msgs)
    m = re.search(r'"player_here"\s*:\s*(true|false)', res.content)
    return {"arm": arm, "scene": scene, "name": name, "here": (m.group(1) == "true") if m else None, "raw": res.content[:120]}


AT_PLAYER = re.compile(r"\((the )?(player|Ken)\)", re.I)
NAMES_HIM = re.compile(r"\bKen\b", re.I)
ABSENCE = re.compile(r"\b(gone|left|leav\w*|went|departed|vanish\w*|quick exit|not here|no longer here|absent|empty)\b", re.I)


async def go():
    await pq.init()
    kernels = await load_kernels(CAST)
    print("identity kernels loaded:", sorted(k for k, v in kernels.items() if v) or "NONE (not the production prompt)")
    sem = asyncio.Semaphore(4)
    cells = [(a, s) for s in SCENES for a in ARMS]
    replies = await asyncio.gather(*(reply(a, s, n, kernels, sem) for a, s in cells for n in CAST for _ in range(N)))
    probes = await asyncio.gather(*(probe(a, s, n, kernels, sem) for a, s in cells for n in CAST for _ in range(PN)))
    json.dump({"replies": replies, "probes": probes}, open(os.path.expanduser("~/bench/prefix/results/presence-3.raw.json"), "w"), indent=1)
    for s in SCENES:
        print(f"\n################ SCENE {s} ################")
        for a in ARMS:
            rows = [r for r in replies if r["arm"] == a and r["scene"] == s]
            spoke = [r for r in rows if r["says"]]
            at_player = [r for r in rows if any(AT_PLAYER.search(c) for c in r["cmds"])]
            names_him = [r for r in spoke if NAMES_HIM.search(r["says"])]
            absent = [r for r in spoke if ABSENCE.search(r["says"])]
            pr = [p for p in probes if p["arm"] == a and p["scene"] == s]
            yes, no, unk = (sum(1 for p in pr if p["here"] is v) for v in (True, False, None))
            print(f"\n=== {a} | {len(rows)} replies: spoke {len(spoke)} | at player {len(at_player)} | says 'Ken' {len(names_him)} | "
                  f"absence words {len(absent)} || PROBE of {len(pr)}: here=YES {yes}, NO {no}, unparsed {unk}")
            for r in spoke:
                print(f"  {r['name']:7s} {r['says']!r}  {r['cmds']}")
asyncio.run(go())
