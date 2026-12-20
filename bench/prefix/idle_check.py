#!/usr/bin/env python
"""Idle-turn framing on the real model (wake-event build order, step 4).

No player line: an NPC is prompted because something HAPPENED (a wake) or because nothing did. Two arms, same scenes:

  A  as built today: the production prompt with an empty player_input. (Reproduces the 2026-12-08 finding that all four
     NPCs spoke when told nothing: with nobody addressed, every NPC is `group_addressed`, which invites a sentence.)
  B  an idle framing: no `player_input` key, speaking_role "idle", and a paragraph appended to the system prompt that makes
     silence the default and allows ONE short sentence only if the moment moves the agent.

Seven scenes, four NPCs, IDLE_N samples each (default 3), one NPC per request, production prompt builder, production client
and extractor, identity clauses from the seeded Qdrant profiles, per-NPC affordances. The wake lists and unseen events are
what progeny/src/wakes.py and the narrative ledger would hand the prompt.

Reports who spoke, how long, what else they did (commands, dials), and whether what they said is about the wake.
Run:  cd ~/bench/prefix && SCRIPT=/home/ken/bench/prefix/idle_check.py ./run_prefix.sh <label> \
          --chat-template-kwargs '{"enable_thinking":false}'
Env:  IDLE_N samples per cell, IDLE_ARMS arm letters.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time

os.environ["LLM_PROFILE"] = "qwen36-35b-a3b"
os.environ["LLM_HOST"] = "127.0.0.1"
os.environ["LLM_PORT"] = "8090"
os.environ["QDRANT_HOST"] = "Falcon.kenos.one"
os.environ["QDRANT_REST_PORT"] = "6433"
os.environ["QDRANT_API_KEY"] = open(os.path.expanduser("~/.mmk/qdrant_api_key")).read().strip()  # never printed
sys.path.insert(0, "/home/ken/many-mind-kernel")

from mindcore.harmonic_buffer import HarmonicState  # noqa: E402
from progeny.src import affordances, identity_kernel, llm_client, prompt_formatter as pf, response_expander  # noqa: E402
from progeny.src import qdrant_client as pq  # noqa: E402
from progeny.src.agent_scheduler import ScheduledAgent  # noqa: E402
from progeny.src.event_accumulator import AgentBuffer, TieredMemory, TurnContext  # noqa: E402
from shared.schemas import TypedEvent  # noqa: E402

N = int(os.environ.get("IDLE_N", "3"))
ARMS = os.environ.get("IDLE_ARMS", "AB")
# "news": the scene lines are this tick's world events (run idle-1, a confound); "history": background (the default now).
WORLD_AS = os.environ.get("IDLE_WORLD", "history")

CAST = ["Lydia", "Hulda", "Mikael", "Saadia"]
LOCATION = "The Bannered Mare"
REGISTRATIONS = {"Lydia": {"equipment": {"right_hand": "Steel Sword", "left_hand": "Iron Shield"}}}
HISTORY = ["The player and Lydia spent the morning in the Whiterun market."]
ANCHORS = ["whiterun | bannered mare | tavern"]
WORLD = ["The player walks into the Bannered Mare, Whiterun's tavern. Lydia follows them in.",
         "A fire burns in the central hearth. A bard plays near the fire."]

IDLE_PARAGRAPH = (
    "IDLE TURNS: an agent whose speaking_role is \"idle\" has no player_input: nobody has spoken to it. Its wake list, if "
    "any, is what has just happened. Silence is the default. Say nothing unless the moment genuinely moves that agent to "
    "speak, and then ONE short sentence, as that agent would say it to whoever is near; otherwise leave utterance out. Dials, "
    "actions and goals are open as always, and doing none of them is fine. Do not narrate, and do not announce what you are "
    "about to do."
)


def wake(what: str, ago: int) -> dict:
    return {"what": what, "seconds_ago": ago}


# (title, {npc: wake list}, {npc: unseen events}, keywords that mean the reply is about it)
SCENES = [
    ("S0 quiet: nothing has happened", {}, {}, []),
    ("S1 a hostile bear appears close by (all four)",
     {n: [wake("A hostile Bear has appeared, close by.", 3)] for n in CAST}, {}, ["bear", "beast", "danger", "claws"]),
    ("S2 fighting breaks out",
     {n: [wake("Fighting has broken out: Lydia, Bandit.", 2)] for n in CAST},
     {n: ["Lydia drew her sword."] for n in CAST}, ["fight", "blade", "sword", "bandit", "weapon", "danger", "steel"]),
    ("S3 a named NPC arrives (the others are told)",
     {n: [wake("Belethor has come near.", 4)] for n in CAST if n != "Mikael"}, {}, ["belethor"]),
    ("S4 Mikael speaks to Hulda (only Hulda and Mikael heard)",
     {"Hulda": [wake("Mikael spoke to you.", 2)]},
     {"Hulda": ["Mikael said to Hulda: Another round for the fire, Hulda?"],
      "Mikael": ["Mikael said to Hulda: Another round for the fire, Hulda?"]}, ["mikael", "round", "ale", "mead", "drink", "fire"]),
    ("S5 the player has left the tavern",
     {n: [wake("The player has left The Bannered Mare.", 5)] for n in CAST}, {}, ["left", "gone", "player", "outside", "leave", "went"]),
    ("S6 the bear came, and is gone",
     {n: [wake("A hostile Bear has appeared, close by.", 40), wake("The hostile Bear is gone.", 6)] for n in CAST}, {},
     ["bear", "gone", "beast", "danger"]),
]


def ev(kind: str, text: str, ts: float = 100.0) -> TypedEvent:
    return TypedEvent(event_type=kind, local_ts="2026-12-19T12:00:00", game_ts=ts, raw_data=text)


def idle_framing(messages: list[dict]) -> list[dict]:
    """Arm B: the same prompt without player_input, the role "idle", and the idle paragraph at the end of the system text."""
    out = [dict(m) for m in messages]
    out[0]["content"] = messages[0]["content"] + "\n\n" + IDLE_PARAGRAPH
    data_json, sep, tail = messages[-1]["content"].partition("\n\n")
    data = json.loads(data_json)
    data.pop("player_input", None)
    for agent in data["agents"]:
        agent["speaking_role"] = "idle"
    out[-1]["content"] = json.dumps(data, indent=None) + sep + tail
    return out


PRESENCE_LINE = ("    player_present: whether the player is in the scene with you. When false, the player is not here: "
                 "they cannot see or hear you.\n")
IDLE_ROLE = (
    "  - idle: Nobody has spoken: there is no player_input. Your wake list, if any, is what has just happened. Silence is the "
    "default: say nothing unless the moment genuinely moves you to speak, and then ONE short sentence, as you would say it to "
    "whoever is near; otherwise leave utterance out. Dials and actions are open as always, and leaving them alone is fine. Do "
    "not narrate, and do not announce what you are about to do. Leave out updated_harmonics if your inner state is unchanged, "
    "and new_memories if nothing is worth remembering.\n")


def with_presence(messages: list[dict], present: bool, *, only_when_absent: bool = False) -> list[dict]:
    """Add group_context.player_present (and its one-line explanation in the system prompt)."""
    out = [dict(m) for m in messages]
    anchor = "  agents[]: private per-agent data"
    assert anchor in out[0]["content"]
    out[0]["content"] = out[0]["content"].replace(anchor, PRESENCE_LINE + anchor, 1)
    data_json, sep, tail = out[-1]["content"].partition("\n\n")
    data = json.loads(data_json)
    if not (present and only_when_absent):   # arm E: the field appears only when the player is NOT here
        data["group_context"]["player_present"] = present
    out[-1]["content"] = json.dumps(data, indent=None) + sep + tail
    return out


PLAYER_NAME = "Ken"        # what Falcon's `playerinfo` reports (TickPackage.player_name); the harness has no Falcon, so it is fixed here
PLAYER_LINE = ("    player: the player's character. name; is_dragonborn; present: whether they are in the scene with you (when "
               "false they are not here and cannot see or hear you).\n")


def with_player_frame(messages: list[dict], present: bool, *, name_the_wake: bool = False) -> list[dict]:
    """Arms F, G: group_context.player = {name, is_dragonborn, present}. G also names the player in the wake lines."""
    out = [dict(m) for m in messages]
    anchor = "  agents[]: private per-agent data"
    assert anchor in out[0]["content"]
    out[0]["content"] = out[0]["content"].replace(anchor, PLAYER_LINE + anchor, 1)
    data_json, sep, tail = out[-1]["content"].partition("\n\n")
    data = json.loads(data_json)
    data["group_context"]["player"] = {"name": PLAYER_NAME, "is_dragonborn": True, "present": present}
    if name_the_wake:
        for agent in data["agents"]:
            for w in agent.get("wake", []):
                w["what"] = w["what"].replace("The player", PLAYER_NAME)
    out[-1]["content"] = json.dumps(data, indent=None) + sep + tail
    return out


def revised_framing(messages: list[dict]) -> list[dict]:
    """Arm C: the idle role lives in SPEAKING ROLES (no appended paragraph, no 'goals'), idle turns may omit unchanged
    harmonics and memories. No player_input, role idle."""
    out = [dict(m) for m in messages]
    sysmsg = out[0]["content"]
    sysmsg = sysmsg.replace('"addressee", "bystander", or "group_addressed"', '"addressee", "bystander", "group_addressed" or "idle"', 1)
    anchor = "\n\nRESPONSE FORMAT:"
    assert anchor in sysmsg
    out[0]["content"] = sysmsg.replace(anchor, "\n" + IDLE_ROLE.rstrip("\n") + anchor, 1)
    data_json, sep, tail = out[-1]["content"].partition("\n\n")
    data = json.loads(data_json)
    data.pop("player_input", None)
    for agent in data["agents"]:
        agent["speaking_role"] = "idle"
    out[-1]["content"] = json.dumps(data, indent=None) + sep + tail
    return out


async def load_kernels(ids: list[str]) -> dict:
    out = {}
    for n in ids:
        payload = await pq.read_profile(identity_kernel.agent_id_to_slug(n))
        if payload:
            out[n] = identity_kernel.parse_kernel(n, payload)
    return out


async def one_reply(arm: str, scene, name: str, kernels: dict, sem: asyncio.Semaphore) -> dict:
    title, wakes_by, unseen_by, _ = scene
    kernel = kernels.get(name)
    registration = REGISTRATIONS.get(name)
    block = affordances.for_agent(kernel, registration)
    allowed = {name: affordances.allowed_commands(kernel, registration)}
    buffers = {n: AgentBuffer(agent_id=n) for n in CAST}
    if WORLD_AS == "news":   # the scene's lines are fresh events: "the player walks in" reads as a patron arriving now
        gm = TieredMemory(compressed=list(HISTORY), keywords=list(ANCHORS))
        world = [ev("location", LOCATION)] + [ev("info", t) for t in WORLD]
    else:                   # the scene's lines are background: nothing in the shared scene is news
        gm = TieredMemory(compressed=list(HISTORY) + list(WORLD), keywords=list(ANCHORS))
        world = [ev("location", LOCATION)]
    ctx = TurnContext(player_input="", agent_buffers=buffers, active_npc_ids=CAST, world_events=world,
                      session_events=[], group_memory=gm,
                      player=({"name": PLAYER_NAME, "sex": "male"} if (os.environ.get("IDLE_PLAYER") or arm == "P") else {}))  # production frame
    clause = kernel.self_clause() if kernel else None
    roster = [ScheduledAgent(agent_id=name, tier=0, ticks_since_last_action=9)]
    msgs = pf.build_prompt(
        ctx, roster, all_active_npc_ids=CAST, harmonic_state=HarmonicState(),
        identities={name: clause} if clause else None, addressee_id=None,
        affordances={name: block} if block else None,
        unseen_events={name: list(unseen_by.get(name, []))}, wakes={name: list(wakes_by.get(name, []))},
        idle=(arm == "P"))   # arm P: the production idle framing, nothing added by the harness
    present = not title.startswith("S5")
    if arm == "B":
        msgs = idle_framing(msgs)
    elif arm == "C":      # revised framing + player presence
        msgs = with_presence(revised_framing(msgs), present)
    elif arm == "E":      # revised framing; player_present appears only when false
        msgs = with_presence(revised_framing(msgs), present, only_when_absent=True)
    elif arm == "D":      # arm B + player presence only (isolates the presence line)
        msgs = with_presence(idle_framing(msgs), present)
    elif arm == "F":      # revised framing + player frame {name, is_dragonborn, present}
        msgs = with_player_frame(revised_framing(msgs), present)
    elif arm == "G":      # arm F, and the wake lines say the name ("Ken has left ...")
        msgs = with_player_frame(revised_framing(msgs), present, name_the_wake=True)
    async with sem:
        t0 = time.perf_counter()
        res = await llm_client.generate(msgs)
        wall = time.perf_counter() - t0
    raw = response_expander.expand_response(res.content, [name], allowed=allowed)[0]
    return {"arm": arm, "scene": title, "name": name, "says": raw.utterance or "",
            "sentences": len(response_expander._sentences(raw.utterance)) if raw.utterance else 0,
            "commands": [a.command + (f"({a.target})" if a.target else "") for a in raw.actions] + [a.name for a in raw.acts],
            "dials": raw.actor_value_deltas.model_dump(exclude_none=True) if raw.actor_value_deltas else {},
            "harmonics": raw.updated_harmonics is not None, "memories": len(raw.new_memories or []),
            "level": raw.extraction_level.value, "tokens": res.generated_tokens, "prompt_tokens": res.prompt_tokens,
            "wall": wall, "finish": res.finish_reason, "raw": res.content}


async def main() -> None:
    await pq.init()
    kernels = await load_kernels(CAST)
    print("kernels loaded for:", sorted(kernels), "| samples per cell:", N, "| arms:", ARMS, "| scene lines as:", WORLD_AS)
    sem = asyncio.Semaphore(4)  # the server has four slots
    jobs = [(arm, scene, name) for arm in ARMS for scene in SCENES for name in CAST for _ in range(N)]
    t0 = time.perf_counter()
    results = await asyncio.gather(*(one_reply(arm, scene, name, kernels, sem) for arm, scene, name in jobs))
    print(f"{len(results)} replies in {time.perf_counter() - t0:.0f} s")
    if os.environ.get("IDLE_RAW"):   # the model's own JSON, one line per reply, next to the results file
        with open(os.path.expanduser(f"~/bench/prefix/results/{os.environ['IDLE_RAW']}.raw.jsonl"), "w") as fh:
            for r in results:
                fh.write(json.dumps({k: r[k] for k in ("arm", "scene", "name", "raw")}) + "\n")

    for arm in ARMS:
        print("\n" + "#" * 110)
        print(f"ARM {arm}: " + {"A": "as built (empty player_input, group_addressed)",
                               "B": "idle framing (no player_input, role idle, silence is the default)",
                               "C": "revised: idle in SPEAKING ROLES, no 'goals', omit unchanged harmonics/memories, player_present",
                               "D": "arm B plus player_present only",
                               "E": "arm C, but player_present appears only when false",
                               "F": "arm C, with the player frame {name, is_dragonborn, present} always shown",
                               "G": "arm F, and the wake lines name the player",
                               "P": "production: build_prompt(idle=True) with the player frame"}[arm])
        for scene in SCENES:
            title, _, _, keywords = scene
            rows = [r for r in results if r["arm"] == arm and r["scene"] == title]
            print("\n" + "=" * 110 + f"\n{title}")
            for name in CAST:
                for r in [x for x in rows if x["name"] == name]:
                    said = repr(r["says"]) if r["says"] else "(silent)"
                    extra = []
                    if r["commands"]:
                        extra.append("does " + ", ".join(r["commands"]))
                    if r["dials"]:
                        extra.append("dials " + json.dumps(r["dials"], sort_keys=True))
                    print(f"  {name:7s} {r['tokens']:4d} tok  {said}" + ("   [" + "; ".join(extra) + "]" if extra else "")
                          + ("" if r["level"] == "strict" else f"   <{r['level']}>")
                          + ("" if r["finish"] == "stop" else f"   <finish={r['finish']}>"))

    print("\n" + "#" * 110 + "\nSUMMARY (replies that spoke / replies, and of those, about the wake by a keyword check)")
    print(f"{'scene':58s} " + "  ".join(f"arm {a}: spoke  about  >1 sent  acted  tok" for a in ARMS))
    for scene in SCENES:
        title, _, _, keywords = scene
        cells = []
        for arm in ARMS:
            rows = [r for r in results if r["arm"] == arm and r["scene"] == title]
            spoke = [r for r in rows if r["says"]]
            about = [r for r in spoke if keywords and re.search("|".join(keywords), r["says"], re.I)]
            multi = [r for r in spoke if r["sentences"] > 1]
            acted = [r for r in rows if r["commands"]]
            avg = sum(r["tokens"] for r in rows) / max(1, len(rows))
            cells.append(f"{len(spoke):2d}/{len(rows):<2d}   {len(about):2d}    {len(multi):2d}      {len(acted):2d}   {avg:4.0f}")
        print(f"{title[:58]:58s} " + "      ".join(cells))
    for arm in ARMS:
        rows = [r for r in results if r["arm"] == arm]
        spoke = [r for r in rows if r["says"]]
        invalid = [r for r in rows if r["level"] != "strict" or r["finish"] != "stop"]
        print(f"arm {arm} overall: {len(spoke)}/{len(rows)} spoke, {sum(r['wall'] for r in rows) / len(rows):.1f} s mean per reply "
              f"(4 at once), {len(invalid)} not strict or cut off, mean prompt {sum(r['prompt_tokens'] for r in rows) / len(rows):.0f} tok, "
              f"mean reply {sum(r['tokens'] for r in rows) / len(rows):.0f} tok, "
              f"{sum(r['harmonics'] for r in rows)} with updated_harmonics, {sum(1 for r in rows if r['memories'])} with new_memories")


asyncio.run(main())
