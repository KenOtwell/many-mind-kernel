#!/usr/bin/env python
"""Show real replies: production prompt (split layout, roster-wide addressee, identity clauses loaded from the
seeded Qdrant profiles), production llm_client with the qwen36-35b-a3b profile, production extractor.
One NPC per request, as in the planned queue.

Scenarios: two player questions, and one unprompted scene (the player_input key is removed from the prompt, which is
a harness-only framing: production has no unprompted-turn prompt yet)."""
from __future__ import annotations

import asyncio
import json
import os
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
from progeny.src import identity_kernel, llm_client, prompt_formatter as pf, response_expander  # noqa: E402
from progeny.src import qdrant_client as pq  # noqa: E402
from progeny.src.agent_scheduler import ScheduledAgent  # noqa: E402
from progeny.src.event_accumulator import AgentBuffer, TieredMemory, TurnContext  # noqa: E402
from shared.constants import ACTOR_VALUE_RANGES  # noqa: E402
from shared.schemas import TypedEvent  # noqa: E402


def ev(kind: str, text: str, ts: float = 100.0) -> TypedEvent:
    return TypedEvent(event_type=kind, local_ts="2026-12-08T12:00:00", game_ts=ts, raw_data=text)


MARKET = dict(
    location="Whiterun Market",
    cast=[("Lydia", 0), ("Belethor", 1), ("Ysolda", 1), ("Adrianne Avenicci", 2)],
    history=["The player arrived in Whiterun this morning with their follower Lydia.",
             "The player has been browsing the market stalls."],
    anchors=["whiterun | market | morning"],
    world=["It is a clear morning in Whiterun. The market stalls are open."],
)
TAVERN = dict(
    location="The Bannered Mare",
    cast=[("Lydia", 0), ("Hulda", 1), ("Mikael", 1), ("Saadia", 2)],
    history=["The player and Lydia spent the morning in the Whiterun market."],
    anchors=["whiterun | bannered mare | tavern"],
    world=["The player walks into the Bannered Mare, Whiterun's tavern. Lydia follows them in.",
           "A fire burns in the central hearth. A bard plays near the fire."],
)

DIAL_NAMES = {
    "Mood": ["Neutral", "Anger", "Fear", "Happy", "Sad", "Surprised", "Puzzled", "Disgusted"],
    "Aggression": ["Unaggressive", "Aggressive", "Very Aggressive", "Frenzied"],
    "Confidence": ["Cowardly", "Cautious", "Average", "Brave", "Foolhardy"],
    "Assistance": ["Nobody", "Allies", "Friends and allies"],
    "Morality": ["Any crime", "Violence vs enemies", "Property crime", "No crime"],
}


def build_context(scn: dict, player_input: str) -> tuple[TurnContext, HarmonicState]:
    ids = [n for n, _ in scn["cast"]]
    state = HarmonicState()
    buffers = {n: AgentBuffer(agent_id=n) for n in ids}
    gm = TieredMemory(compressed=list(scn["history"]), keywords=list(scn["anchors"]))
    world = [ev("location", scn["location"])] + [ev("info", t) for t in scn["world"]]
    return TurnContext(player_input=player_input, agent_buffers=buffers, active_npc_ids=ids,
                       world_events=world, session_events=[], group_memory=gm), state


async def load_identities(ids: list[str]) -> dict:
    out = {}
    for n in ids:
        try:
            payload = await pq.read_profile(identity_kernel.agent_id_to_slug(n))
        except Exception as exc:  # noqa: BLE001
            print(f"  (no identity for {n}: {type(exc).__name__})")
            continue
        if payload:
            clause = identity_kernel.parse_kernel(n, payload).self_clause()
            if clause:
                out[n] = clause
    return out


def decode_dials(avd) -> str:
    if not avd:
        return "-"
    parts = []
    for k, v in avd.model_dump(exclude_none=True).items():
        names = DIAL_NAMES.get(k)
        parts.append(f"{k}={names[v] if names and 0 <= v < len(names) else v}")
    return ", ".join(parts)


async def run(title: str, scn: dict, player_input: str, identities: dict, unprompted: bool = False) -> None:
    ctx, state = build_context(scn, player_input)
    ids = [n for n, _ in scn["cast"]]
    addressee = None if unprompted else pf.resolve_addressee_id(player_input, ids, None)
    print("\n" + "=" * 100)
    print(title)
    print(f"  scene: {scn['location']} | present: {', '.join(ids)}"
          + ("" if unprompted else f" | addressee: {addressee or 'nobody in particular'}"))
    for name, tier in scn["cast"]:
        roster = [ScheduledAgent(agent_id=name, tier=tier, ticks_since_last_action=1)]
        msgs = pf.build_prompt(ctx, roster, all_active_npc_ids=ids, harmonic_state=state,
                               identities={name: identities[name]} if name in identities else None,
                               addressee_id=addressee)
        if unprompted:  # harness-only: no player_input in the prompt
            head, _, tail = msgs[-1]["content"].partition("\n\n")
            data = json.loads(head)
            data.pop("player_input", None)
            msgs[-1] = {"role": "user", "content": json.dumps(data, indent=None) + "\n\n" + tail}
        t0 = time.perf_counter()
        res = await llm_client.generate(msgs)
        wall = time.perf_counter() - t0
        out = response_expander.expand_response(res.content, [name])[0]
        acts = [a.command + (f"({a.target})" if a.target else "") for a in out.actions] + [a.name for a in out.acts]
        print(f"\n  {name} (tier {tier}, {res.generated_tokens} tokens, {wall:.1f} s, finish={res.finish_reason}):")
        print(f"    says:    {out.utterance!r}" if out.utterance else "    says:    (silent)")
        print(f"    dials:   {decode_dials(out.actor_value_deltas)}")
        print(f"    acts:    {acts or '-'}")
        print(f"    memory:  {[m.text for m in out.new_memories] or '-'}")
        print(f"    feeling: {'updated (15-axis vector)' if out.updated_harmonics else '-'}")


async def main() -> None:
    await pq.init()
    all_ids = sorted({n for s in (MARKET, TAVERN) for n, _ in s["cast"]})
    identities = await load_identities(all_ids)
    print("identity clauses loaded for:", sorted(identities) or "none")
    if identities:
        n = sorted(identities)[0]
        print(f"  example ({n}):", json.dumps(identities[n])[:300])
    await run("1. PLAYER: \"Where can I buy a good bow?\"", MARKET, "Where can I buy a good bow?", identities)
    await run("2. PLAYER: \"How's the hunting around here?\"", MARKET, "How's the hunting around here?", identities)
    await run("3. NO PLAYER PROMPT: the player walks into the Bannered Mare, Lydia follows", TAVERN, "",
              identities, unprompted=True)


asyncio.run(main())
