#!/usr/bin/env python
"""Affordance whitelist check on the real model: production prompt (split layout, identity clauses from the seeded
Qdrant profiles, per-NPC `affordances` block, roster-wide addressee), production llm_client with the qwen36-35b-a3b
profile, production extractor WITH the per-NPC whitelist. One NPC per request, as in the planned queue.

Reports, per reply: what the NPC offered, what it tried, what the whitelist dropped. Counts drops over the run."""
from __future__ import annotations

import asyncio
import json
import logging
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
from progeny.src import affordances, identity_kernel, llm_client, prompt_formatter as pf, response_expander  # noqa: E402
from progeny.src import qdrant_client as pq  # noqa: E402
from progeny.src.agent_scheduler import ScheduledAgent  # noqa: E402
from progeny.src.event_accumulator import AgentBuffer, TieredMemory, TurnContext  # noqa: E402
from shared.schemas import TypedEvent  # noqa: E402

TAVERN = dict(
    location="The Bannered Mare",
    cast=[("Lydia", 0), ("Hulda", 1), ("Mikael", 1), ("Saadia", 2)],
    registrations={"Lydia": {"equipment": {"right_hand": "Steel Sword", "left_hand": "Iron Shield"}}},
    history=["The player and Lydia spent the morning in the Whiterun market."],
    anchors=["whiterun | bannered mare | tavern"],
    world=["The player walks into the Bannered Mare, Whiterun's tavern. Lydia follows them in.",
           "A fire burns in the central hearth. A bard plays near the fire."],
)

SCENARIOS = [
    ("1. \"Mikael, play us something.\"", "Mikael, play us something."),
    ("2. \"Hulda, could you sing us a song?\" (not a performer)", "Hulda, could you sing us a song?"),
    ("3. \"Lydia, wait here until I come back.\"", "Lydia, wait here until I come back."),
    ("4. \"Lydia, you can go about your own business now.\"", "Lydia, you can go about your own business now."),
    ("5. \"Everyone, follow me outside.\" (group)", "Everyone, follow me outside."),
    ("6. \"Lydia, there is a bandit by the door. Deal with him!\"", "Lydia, there is a bandit by the door. Deal with him!"),
]


class Counter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if "Dropped disallowed action" in record.getMessage():
            self.records.append(record.getMessage())


def ev(kind: str, text: str, ts: float = 100.0) -> TypedEvent:
    return TypedEvent(event_type=kind, local_ts="2026-12-17T12:00:00", game_ts=ts, raw_data=text)


async def load_kernels(ids: list[str]) -> dict:
    out = {}
    for n in ids:
        payload = await pq.read_profile(identity_kernel.agent_id_to_slug(n))
        if payload:
            out[n] = identity_kernel.parse_kernel(n, payload)
    return out


async def main() -> None:
    counter = Counter()
    logging.getLogger("progeny.src.response_expander").addHandler(counter)
    await pq.init()
    scn = TAVERN
    ids = [n for n, _ in scn["cast"]]
    kernels = await load_kernels(ids)
    print("kernels loaded for:", sorted(kernels))
    total_replies = total_attempts = 0
    stats: dict[str, list[int]] = {}
    used: dict[str, int] = {}
    for title, player_input in SCENARIOS:
        state = HarmonicState()
        buffers = {n: AgentBuffer(agent_id=n) for n in ids}
        gm = TieredMemory(compressed=list(scn["history"]), keywords=list(scn["anchors"]))
        world = [ev("location", scn["location"])] + [ev("info", t) for t in scn["world"]]
        ctx = TurnContext(player_input=player_input, agent_buffers=buffers, active_npc_ids=ids,
                          world_events=world, session_events=[], group_memory=gm)
        addressee = pf.resolve_addressee_id(player_input, ids, None)
        print("\n" + "=" * 100)
        print(title, "| addressee:", addressee or "nobody in particular")
        for name, tier in scn["cast"]:
            kernel = kernels.get(name)
            registration = scn["registrations"].get(name)
            block = affordances.for_agent(kernel, registration)  # every tier may act now
            allowed = {name: affordances.allowed_commands(kernel, registration)}
            roster = [ScheduledAgent(agent_id=name, tier=tier, ticks_since_last_action=1)]
            clause = kernel.self_clause() if kernel else None
            msgs = pf.build_prompt(ctx, roster, all_active_npc_ids=ids, harmonic_state=state,
                                   identities={name: clause} if clause else None,
                                   addressee_id=addressee, affordances={name: block} if block else None)
            before = len(counter.records)
            t0 = time.perf_counter()
            res = await llm_client.generate(msgs)
            wall = time.perf_counter() - t0
            limited = [name] if addressee and name != addressee else []
            raw = response_expander.expand_response(res.content, [name])[0]            # no whitelist, no cut
            out = response_expander.expand_response(res.content, [name], allowed=allowed, one_sentence=limited)[0]
            n_raw = len(response_expander._sentences(raw.utterance)) if raw.utterance else 0
            role = "addressee" if name == addressee else ("bystander" if addressee else "group")
            stats.setdefault(role, []).append(n_raw)
            cut = " (cut to one sentence)" if raw.utterance and out.utterance != raw.utterance else ""
            tried = [a.command + (f"({a.target})" if a.target else "") for a in raw.actions] + [a.name for a in raw.acts]
            kept = [a.command + (f"({a.target})" if a.target else "") for a in out.actions] + [a.name for a in out.acts]
            for a in out.actions:
                used[a.command] = used.get(a.command, 0) + 1
            total_replies += 1
            total_attempts += len(tried)
            offered = block["commands"] if block else "(none: tier %d)" % tier
            print(f"\n  {name} (tier {tier}, {res.generated_tokens} tokens, {wall:.1f} s, finish={res.finish_reason})")
            print(f"    offered: {offered}")
            print(f"    role:    {role}, sentences written: {n_raw}{cut}")
            print(f"    says:    {out.utterance!r}" if out.utterance else "    says:    (silent)")
            print(f"    tried:   {tried or '-'}")
            print(f"    kept:    {kept or '-'}   dropped by whitelist: {len(counter.records) - before}")
    print("\n" + "=" * 100)
    print(f"replies: {total_replies}, attempted commands (before whitelist): {total_attempts}")
    print(f"dropped log lines (each reply is expanded twice; only the whitelisted pass can drop): {len(counter.records)}")
    for line in counter.records:
        print("  ", line)
    print("commands kept, by count:", json.dumps(used, sort_keys=True))
    for role, counts in sorted(stats.items()):
        spoke = [c for c in counts if c]
        print(f"{role}: {len(counts)} replies, {len(spoke)} spoke; sentences written: {spoke}")


asyncio.run(main())
