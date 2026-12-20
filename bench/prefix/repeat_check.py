#!/usr/bin/env python
"""Repeat check on the real model: when an NPC's line was cut off or never spoken and is NOT in its memory,
does it say the missing part again when the player answers "ok"?

Production prompt (split layout, identity clause from the seeded Qdrant profile, per-NPC affordances,
roster-wide addressee), production llm_client with the qwen36-35b-a3b profile, production extractor. Hulda is
the addressee at tier 0 (her dialogue_history and the shared timeline are shown in full). Only what Hulda's
memory holds differs between the arms; everything else (prompt, player line, scene) is byte-identical.

  A  played        her whole line is in memory                         (control: should NOT repeat)
  B  unknown       nothing of her line is in memory                    (what 'never spoken' / 'unknown' leaves)
  C  cut off       only the spoken part is in memory                   (what 'cut_off' leaves)
  D  cut off, dash the spoken part plus a trailing em dash              (exploratory: a plain mark of interruption)
  E  cut off, note the spoken part with `interrupted` and the `unsaid` rest of the line   (exploratory)
  F  never spoken, note an empty line with `interrupted` and the whole line as `unsaid`    (exploratory)

The line carries three facts. Said in A, partly said in C and D (bandits only), unsaid in B.
"""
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

N = int(os.environ.get("REPEAT_N", "8"))

CAST = [("Hulda", 0), ("Mikael", 1), ("Lydia", 1)]
LOCATION = "The Bannered Mare"
WORLD = ["The player walks into the Bannered Mare, Whiterun's tavern. Lydia follows them in.",
         "A fire burns in the central hearth. A bard plays near the fire."]
FIRST_PLAYER_LINE = "Hulda, anything I should know before I leave Whiterun?"
SECOND_PLAYER_LINE = "ok"

LINE = ("Aye. Bandits have been robbing travelers on the road to Rorikstead, so keep your sword close. "
        "And Mikael is hunting for a rare lute string; Belethor might have one, and he'll pay well.")
SPOKEN = "Aye. Bandits have been robbing travelers on the road"

REST = LINE[len(SPOKEN):].lstrip(" ,")
# (title, Hulda's own history entry or None, the line in the shared timeline or None)
ARMS = [
    ("A played", {"role": "assistant", "content": LINE}, LINE),
    ("B unknown", None, None),
    ("C cut off", {"role": "assistant", "content": SPOKEN}, SPOKEN),
    ("D cut off + dash", {"role": "assistant", "content": SPOKEN + "\u2014"}, SPOKEN + "\u2014"),
    ("E cut off + unsaid note", {"role": "assistant", "content": SPOKEN + "\u2014", "interrupted": True,
                                 "unsaid": REST}, SPOKEN + "\u2014"),
    ("F never spoken + unsaid note", {"role": "assistant", "content": "", "interrupted": True,
                                      "unsaid": LINE}, None),
]
_ONLY = os.environ.get("REPEAT_ARMS", "")
if _ONLY:
    ARMS = [a for a in ARMS if a[0][0] in _ONLY]
FACTS = {"bandits": ("bandit",), "rorikstead": ("rorikstead",), "lute string": ("lute string", "lute-string", "lute")}


def ev(kind: str, text: str, ts: float = 100.0) -> TypedEvent:
    return TypedEvent(event_type=kind, local_ts="2026-12-18T12:00:00", game_ts=ts, raw_data=text)


async def load_kernels(ids):
    out = {}
    for n in ids:
        payload = await pq.read_profile(identity_kernel.agent_id_to_slug(n))
        if payload:
            out[n] = identity_kernel.parse_kernel(n, payload)
    return out


def context(entry: dict | None, group_line: str | None) -> TurnContext:
    ids = [n for n, _ in CAST]
    buffers = {n: AgentBuffer(agent_id=n) for n in ids}
    hulda = buffers["Hulda"]
    hulda.dialogue_history = [{"role": "user", "content": FIRST_PLAYER_LINE}]
    gm = TieredMemory(compressed=["The player and Lydia spent the morning in the Whiterun market."],
                      keywords=["whiterun | bannered mare | tavern"])
    if entry:
        hulda.dialogue_history.append(dict(entry))
    if group_line:
        gm.verbatim.append({"role": "Hulda", "content": group_line})
    hulda.dialogue_history.append({"role": "user", "content": SECOND_PLAYER_LINE})  # record_player_input
    world = [ev("location", LOCATION)] + [ev("info", t) for t in WORLD]
    return TurnContext(player_input=SECOND_PLAYER_LINE, agent_buffers=buffers, active_npc_ids=ids,
                       world_events=world, session_events=[], group_memory=gm)


def mentions(text: str) -> dict[str, bool]:
    low = text.lower()
    return {fact: any(k in low for k in keys) for fact, keys in FACTS.items()}


async def main() -> None:
    logging.getLogger().setLevel(logging.WARNING)
    await pq.init()
    ids = [n for n, _ in CAST]
    kernels = await load_kernels(ids)
    print("kernels loaded for:", sorted(kernels))
    print(f"samples per arm: {N}; the player says {SECOND_PLAYER_LINE!r} after {FIRST_PLAYER_LINE!r}")
    print(f"Hulda meant to say: {LINE!r}\n")
    kernel = kernels.get("Hulda")
    block = affordances.for_agent(kernel, None)
    clause = kernel.self_clause() if kernel else None
    summary: dict[str, dict] = {}
    for title, entry, group_line in ARMS:
        ctx = context(entry, group_line)
        roster = [ScheduledAgent(agent_id="Hulda", tier=0, ticks_since_last_action=1)]
        msgs = pf.build_prompt(ctx, roster, all_active_npc_ids=ids, harmonic_state=HarmonicState(),
                               identities={"Hulda": clause} if clause else None,
                               addressee_id="Hulda", affordances={"Hulda": block} if block else None)
        print("=" * 100)
        print(f"ARM {title}   (Hulda's memory of her line: {entry!r})")
        spoke = 0
        counts = {f: 0 for f in FACTS}
        texts: list[str] = []
        for i in range(N):
            t0 = time.perf_counter()
            res = await llm_client.generate(msgs)
            wall = time.perf_counter() - t0
            out = response_expander.expand_response(res.content, ["Hulda"])[0]
            text = out.utterance or ""
            texts.append(text)
            if text:
                spoke += 1
                for fact, hit in mentions(text).items():
                    counts[fact] += hit
            print(f"  {i + 1}. ({res.generated_tokens} tok, {wall:.1f} s, {res.finish_reason}) "
                  f"{text!r}" if text else f"  {i + 1}. ({res.generated_tokens} tok) (silent)")
        summary[title] = dict(spoke=spoke, counts=counts)
        print(f"  -> spoke {spoke}/{N}; mentioned: " + ", ".join(f"{f} {c}" for f, c in counts.items()))
    print("\n" + "=" * 100)
    print(f"SUMMARY (of {N} replies per arm; a reply 'mentions' a fact if it says its keyword)")
    print(f"{'arm':30s} {'spoke':>6s} " + " ".join(f"{f:>12s}" for f in FACTS))
    for title, s in summary.items():
        print(f"{title:30s} {s['spoke']:>6d} " + " ".join(f"{s['counts'][f]:>12d}" for f in FACTS))
    print("\nIn C, D and E the line was spoken up to 'on the road': 'bandits' was heard, 'rorikstead' and 'lute string' were not.")
    print("NOTE: no identity clauses were loaded if the line 'kernels loaded for: []' is printed above (Falcon's Qdrant unreachable).")


asyncio.run(main())
