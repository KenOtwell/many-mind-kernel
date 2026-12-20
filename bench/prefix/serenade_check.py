#!/usr/bin/env python
"""The player accepts Mikael's offer ("ok", then an explicit request). Production prompt/client/extractor;
prints what each NPC says, the RAW actions the model emitted (before the extractor strips commands outside
COMMAND_VOCABULARY) and what survives."""
from __future__ import annotations

import asyncio
import json
import time

ns: dict = {"__name__": "show_replies_ns"}
exec(compile(open("/home/ken/bench/prefix/show_replies.py").read().replace("asyncio.run(main())", ""),
             "show_replies.py", "exec"), ns)
pf, pq = ns["pf"], ns["pq"]
llm_client, response_expander = ns["llm_client"], ns["response_expander"]
ScheduledAgent, TAVERN = ns["ScheduledAgent"], ns["TAVERN"]
build_context, load_identities, decode_dials = ns["build_context"], ns["load_identities"], ns["decode_dials"]

MIKAEL_OFFER = ("Ah, the Dragonborn graces us with their presence! Or perhaps it is just a traveler seeking warmth "
                "from the chill of the wilds. I am Mikael, and I shall serenade you with tales of heroes bold and "
                "ladies fair. Sit, stay, and let the music soothe your soul.")


async def run(player_input: str, identities: dict) -> None:
    ctx, state = build_context(TAVERN, player_input)
    ids = [n for n, _ in TAVERN["cast"]]
    # What the NPCs have already seen: Mikael's offer is in the shared timeline and in his own history.
    ctx.group_memory.verbatim.append({"role": "Mikael", "content": MIKAEL_OFFER})
    ctx.agent_buffers["Mikael"].memory.verbatim.append({"role": "assistant", "content": MIKAEL_OFFER})
    addressee = pf.resolve_addressee_id(player_input, ids, None)
    print("\n" + "=" * 100)
    print(f'PLAYER: "{player_input}"   (addressee resolved: {addressee or "nobody in particular"})')
    for name, tier in TAVERN["cast"]:
        roster = [ScheduledAgent(agent_id=name, tier=tier, ticks_since_last_action=1)]
        msgs = pf.build_prompt(ctx, roster, all_active_npc_ids=ids, harmonic_state=state,
                               identities={name: identities[name]} if name in identities else None,
                               addressee_id=addressee)
        t0 = time.perf_counter()
        res = await llm_client.generate(msgs)
        wall = time.perf_counter() - t0
        out = response_expander.expand_response(res.content, [name])[0]
        try:
            entry = json.loads(res.content)["responses"][0]
            raw_actions = entry.get("actions", entry.get("acts", []))
        except Exception:  # noqa: BLE001
            raw_actions = "(unparseable)"
        kept = [a.command + (f"({a.target})" if a.target else "") for a in out.actions] + [a.name for a in out.acts]
        print(f"\n  {name} ({res.generated_tokens} tokens, {wall:.1f} s):")
        print(f"    says:         {out.utterance!r}" if out.utterance else "    says:         (silent)")
        print(f"    raw actions:  {json.dumps(raw_actions)}")
        print(f"    kept by extractor: {kept or '-'}")
        print(f"    dials:        {decode_dials(out.actor_value_deltas)}")


async def main() -> None:
    await pq.init()
    identities = await load_identities(["Lydia", "Hulda", "Mikael", "Saadia"])
    await run("ok", identities)
    await run("Yes, please play me a song.", identities)


asyncio.run(main())
