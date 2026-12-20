#!/usr/bin/env python
"""Phase 1 check: production prompt (new wording, schema, roster-wide addressee) against Qwen3.6, one NPC per
request, replies run through the production response_expander. Compare with the 2026-12-04 baselines:
A_current 531 tokens / 11.0 s per fire, C (harness-only wording) 238 tokens / 5.5 s."""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics as st
import time
from pathlib import Path

import httpx

ns: dict = {"__name__": "prefix_reuse_ns"}
exec(compile(open("/home/ken/bench/prefix/prefix_reuse.py").read().replace("asyncio.run(main())", ""),
             "prefix_reuse.py", "exec"), ns)
Scene, pf, CAST = ns["Scene"], ns["pf"], ns["CAST"]
ns["PLAYER_LINES"][:] = ["Lydia, watch my back while I talk to the Jarl."] * 5
Scene.layout = 3

from progeny.src import response_expander as rx  # noqa: E402

# Production roster-wide addressee: patch the harness to pass it exactly as routes.py does.
_orig_build = pf.build_prompt


def _build_with_turn_addressee(ctx, roster, all_active_npc_ids=None, **kw):
    ids = all_active_npc_ids or [a.agent_id for a in roster]
    kw.setdefault("addressee_id", pf.resolve_addressee_id(ctx.player_input, ids, None))
    return _orig_build(ctx, roster, all_active_npc_ids=all_active_npc_ids, **kw)


pf.build_prompt = _build_with_turn_addressee


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    ap.add_argument("--ticks", type=int, default=4)
    a = ap.parse_args()
    sc = Scene(seed=7)
    tick_rows = [sc.next_turn("phase1") for _ in range(a.ticks)]
    recs = []
    async with httpx.AsyncClient(timeout=900) as c:
        for rows in tick_rows:
            for i, m in enumerate(rows):
                role = json.loads(m[-1]["content"].split("\n\n")[0])["agents"][0]["speaking_role"]
                body = {"messages": m, "max_tokens": 1024, "temperature": 0.6, "top_p": 0.95,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": {"type": "json_object"}}
                t0 = time.perf_counter()
                d = (await c.post(f"{a.url}/v1/chat/completions", json=body)).json()
                wall = time.perf_counter() - t0
                content = d["choices"][0]["message"]["content"]
                row = CAST[i][0]
                try:
                    ents = json.loads(content)["responses"]
                    valid = isinstance(ents, list)
                except Exception:
                    ents, valid = [], False
                r = rx.expand_response(content, [row])[0]
                avd = r.actor_value_deltas.model_dump(exclude_none=True) if r.actor_value_deltas else {}
                recs.append({
                    "row": row, "role": role, "tokens": d["usage"]["completion_tokens"], "wall": wall,
                    "finish": d["choices"][0]["finish_reason"], "valid": valid, "entries": len(ents),
                    "newlines": content.count("\n"), "extraction": r.extraction_level.value,
                    "utt": bool(r.utterance), "dials": avd, "n_dials": len(avd),
                    "acts": len(r.acts) + len(r.actions), "mem": len(r.new_memories),
                    "harm": r.updated_harmonics is not None,
                })
    print(f"\nPHASE 1 CHECK: production prompt, {len(recs)} single-NPC requests, Lydia addressed, max_tokens 1024")
    print(f"{'row':9} {'role':10} {'n':>2} {'tokens':>7} {'max':>5} {'fire s':>7} {'valid':>6} {'entries':>7} {'1line':>6} "
          f"{'speaks':>7} {'dials':>6} {'acts':>5} {'mem':>4} {'harm':>5}")
    for name, _ in CAST:
        g = [r for r in recs if r["row"] == name]
        print(f"{name:9} {g[0]['role']:10} {len(g):2d} {st.mean(r['tokens'] for r in g):7.0f} {max(r['tokens'] for r in g):5d} "
              f"{st.mean(r['wall'] for r in g):7.1f} {sum(r['valid'] for r in g):3d}/{len(g):<2d} "
              f"{st.mean(r['entries'] for r in g):7.1f} {sum(r['newlines'] == 0 for r in g):3d}/{len(g):<2d} "
              f"{sum(r['utt'] for r in g):3d}/{len(g):<3d} {sum(r['n_dials'] > 0 for r in g):3d}/{len(g):<2d} "
              f"{sum(r['acts'] > 0 for r in g):3d}/{len(g):<1d} {sum(r['mem'] > 0 for r in g):2d}/{len(g):<1d} "
              f"{sum(r['harm'] for r in g):3d}/{len(g):<1d}")
    print(f"ALL: tokens mean {st.mean(r['tokens'] for r in recs):.0f} (baseline A 531, C 238), fire mean "
          f"{st.mean(r['wall'] for r in recs):.1f} s (A 11.0, C 5.5), valid {sum(r['valid'] for r in recs)}/{len(recs)}, "
          f"truncated {sum(r['finish'] == 'length' for r in recs)}, strict extraction "
          f"{sum(r['extraction'] == 'strict' for r in recs)}/{len(recs)}")
    nonzero = [r["dials"] for r in recs if any(v for v in r["dials"].values())]
    print("example non-empty dial settings:", nonzero[:3])
    Path("/home/ken/bench/prefix/results", f"{a.label}.json").write_text(json.dumps(recs, indent=1))


asyncio.run(main())
