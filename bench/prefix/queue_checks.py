#!/usr/bin/env python
"""Two checks for the one-NPC-at-a-time queue design (Qwen3.6, production prompts, forced addressee = Lydia).

abort: does cancelling an in-flight background generation free the GPU at once?
  R0 addressee alone | X background running, not aborted | Y background aborted, then addressee fires
fire: per-NPC fire time and output shape for three prompt variants (system-prompt additions are applied
  here only; nothing in the repo changes):
  A_current | B_agents_only | C_agents_only_minified
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics as st
import sys
import time
from pathlib import Path

import httpx

ns: dict = {"__name__": "prefix_reuse_ns"}
exec(compile(open("/home/ken/bench/prefix/prefix_reuse.py").read().replace("asyncio.run(main())", ""),
             "prefix_reuse.py", "exec"), ns)
Scene, pf, CAST = ns["Scene"], ns["pf"], ns["CAST"]
ns["PLAYER_LINES"][:] = ["Lydia, watch my back while I talk to the Jarl."] * 5
Scene.layout = 3
pf._resolve_addressee = lambda *a, **k: "Lydia"  # Lydia addressee, others bystanders

from progeny.src import response_expander as rx  # noqa: E402

ADD_B = ("\n\nANSWER ONLY FOR THE AGENTS LISTED IN agents[]. present_npcs and group_display describe who is in the "
         "scene; they are context, not additional agents. Return exactly one entry per element of agents[], "
         "identified by that element's agent_id.")
ADD_C = ADD_B + ("\nOutput minified JSON on a single line: no newlines, no indentation, no space after ':' or ','.")


def body(msgs, stream=False, max_tokens=1024):
    b = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
         "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_object"}}
    if stream:
        b["stream"] = True
    return b


async def stream_call(c, url, msgs, first_evt=None, max_tokens=1024):
    t0 = time.perf_counter()
    first = None
    async with c.stream("POST", f"{url}/v1/chat/completions", json=body(msgs, True, max_tokens)) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[6:])
            ch = ev.get("choices") or []
            if ch and ch[0].get("delta", {}).get("content") and first is None:
                first = time.perf_counter() - t0
                if first_evt:
                    first_evt.set()
    return {"first": first, "done": time.perf_counter() - t0}


async def busy_slots(c, url) -> int:
    r = await c.get(f"{url}/slots")
    return sum(1 for s in r.json() if s.get("is_processing"))


async def abort_check(c, url, trials=3):
    sc = Scene(seed=11)
    ticks = [sc.next_turn("abort") for _ in range(1 + 3 * trials)]
    lyd, bel = 0, 1
    # warm both NPCs' slots
    for i in (lyd, bel):
        await c.post(f"{url}/v1/chat/completions", json=body(ticks[0][i], False, 8))
    res = {"R0": [], "X": [], "Y": [], "idle_after_abort": []}
    k = 1
    for mode in ("R0", "X", "Y"):
        for _ in range(trials):
            rows = ticks[k]; k += 1
            bg_task = bg_first = None
            if mode != "R0":
                bg_first = asyncio.Event()
                bg_task = asyncio.create_task(stream_call(c, url, rows[bel], bg_first, 1024))
                await bg_first.wait()
                await asyncio.sleep(1.0)  # let the background decode for a second
            if mode == "Y":
                t_abort = time.perf_counter()
                bg_task.cancel()
                try:
                    await bg_task
                except (asyncio.CancelledError, Exception):
                    pass
                while await busy_slots(c, url) > 0:
                    await asyncio.sleep(0.05)
                res["idle_after_abort"].append(time.perf_counter() - t_abort)
            addr = await stream_call(c, url, rows[lyd], None, 512)
            res[mode].append(addr)
            if mode == "X":
                await bg_task  # let the background finish so it cannot leak into the next trial
            while await busy_slots(c, url) > 0:
                await asyncio.sleep(0.1)
    print("\nCHECK 1: does aborting a background generation free the GPU? (addressee = Lydia, max 512 tokens)")
    for mode, label in (("R0", "addressee alone"), ("X", "background running, not aborted"),
                        ("Y", "background aborted, then addressee")):
        f = [r["first"] for r in res[mode]]; d = [r["done"] for r in res[mode]]
        print(f"  {label:36s} first token {st.mean(f):4.1f}s (range {min(f):.1f}-{max(f):.1f})  "
              f"done {st.mean(d):5.1f}s (range {min(d):.1f}-{max(d):.1f})")
    ia = res["idle_after_abort"]
    print(f"  slots idle {st.mean(ia) * 1000:.0f} ms after the client disconnected (range {min(ia) * 1000:.0f}-{max(ia) * 1000:.0f} ms)")
    return res


async def fire_check(c, url, ticks=4):
    recs = []
    for vname, add in (("A_current", ""), ("B_agents_only", ADD_B), ("C_agents_only_minified", ADD_C)):
        sc = Scene(seed=7)
        tick_rows = [sc.next_turn(f"fire-{vname}") for _ in range(ticks)]
        for rows in tick_rows:
            for i, m in enumerate(rows):
                msgs = [dict(x) for x in m]
                msgs[0]["content"] += add
                t0 = time.perf_counter()
                d = (await c.post(f"{url}/v1/chat/completions", json=body(msgs))).json()
                wall = time.perf_counter() - t0
                content = d["choices"][0]["message"]["content"]
                row = CAST[i][0]
                try:
                    ents = json.loads(content)["responses"]
                    valid = isinstance(ents, list)
                except Exception:
                    ents, valid = [], False
                out = rx.expand_response(content, [row])
                recs.append({
                    "variant": vname, "row": row, "tokens": d["usage"]["completion_tokens"], "wall": wall,
                    "finish": d["choices"][0]["finish_reason"], "valid": valid, "entries": len(ents),
                    "found": any(isinstance(e, dict) and e.get("agent_id") == row for e in ents),
                    "uses_name": any(isinstance(e, dict) and "name" in e and "agent_id" not in e for e in ents),
                    "utterance": bool(out and out[0].utterance), "newlines": content.count("\n"),
                })
    print("\nCHECK 2: per-NPC fire (one NPC per request, warm slots), Lydia addressee, others bystanders")
    print(f"{'variant':24} {'n':>3} {'tokens':>7} {'max':>5} {'fire s':>7} {'max s':>6} {'valid':>6} {'entries':>8} "
          f"{'found':>6} {'name-key':>8} {'Lydia says':>10} {'bystand says':>12}")
    for v in ("A_current", "B_agents_only", "C_agents_only_minified"):
        g = [r for r in recs if r["variant"] == v]
        ly = [r for r in g if r["row"] == "Lydia"]; by = [r for r in g if r["row"] != "Lydia"]
        print(f"{v:24} {len(g):3d} {st.mean(r['tokens'] for r in g):7.0f} {max(r['tokens'] for r in g):5d} "
              f"{st.mean(r['wall'] for r in g):7.1f} {max(r['wall'] for r in g):6.1f} "
              f"{sum(r['valid'] for r in g):3d}/{len(g):<2d} {st.mean(r['entries'] for r in g):8.1f} "
              f"{sum(r['found'] for r in g):3d}/{len(g):<2d} {sum(r['uses_name'] for r in g):8d} "
              f"{sum(r['utterance'] for r in ly):4d}/{len(ly):<5d} {sum(r['utterance'] for r in by):5d}/{len(by):<6d}")
    print("\nper-row mean tokens by variant:")
    for v in ("A_current", "B_agents_only", "C_agents_only_minified"):
        print(f"  {v:24}", {n: round(st.mean(r['tokens'] for r in recs if r['variant'] == v and r['row'] == n)) for n, _ in CAST})
    ex = next((r for r in recs if r["variant"] == "C_agents_only_minified"), None)
    return recs


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    ap.add_argument("--part", default="both", choices=["abort", "fire", "both"])
    a = ap.parse_args()
    out = {}
    async with httpx.AsyncClient(timeout=900) as c:
        if a.part in ("abort", "both"):
            out["abort"] = await abort_check(c, a.url)
        if a.part in ("fire", "both"):
            out["fire"] = await fire_check(c, a.url)
    Path("/home/ken/bench/prefix/results", f"{a.label}.json").write_text(json.dumps(out, indent=1, default=str))


asyncio.run(main())
