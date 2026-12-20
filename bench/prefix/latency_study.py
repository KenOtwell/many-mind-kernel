#!/usr/bin/env python
"""Two measurements against a running llama-server (Qwen3.6), using production prompts.

Part 1 (lengths): real output length, JSON validity, utterance presence and key order, per row
  (Lydia T0 addressee, Belethor T1, Ysolda T1, Heimskr T2) under two role regimes:
    prod   - roles exactly as prompt_formatter builds them for single-NPC groups
    forced - Lydia addressee, everyone else bystander (the design intent)
Part 2 (stagger): the addressee (row 1) versus three bystanders, three launch orders:
    concurrent      - all four at t=0 (what routes.py does now)
    first_token     - bystanders launch when the addressee's first token arrives (its prefill is done)
    addressee_done  - bystanders launch when the addressee has finished (lower bound for the addressee)
  Warm ticks only (tick 1 is an unmeasured warm-up), natural stop (max 512 tokens), JSON mode on.

Run from ~/many-mind-kernel with ~/mmk-venv/bin/python.
"""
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
ns["PLAYER_LINES"][:] = ["Lydia, watch my back while I talk to the Jarl."] * 5  # Lydia is addressed every tick
Scene.layout = 3  # production split layout

MAXTOK = 512


class Roles:
    """forced=True makes Lydia the addressee for every row, so the others become bystanders."""

    def __init__(self, forced: bool) -> None:
        self.forced = forced

    def __enter__(self):
        self.orig = pf._resolve_addressee
        if self.forced:
            pf._resolve_addressee = lambda *a, **k: "Lydia"

    def __exit__(self, *exc):
        pf._resolve_addressee = self.orig


def body(msgs: list[dict], stream: bool) -> dict:
    b = {"messages": msgs, "max_tokens": MAXTOK if stream else 1024, "temperature": 0.6, "top_p": 0.95,
         "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_object"}}
    if stream:
        b["stream"] = True
        b["timings_per_token"] = True
    return b


def role_of(msgs: list[dict]) -> str:
    rest = json.loads(msgs[-1]["content"].split("\n\n")[0])
    return rest["agents"][0].get("speaking_role", "?")


async def lengths(c: httpx.AsyncClient, url: str, ticks: int, reps: int) -> list[dict]:
    recs = []
    for regime, forced in (("prod", False), ("forced", True)):
        for rep in range(reps):
            with Roles(forced):
                sc = Scene(seed=7 + rep)
                tick_rows = [sc.next_turn(f"len-{regime}-{rep}") for _ in range(ticks)]
            for rows in tick_rows:
                for i, m in enumerate(rows):
                    r = await c.post(f"{url}/v1/chat/completions", json=body(m, False))
                    d = r.json()
                    content = d["choices"][0]["message"]["content"]
                    first = None
                    try:
                        obj = json.loads(content)
                        resp = obj.get("responses")
                        first = resp[0] if isinstance(resp, list) and resp else None
                        valid = first is not None
                    except Exception:
                        valid = False
                    keys = list(first.keys()) if isinstance(first, dict) else []
                    recs.append({
                        "regime": regime, "row": CAST[i][0], "tier": CAST[i][1], "role": role_of(m),
                        "tokens": d["usage"]["completion_tokens"], "finish": d["choices"][0]["finish_reason"],
                        "valid": valid, "keys": keys,
                        "utterance_chars": len((first or {}).get("utterance") or "") if isinstance(first, dict) else 0,
                        "n_actions": len((first or {}).get("actions") or []) if isinstance(first, dict) else 0,
                        "utterance_first": bool(keys) and keys[:2].count("utterance") > 0 and keys.index("utterance") <= 1
                        if "utterance" in keys else False,
                    })
    return recs


def print_lengths(recs: list[dict]) -> None:
    print("\nPART 1: real output length (completion tokens), JSON mode, natural stop, max 1024")
    print(f"{'regime':7} {'row':9} {'tier':4} {'role':15} {'n':>3} {'tok mean':>8} {'min':>5} {'max':>5} "
          f"{'valid':>6} {'speaks':>7} {'utt first':>9} {'actions':>7} {'trunc':>5}")
    for regime in ("prod", "forced"):
        for name, tier in CAST:
            g = [r for r in recs if r["regime"] == regime and r["row"] == name]
            toks = [r["tokens"] for r in g]
            roles = sorted({r["role"] for r in g})
            print(f"{regime:7} {name:9} T{tier:<3} {','.join(roles):15} {len(g):3d} {st.mean(toks):8.0f} {min(toks):5d} "
                  f"{max(toks):5d} {sum(r['valid'] for r in g):3d}/{len(g):<2d} "
                  f"{sum(r['utterance_chars'] > 0 for r in g):3d}/{len(g):<3d} "
                  f"{sum(r['utterance_first'] for r in g):4d}/{len(g):<4d} "
                  f"{st.mean(r['n_actions'] for r in g):7.1f} {sum(r['finish'] == 'length' for r in g):5d}")
    ex = next((r for r in recs if r["row"] == "Lydia" and r["valid"]), None)
    if ex:
        print("example key order (Lydia):", ex["keys"])


async def stream_call(c, url, msgs, t0, first_evt=None, done_evt=None) -> dict:
    launch = time.perf_counter() - t0
    first = None
    tm: dict = {}
    async with c.stream("POST", f"{url}/v1/chat/completions", json=body(msgs, True)) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[6:])
            if ev.get("timings"):
                tm = ev["timings"]
            ch = ev.get("choices") or []
            if ch and ch[0].get("delta", {}).get("content") and first is None:
                first = time.perf_counter() - t0
                if first_evt:
                    first_evt.set()
    done = time.perf_counter() - t0
    if first_evt:
        first_evt.set()
    if done_evt:
        done_evt.set()
    return {"launch": launch, "first": first, "done": done, "tokens": tm.get("predicted_n"),
            "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n")}


async def run_turn(c, url, variant: str, rows: list[list[dict]]) -> list[dict]:
    t0 = time.perf_counter()
    gate, done = asyncio.Event(), asyncio.Event()
    lead = asyncio.create_task(stream_call(c, url, rows[0], t0, first_evt=gate, done_evt=done))

    async def follower(m):
        if variant == "first_token":
            await gate.wait()
        elif variant == "addressee_done":
            await done.wait()
        return await stream_call(c, url, m, t0)

    fol = [asyncio.create_task(follower(m)) for m in rows[1:]]
    return [await lead] + [await f for f in fol]


async def stagger(c, url, ticks: int, reps: int) -> list[dict]:
    recs = []
    variants = ["concurrent", "first_token", "addressee_done"]
    for rep in range(reps):
        for v in variants:
            with Roles(True):
                sc = Scene(seed=21 + rep)
                tick_rows = [sc.next_turn(f"stg-{v}-{rep}") for _ in range(ticks + 1)]
            await run_turn(c, url, "concurrent", tick_rows[0])  # warm-up tick, not measured
            for k, rows in enumerate(tick_rows[1:]):
                res = await run_turn(c, url, v, rows)
                recs.append({"variant": v, "rep": rep, "tick": k + 2, "rows": res})
                print(f"  {v:15s} rep{rep} t{k + 2}: addressee first={res[0]['first']:.1f}s done={res[0]['done']:.1f}s | "
                      f"bystanders first={[round(r['first'], 1) for r in res[1:]]} done={[round(r['done'], 1) for r in res[1:]]} | "
                      f"tokens={[r['tokens'] for r in res]}", flush=True)
    return recs


def print_stagger(recs: list[dict]) -> None:
    print("\nPART 2: addressee-first launch order (warm ticks; times from the start of the turn)")
    print(f"{'variant':15} {'n':>3} {'addr 1st tok':>12} {'addr done':>10} {'byst 1st tok':>13} {'byst done (mean)':>17} "
          f"{'all done':>9}")
    for v in ("concurrent", "first_token", "addressee_done"):
        g = [r for r in recs if r["variant"] == v]
        a_first = st.mean(r["rows"][0]["first"] for r in g)
        a_done = st.mean(r["rows"][0]["done"] for r in g)
        b_first = st.mean(x["first"] for r in g for x in r["rows"][1:])
        b_done = st.mean(x["done"] for r in g for x in r["rows"][1:])
        allv = st.mean(max(x["done"] for x in r["rows"]) for r in g)
        print(f"{v:15} {len(g):3d} {a_first:11.1f}s {a_done:9.1f}s {b_first:12.1f}s {b_done:16.1f}s {allv:8.1f}s")
    print("addressee tokens (mean):", round(st.mean(r["rows"][0]["tokens"] for r in recs)),
          " bystander tokens (mean):", round(st.mean(x["tokens"] for r in recs for x in r["rows"][1:])))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    ap.add_argument("--part", default="both", choices=["lengths", "stagger", "both"])
    ap.add_argument("--ticks", type=int, default=3)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    out = Path("/home/ken/bench/prefix/results")
    results: dict = {}
    async with httpx.AsyncClient(timeout=900) as c:
        if a.part in ("lengths", "both"):
            results["lengths"] = await lengths(c, a.url, a.ticks, a.reps)
            print_lengths(results["lengths"])
        if a.part in ("stagger", "both"):
            print("\nrunning stagger variants...", flush=True)
            results["stagger"] = await stagger(c, a.url, a.ticks, a.reps)
            print_stagger(results["stagger"])
    (out / f"{a.label}.json").write_text(json.dumps(results, indent=1))


asyncio.run(main())
