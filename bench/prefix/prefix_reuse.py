#!/usr/bin/env python
"""Prefix-reuse test for llama-server with MMK-shaped prompts.

Prompts are built by the real progeny.src.prompt_formatter (system prompt with lore,
group_context stable+fresh, per-NPC agent blocks), one single-NPC dispatch group per
row, i.e. the "N shared-prefix rows" case. Each scenario reads llama-server's own
timings (prompt_n = tokens actually prefilled, cache_n = tokens reused).

Usage: prefix_reuse.py --url http://127.0.0.1:8090 --label NAME [--ticks 3] [--max-tokens 32]
Run from the many-mind-kernel checkout with ~/mmk-venv/bin/python.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, "/home/ken/many-mind-kernel")
from mindcore.harmonic_buffer import HarmonicState  # noqa: E402
from progeny.src import prompt_formatter as pf  # noqa: E402
from progeny.src.agent_scheduler import ScheduledAgent  # noqa: E402
from progeny.src.event_accumulator import AgentBuffer, TieredMemory, TurnContext  # noqa: E402
from shared.constants import EMOTIONAL_DIM  # noqa: E402
from shared.schemas import TypedEvent  # noqa: E402

CAST = [("Lydia", 0), ("Belethor", 1), ("Ysolda", 1), ("Heimskr", 2)]
PLAYER_LINES = [
    "What do you think about this ambush?",
    "Belethor, is that sword for sale?",
    "Ysolda, have you heard anything about the dragon?",
    "Does anyone here know the way to Dragonsreach?",
    "Lydia, watch my back while I talk to the Jarl.",
]
NPC_LINES = [
    "Keep your voice down, there are guards about.",
    "A fine blade, but it will cost you dearly.",
    "They say the dragon was seen over the Western Watchtower.",
    "The Jarl does not like to be kept waiting.",
    "I have sworn to carry your burdens, and I will.",
    "Talos guide you, traveler.",
    "Mind the cart, friend.",
    "By the Nine, did you hear that roar?",
]
COMPRESSED = [f"Earlier in Whiterun: summary beat {i} of the market conversation and its mood." for i in range(10)]
KEYWORDS = [f"anchor{i}|whiterun|market|dragon|jarl" for i in range(10)]


def _vec(rng: random.Random) -> list[float]:
    return [round(rng.uniform(-0.4, 0.8), 3) for _ in range(EMOTIONAL_DIM)]


class Scene:
    """Evolving Whiterun scene. tick(n) returns the per-row message lists for that turn."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.state = HarmonicState()
        for name, _ in CAST:
            self.state.update(name, _vec(self.rng))
        self.group = TieredMemory(compressed=list(COMPRESSED), keywords=list(KEYWORDS))
        self.buffers = {n: AgentBuffer(agent_id=n) for n, _ in CAST}
        for n, _ in CAST:
            b = self.buffers[n]
            b.memory = TieredMemory(
                verbatim=[{"role": "assistant" if i % 2 else "user", "content": NPC_LINES[(i + len(n)) % 8],
                           "felt_at_speaking": _vec(self.rng)} for i in range(6)],
                compressed=list(COMPRESSED), keywords=list(KEYWORDS))
        self.t = 0

    layout = 1  # 1 = system + one user message (current Progeny); 3 = system + stable + rest; 4 = system + stable + fresh gc + agents

    def next_turn(self, nonce: str, compress: bool = False) -> list[list[dict]]:
        self.t += 1
        r = self.rng
        for n, _ in CAST:
            self.state.update(n, _vec(r))
        self.group.verbatim.append({"role": CAST[self.t % 4][0], "content": NPC_LINES[self.t % 8]})
        self.group.verbatim = self.group.verbatim[-8:]
        if compress:  # shifts the stable layer (shared_history), as a compression event would
            self.group.compressed = self.group.compressed[1:] + [f"Compressed beat at tick {self.t}."]
        for n, _ in CAST:
            b = self.buffers[n]
            b.events = [TypedEvent(event_type="info", local_ts="ts", game_ts=float(self.t * 10 + i),
                                   raw_data=f"{n} noticed event {self.t}.{i}: " + NPC_LINES[(self.t + i) % 8])
                        for i in range(10)]
            b.memory.verbatim = (b.memory.verbatim + [{"role": "user", "content": PLAYER_LINES[self.t % 5],
                                                       "felt_at_receiving": _vec(r)}])[-8:]
        ctx = TurnContext(
            player_input=PLAYER_LINES[self.t % 5],
            agent_buffers={n: AgentBuffer(agent_id=n, events=list(self.buffers[n].events),
                                          memory=self.buffers[n].memory) for n, _ in CAST},
            active_npc_ids=[n for n, _ in CAST],
            world_events=[TypedEvent(event_type="location", local_ts="ts", game_ts=1.0, raw_data="Whiterun Market"),
                          TypedEvent(event_type="info", local_ts="ts", game_ts=float(self.t),
                                     raw_data=f"A cart rattles past at tick {self.t}.")],
            session_events=[], group_memory=self.group)
        present = [n for n, _ in CAST]
        deltas = {n: self.state.get_delta(n) for n in present}
        stable = pf.build_shared_prefix(ctx, present, None, 0.0)
        rows = []
        for n, tier in CAST:
            roster = [ScheduledAgent(agent_id=n, tier=tier, ticks_since_last_action=self.t)]
            if self.layout in (1, 3):  # production code path; 1 = merged (old), 3 = split (new)
                msgs = pf.build_prompt(ctx, roster, all_active_npc_ids=present, harmonic_state=self.state,
                                       emotional_deltas=deltas, stable_prefix=stable,
                                       split_stable=(self.layout == 3))
            else:
                payload = pf._build_data_payload(ctx, roster, present, self.state, deltas, None, None, None, None,
                                                 skip_stable=True)
                if self.layout == 3:
                    rest = json.dumps(payload, indent=None) + "\n\n" + pf.INSTRUCTION_PROMPT
                    tail = [{"role": "user", "content": stable}, {"role": "user", "content": rest}]
                else:
                    gc = json.dumps({"group_context": payload.pop("group_context")}, indent=None)
                    rest = json.dumps(payload, indent=None) + "\n\n" + pf.INSTRUCTION_PROMPT
                    tail = [{"role": "user", "content": stable}, {"role": "user", "content": gc},
                            {"role": "user", "content": rest}]
                msgs = [{"role": "system", "content": pf.SYSTEM_PROMPT}] + tail
            msgs[0] = {"role": "system", "content": f"[session {nonce}]\n" + msgs[0]["content"]}
            rows.append(msgs)
        return rows


async def call(client: httpx.AsyncClient, url: str, msgs: list[dict], max_tokens: int,
               stop_after_first: asyncio.Event | None = None) -> dict:
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter()
    if stop_after_first is None:
        r = await client.post(f"{url}/v1/chat/completions", json=body)
        r.raise_for_status()
        d = r.json()
        tm = d.get("timings", {})
        return {"wall": time.perf_counter() - t0, "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
                "prompt_ms": tm.get("prompt_ms"), "pred_n": tm.get("predicted_n"), "pred_ms": tm.get("predicted_ms"),
                "t_end": time.perf_counter()}
    # streaming variant: signal as soon as the first token arrives (prefill finished)
    body["stream"] = True
    body["timings_per_token"] = True
    last_tm: dict = {}
    async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[6:])
            if ev.get("timings"):
                last_tm = ev["timings"]
            ch = ev.get("choices") or []
            if ch and (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content")):
                stop_after_first.set()
    stop_after_first.set()
    return {"wall": time.perf_counter() - t0, "prompt_n": last_tm.get("prompt_n"), "cache_n": last_tm.get("cache_n"),
            "prompt_ms": last_tm.get("prompt_ms"), "pred_n": last_tm.get("predicted_n"),
            "pred_ms": last_tm.get("predicted_ms"), "t_end": time.perf_counter()}


async def prime(client: httpx.AsyncClient, url: str, rows: list[list[dict]]) -> dict:
    """Prefill only the prefix shared by every row (system + group_context), no decode to speak of.

    The cut is made a few characters before the "agents" key so BPE merges across the boundary
    cannot make the primer's last token differ from the rows' tokens.
    """
    rendered = []
    for m in rows:
        r = await client.post(f"{url}/apply-template", json={"messages": m, "chat_template_kwargs": {"enable_thinking": False}})
        r.raise_for_status()
        rendered.append(r.json()["prompt"])
    cut = min(p.index('"agents"') for p in rendered) - 12
    common = rendered[0][:cut]
    assert all(p.startswith(common) for p in rendered), "rows do not share the cut prefix"
    t0 = time.perf_counter()
    r = await client.post(f"{url}/completion", json={"prompt": common, "n_predict": 1, "cache_prompt": True,
                                                    "temperature": 0.0})
    r.raise_for_status()
    tm = r.json().get("timings", {})
    return {"wall": time.perf_counter() - t0, "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
            "prompt_ms": tm.get("prompt_ms"), "pred_n": tm.get("predicted_n"), "pred_ms": tm.get("predicted_ms")}


def fmt(tag: str, rows: list[dict], total_wall: float | None = None) -> None:
    for i, r in enumerate(rows):
        tot = (r["prompt_n"] or 0) + (r["cache_n"] or 0)
        pct = 100.0 * (r["cache_n"] or 0) / tot if tot else 0.0
        print(f"  {tag:<22} row{i + 1}: prompt_total={tot:5d} reused={r['cache_n']:5d} ({pct:5.1f}%) "
              f"prefilled={r['prompt_n']:5d} prefill_ms={r['prompt_ms']:8.0f} wall={r['wall']:6.2f}s", flush=True)
    if total_wall is not None:
        pre = sum(r["prompt_n"] or 0 for r in rows)
        print(f"  {tag:<22} ALL: tokens_prefilled={pre} turn_wall={total_wall:.2f}s", flush=True)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    ap.add_argument("--ticks", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--out", default="/home/ken/bench/prefix/results")
    ap.add_argument("--scenarios", default="seq,conc,stagger,compress,primed")
    ap.add_argument("--layout", type=int, default=1, choices=[1, 3, 4])
    a = ap.parse_args()
    Scene.layout = a.layout
    want = set(a.scenarios.split(","))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    results: dict = {"label": a.label, "scenarios": {}}

    async with httpx.AsyncClient(timeout=600) as c:
        async def seq(tag: str, rowsets: list[list[list[dict]]]) -> None:
            for k, rows in enumerate(rowsets):
                t0 = time.perf_counter()
                out = [await call(c, a.url, m, a.max_tokens) for m in rows]
                fmt(f"{tag} t{k + 1}", out, time.perf_counter() - t0)
                results["scenarios"][f"{tag}_t{k + 1}"] = out

        async def conc(tag: str, rowsets: list[list[list[dict]]]) -> None:
            for k, rows in enumerate(rowsets):
                t0 = time.perf_counter()
                out = await asyncio.gather(*[call(c, a.url, m, a.max_tokens) for m in rows])
                wall = time.perf_counter() - t0
                fmt(f"{tag} t{k + 1}", list(out), wall)
                results["scenarios"][f"{tag}_t{k + 1}"] = list(out)

        async def stagger(tag: str, rowsets: list[list[list[dict]]]) -> None:
            for k, rows in enumerate(rowsets):
                t0 = time.perf_counter()
                first = asyncio.Event()
                lead = asyncio.create_task(call(c, a.url, rows[0], a.max_tokens, stop_after_first=first))
                await first.wait()
                rest = await asyncio.gather(*[call(c, a.url, m, a.max_tokens) for m in rows[1:]])
                out = [await lead] + list(rest)
                wall = time.perf_counter() - t0
                fmt(f"{tag} t{k + 1}", out, wall)
                results["scenarios"][f"{tag}_t{k + 1}"] = out

        async def primed(tag: str, rowsets: list[list[list[dict]]]) -> None:
            for k, rows in enumerate(rowsets):
                t0 = time.perf_counter()
                p = await prime(c, a.url, rows)
                t_prime = time.perf_counter() - t0
                out = await asyncio.gather(*[call(c, a.url, m, a.max_tokens) for m in rows])
                wall = time.perf_counter() - t0
                print(f"  {tag} t{k + 1}  PRIMER: prefilled={p['prompt_n']} reused={p['cache_n']} wall={t_prime:.2f}s", flush=True)
                fmt(f"{tag} t{k + 1}", list(out), wall)
                results["scenarios"][f"{tag}_t{k + 1}"] = [p] + list(out)

        def fresh(nonce: str, compress_tick: int | None = None) -> list[list[list[dict]]]:
            sc = Scene()
            return [sc.next_turn(nonce, compress=(compress_tick == t + 1)) for t in range(a.ticks)]

        print(f"== {a.label} ==", flush=True)
        if "analyze" in want:
            sc = Scene()
            ticks = [sc.next_turn("an") for _ in range(3)]
            toks = []
            for rows in ticks:
                tt = []
                for m in rows:
                    r = await c.post(f"{a.url}/apply-template", json={"messages": m, "chat_template_kwargs": {"enable_thinking": False}})
                    r2 = await c.post(f"{a.url}/tokenize", json={"content": r.json()["prompt"], "add_special": False, "parse_special": True})
                    tt.append(r2.json()["tokens"])
                toks.append(tt)

            def lcp(x: list[int], y: list[int]) -> int:
                n = 0
                for u, v in zip(x, y):
                    if u != v:
                        break
                    n += 1
                return n
            print("token-level LCP (what a perfect prefix cache could reuse):", flush=True)
            print("  prompt lengths t1:", [len(t) for t in toks[0]], flush=True)
            print("  same tick, row1 vs rowN:", [lcp(toks[0][0], toks[0][i]) for i in range(1, 4)], flush=True)
            print("  same tick, row2 vs row3, row3 vs row4:", lcp(toks[0][1], toks[0][2]), lcp(toks[0][2], toks[0][3]), flush=True)
            print("  next tick, same row (t1 vs t2):", [lcp(toks[0][i], toks[1][i]) for i in range(4)], flush=True)
            print("  next tick, any row of t1 vs row1 of t2:", [lcp(toks[0][i], toks[1][0]) for i in range(4)], flush=True)
        if "seq" in want:
            print("S1 sequential rows (one slot warm, rows differ only in agent block):", flush=True)
            await seq("S1 sequential", fresh("s1"))
        if "conc" in want:
            print("S2 concurrent rows, cold start then next ticks:", flush=True)
            await conc("S2 concurrent", fresh("s2"))
        if "stagger" in want:
            print("S3 staggered (row1 first token, then rows 2-4 concurrently):", flush=True)
            await stagger("S3 stagger", fresh("s3"))
        if "compress" in want:
            print("S4 staggered with a stable-layer change at tick 2 (compression event):", flush=True)
            await stagger("S4 stagger+compress", fresh("s4", compress_tick=2))
        if "primed" in want:
            print("S5 primed fan-out (prefill shared prefix once, then rows 1-4 concurrently):", flush=True)
            await primed("S5 primed", fresh("s5"))

    Path(a.out, f"{a.label}.json").write_text(json.dumps(results, indent=1))


asyncio.run(main())
