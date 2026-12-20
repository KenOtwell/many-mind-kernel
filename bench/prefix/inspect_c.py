#!/usr/bin/env python
"""Raw Lydia (T0 addressee) outputs under variant C (agents-only + minified), with per-field token counts."""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics as st

import httpx

ns: dict = {"__name__": "queue_checks_ns"}
exec(compile(open("/home/ken/bench/prefix/queue_checks.py").read().replace("asyncio.run(main())", ""),
             "queue_checks.py", "exec"), ns)
Scene, CAST, ADD_C, body = ns["Scene"], ns["CAST"], ns["ADD_C"], ns["body"]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    sc = Scene(seed=7)
    ticks = [sc.next_turn("inspect-c") for _ in range(4)]
    per: dict[str, list[int]] = {}
    totals, newlines, samples = [], [], []
    async with httpx.AsyncClient(timeout=600) as c:
        for rows in ticks:
            msgs = [dict(x) for x in rows[0]]  # Lydia
            msgs[0]["content"] += ADD_C
            d = (await c.post(f"{a.url}/v1/chat/completions", json=body(msgs))).json()
            content = d["choices"][0]["message"]["content"]
            totals.append(d["usage"]["completion_tokens"]); newlines.append(content.count("\n"))
            samples.append(content)
            try:
                first = json.loads(content)["responses"][0]
            except Exception:
                print("invalid JSON,", d["usage"]["completion_tokens"], "tokens"); continue
            for k, v in first.items():
                n = len((await c.post(f"{a.url}/tokenize", json={"content": json.dumps(v, separators=(',', ':')),
                                                                "add_special": False})).json()["tokens"])
                per.setdefault(k, []).append(n)
    print("Lydia, variant C: completion tokens per call:", totals, " newlines in output:", newlines)
    print("compact tokens per field (mean):", {k: round(st.mean(v)) for k, v in per.items()})
    print("sum of compact fields (mean):", round(sum(st.mean(v) for v in per.values())),
          "vs completion tokens (mean):", round(st.mean(totals)))
    print("\n--- sample output ---\n" + samples[0][:2500])


asyncio.run(main())
