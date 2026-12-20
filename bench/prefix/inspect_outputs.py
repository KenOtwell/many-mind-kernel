#!/usr/bin/env python
"""Where do the output tokens go? Runs production prompts (forced addressee = Lydia), keeps the raw
content, and counts tokens per JSON field with the server's own tokenizer."""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import httpx

ns: dict = {"__name__": "prefix_reuse_ns"}
exec(compile(open("/home/ken/bench/prefix/prefix_reuse.py").read().replace("asyncio.run(main())", ""),
             "prefix_reuse.py", "exec"), ns)
Scene, pf, CAST = ns["Scene"], ns["pf"], ns["CAST"]
ns["PLAYER_LINES"][:] = ["Lydia, watch my back while I talk to the Jarl."] * 5
Scene.layout = 3
pf._resolve_addressee = lambda *a, **k: "Lydia"


async def ntok(c, url, text: str) -> int:
    r = await c.post(f"{url}/tokenize", json={"content": text, "add_special": False})
    return len(r.json()["tokens"])


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    sc = Scene(seed=7)
    ticks = [sc.next_turn("inspect") for _ in range(2)]
    store = []
    per_field: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    async with httpx.AsyncClient(timeout=900) as c:
        for t, rows in enumerate(ticks):
            for i, m in enumerate(rows):
                body = {"messages": m, "max_tokens": 2048, "temperature": 0.6, "top_p": 0.95,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": {"type": "json_object"}}
                d = (await c.post(f"{a.url}/v1/chat/completions", json=body)).json()
                content = d["choices"][0]["message"]["content"]
                n = d["usage"]["completion_tokens"]
                store.append({"tick": t, "row": CAST[i][0], "tokens": n, "finish": d["choices"][0]["finish_reason"],
                              "content": content})
                try:
                    first = json.loads(content)["responses"][0]
                except Exception:
                    print(f"t{t} {CAST[i][0]}: {n} tokens, finish={d['choices'][0]['finish_reason']}, NOT VALID JSON", flush=True)
                    continue
                brk = {k: await ntok(c, a.url, json.dumps(v)) for k, v in first.items()}
                for k, v in brk.items():
                    per_field[CAST[i][0]][k].append(v)
                print(f"t{t} {CAST[i][0]:9s}: {n:5d} tokens, finish={d['choices'][0]['finish_reason']}, "
                      f"fields(tokens)={brk}", flush=True)
    print("\nmean tokens per field, per row:")
    for row, fields in per_field.items():
        print(f"  {row:9s}", {k: round(st.mean(v)) for k, v in fields.items()})
    Path("/home/ken/bench/prefix/results", f"{a.label}.json").write_text(json.dumps(store, indent=1))
    lyd = next((s for s in store if s["row"] == "Lydia"), None)
    if lyd:
        print("\n--- Lydia output, first 1800 chars ---\n" + lyd["content"][:1800])


asyncio.run(main())
