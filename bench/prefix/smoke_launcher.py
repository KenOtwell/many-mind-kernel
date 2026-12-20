#!/usr/bin/env python
"""Launcher smoke test. The server must have been started with launch-progeny.sh's flags (including
--chat-template-kwargs '{"enable_thinking":false}'). This calls the PRODUCTION llm_client (which sends no
template kwargs) with the qwen36-35b-a3b profile and a production prompt, then the production extractor."""
from __future__ import annotations

import asyncio
import os
import sys
import time

os.environ["LLM_PROFILE"] = "qwen36-35b-a3b"
os.environ["LLM_HOST"] = "127.0.0.1"
os.environ["LLM_PORT"] = "8090"
sys.path.insert(0, "/home/ken/many-mind-kernel")

ns: dict = {"__name__": "prefix_reuse_ns"}
exec(compile(open("/home/ken/bench/prefix/prefix_reuse.py").read().replace("asyncio.run(main())", ""),
             "prefix_reuse.py", "exec"), ns)
Scene, pf = ns["Scene"], ns["pf"]
ns["PLAYER_LINES"][:] = ["Lydia, watch my back while I talk to the Jarl."] * 5
Scene.layout = 3

from progeny.src import llm_client, response_expander  # noqa: E402
from shared.config import settings  # noqa: E402


async def main() -> None:
    print("profile:", settings.model.name, "| strict_alternation:", settings.model.strict_alternation,
          "| max_tokens:", llm_client._config.max_tokens)
    rows = Scene(seed=7).next_turn("smoke")
    present = ["Lydia", "Belethor", "Ysolda", "Heimskr"]
    for i, name in enumerate(present):
        t0 = time.perf_counter()
        res = await llm_client.generate(rows[i])
        wall = time.perf_counter() - t0
        out = response_expander.expand_response(res.content, [name])[0]
        thinking = "<think>" in res.content.lower()
        print(f"{name:9s} {res.generated_tokens:4d} tokens {wall:5.1f} s finish={res.finish_reason or '?'} "
              f"thinking_text={thinking} strict={out.extraction_level.value} utterance={bool(out.utterance)} "
              f"dials={bool(out.actor_value_deltas)} logprobs={bool(res.token_logprobs)} cached={res.cache_tokens}")
    print("sample utterance (Lydia):", response_expander.expand_response(
        (await llm_client.generate(rows[0])).content, ["Lydia"])[0].utterance)


asyncio.run(main())
