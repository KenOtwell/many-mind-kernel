"""Reading a memory point's payload, whichever writer produced it.

Two writers feed `skyrim_npc_memories`, and they name the same two things differently:

  progeny/src/memory_writer.py      `content`   and `game_ts`
  mindcore.qdrant_wrapper.ingest    `text`      and `session_ts`   (what the RAW pass, NPC utterances and the
                                                                    player-line memories go through)

Retrieval used to read only the first pair, so every point written through the wrapper came back with an EMPTY
text and no time (measured 2026-12-18 on payloads of both shapes). Reading both on the READ side also repairs the
points already stored. progeny/src/valence.py already treated `content` and `text` as the same thing.
"""
from __future__ import annotations

from typing import Any, Mapping


def point_text(payload: Mapping[str, Any] | None) -> str:
    """The memory's words: `content` (MemoryWriter), else `text` (the enrichment wrapper), else \"\"."""
    payload = payload or {}
    return payload.get("content") or payload.get("text") or ""


def point_time(payload: Mapping[str, Any] | None) -> float:
    """The memory's game time: `game_ts`, else `session_ts`, else 0. A real 0.0 is kept, not skipped."""
    payload = payload or {}
    for key in ("game_ts", "session_ts"):
        value = payload.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 0.0
