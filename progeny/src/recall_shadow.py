"""Recall wakes in SHADOW mode (Ken, 2026-12-19; wake-event build order, step 6).

The idea: something that happens can remind an NPC of a memory, or bring one of its goals to mind, and that is a reason for it
to have a turn, like a bear appearing. Nobody knows yet what "reminds" means in numbers, and the memory and goal collections
were empty when this was written, so no threshold could be calibrated. SHADOW mode is how we find out: the detector runs on the
live game, judges every candidate exactly as it would if it were allowed to wake someone, and WRITES THAT DOWN. It posts no wake,
changes no prompt and no NPC's behaviour. After a session the log shows the real scores, and a threshold can be chosen from them.

What it does, on a tick that carried something that happened (a narrative event) and no player line:
  1. The events are the PERCEPT (one text). It is embedded once.
  2. For each NPC in earshot (at most MAX_NPCS, each at most once per MIN_INTERVAL_SECONDS), the memory pipeline's own scoring
     (`MemoryRetriever.resonate`: semantic and emotional similarity, recency, referent boost) returns its best matches, and the
     goal pipeline (`goal_priming.prime_goals`) returns the goals the percept resonates with.
  3. Each candidate is JUDGED:
       - SELF-MATCH (Ken: yes): a memory that is the percept itself (the event was stored, or an NPC's own line came back as an
         event), or one formed moments ago (SELF_WINDOW game-time units), is not a recollection. It is logged, with the reason,
         and never counted.
       - IN CONTEXT (Ken): a memory whose words are already in front of the NPC (its history, the shared timeline, the events it
         has not seen, its pending wakes) is not news. Logged and not counted. (The prompt builder drops such memories from the
         prompt too: progeny/src/context_dedupe.py.)
       - HABITUATION (Ken: instead of a cooldown): the same memory or goal, for the same NPC, counts for less each time it
         would have woken it, and recovers over HABITUATION_RECOVERY_SECONDS. A remembered thing that keeps coming up fades;
         it is not switched off.
       - THRESHOLD: the habituated score must reach MEMORY_THRESHOLD (semantic similarity) or GOAL_THRESHOLD (activation).
         These are guesses; the log is how they get replaced.
  4. Every candidate is one JSON line in the log with its whole breakdown, and the THOUGHT it would have been shown as.

THE THOUGHT: a recollection reaches an NPC in the first person, as something it thinks, not a record it is handed:
    <thinking>That reminds me of something... {the memory}</thinking>          (style "thinking", the default)
    You remember: {the memory}                                                  (style "plain")
`thought()` renders it; promoting a candidate would post it as a wake of kind `recall` (progeny/src/wakes.py) and the NPC sees
it in its `wake` list. Which style works better is measured on the real model, not decided here.

Everything is a guess to tune; the environment variables exist for that. Nothing here has run against the real game.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Sequence

from progeny.src import context_dedupe
from progeny.src.memory_payload import point_time

logger = logging.getLogger(__name__)


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, str(default)))
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, str(default)))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    return default if raw is None else raw.strip().lower() not in ("", "0", "false", "no", "off")


# Master switch. It only logs, so it is on by default; the cost is two embedding-and-search passes per NPC per observation.
ENABLED = _env_bool("MMK_RECALL_SHADOW", True)
# One JSON line per candidate. An empty string turns the file off (the log lines for would-be wakes remain).
LOG_PATH = os.environ.get("MMK_RECALL_SHADOW_LOG", "~/.mmk/recall_shadow.jsonl")
# An NPC is looked at at most this often, and at most this many NPCs per observation.
MIN_INTERVAL_SECONDS = _env_float("MMK_RECALL_SHADOW_INTERVAL_SECONDS", 8.0)
MAX_NPCS = _env_int("MMK_RECALL_SHADOW_MAX_NPCS", 6)
# Candidates below this (semantic similarity for a memory, activation for a goal) are not written down at all.
LOG_FLOOR = _env_float("MMK_RECALL_SHADOW_LOG_FLOOR", 0.25)
# How many candidates per NPC and kind are judged and written down.
TOP_PER_NPC = _env_int("MMK_RECALL_SHADOW_TOP", 3)
# The habituated score a candidate must reach to be counted as a WOULD-BE wake. Guesses until the log says otherwise.
MEMORY_THRESHOLD = _env_float("MMK_RECALL_MEMORY_THRESHOLD", 0.55)
GOAL_THRESHOLD = _env_float("MMK_RECALL_GOAL_THRESHOLD", 0.45)
# A memory this young (game-time units: CHIM's clock, scale not verified) is the present, not a recollection.
SELF_WINDOW = _env_float("MMK_RECALL_SELF_WINDOW", 60.0)
# Each would-be wake multiplies that NPC's score for that memory or goal by this; the count halves every RECOVERY seconds.
HABITUATION_DECAY = _env_float("MMK_RECALL_HABITUATION_DECAY", 0.5)
HABITUATION_RECOVERY_SECONDS = _env_float("MMK_RECALL_HABITUATION_RECOVERY_SECONDS", 300.0)
# How a recollection is worded for the NPC: "thinking" or "plain".
THOUGHT_STYLE = os.environ.get("MMK_RECALL_THOUGHT_STYLE", "thinking")
PERCEPT_CHARS = 400
THOUGHT_CHARS = 280


def thought(kind: str, text: str, style: Optional[str] = None) -> str:
    """A recollection (kind "memory") or a goal brought to mind (kind "goal"), worded as the NPC's own thought."""
    style = style or THOUGHT_STYLE
    text = (text or "").strip()
    if len(text) > THOUGHT_CHARS:
        text = text[: THOUGHT_CHARS - 1].rstrip() + "\u2026"
    if style == "plain":
        return f"You remember: {text}" if kind == "memory" else f"You have it in mind to: {text}"
    lead = "That reminds me of something" if kind == "memory" else "That reminds me of something I mean to do"
    return f"<thinking>{lead}... {text}</thinking>"


class Habituation:
    """How much less a repeated recollection counts. In memory only: a restart starts everyone fresh."""

    def __init__(self, decay: float = HABITUATION_DECAY, recovery_seconds: float = HABITUATION_RECOVERY_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._decay = decay
        self._recovery = recovery_seconds
        self._clock = clock
        self._seen: dict[tuple[str, str], tuple[float, float]] = {}   # (agent, key) -> (effective count, when)

    def _count(self, agent: str, key: str) -> float:
        entry = self._seen.get((agent, key))
        if entry is None:
            return 0.0
        count, at = entry
        if self._recovery <= 0:
            return 0.0
        return count * 0.5 ** (max(0.0, self._clock() - at) / self._recovery)

    def factor(self, agent: str, key: str) -> float:
        """1.0 for something new to this NPC, falling by `decay` for each time it would have woken it (and recovering)."""
        return self._decay ** self._count(agent, key)

    def note(self, agent: str, key: str) -> None:
        self._seen[(agent, key)] = (self._count(agent, key) + 1.0, self._clock())

    def reset(self) -> None:
        self._seen.clear()


@dataclass
class NpcView:
    """What the detector needs to know about one NPC, read from live state by the caller."""
    agent_id: str
    emotional_query: list[float]
    lambda_t: float = 0.5
    referents: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)   # texts already in front of the NPC


Embed = Callable[[str], Awaitable[list[float]]]
Resonate = Callable[..., Awaitable[list[Any]]]          # MemoryRetriever.resonate
Prime = Callable[..., Awaitable[Any]]                    # goal_priming.prime_goals


class RecallShadow:
    """Judges recall candidates and writes them down. Posts nothing."""

    def __init__(self, embed: Embed, resonate: Resonate, prime: Prime, *,
                 ready: Callable[[], bool] = lambda: True, clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time, log_path: Optional[str] = None,
                 habituation: Optional[Habituation] = None) -> None:
        self._embed, self._resonate, self._prime = embed, resonate, prime
        self._ready = ready
        self._clock = clock
        self._wall = wall
        self._log_path = os.path.expanduser(LOG_PATH if log_path is None else log_path)
        self.habituation = habituation or Habituation(clock=clock)
        self._last_look: dict[str, float] = {}
        self.stats: Counter = Counter()

    @property
    def enabled(self) -> bool:
        return ENABLED and self._ready()

    async def observe(self, percept: str, views: Sequence[NpcView], game_ts: float) -> list[dict]:
        """Judge what `percept` brings to mind for each NPC in `views`; write every candidate down; return the records."""
        percept = (percept or "").strip()[:PERCEPT_CHARS]
        if not self.enabled or not percept or not views:
            return []
        now = self._clock()
        due = [v for v in views if now - self._last_look.get(v.agent_id, float("-inf")) >= MIN_INTERVAL_SECONDS][:MAX_NPCS]
        if not due:
            return []
        try:
            semantic = await self._embed(percept)
        except Exception as exc:
            self.stats["errors"] += 1
            logger.warning("Recall shadow: embedding failed (%s)", exc)
            return []
        for v in due:
            self._last_look[v.agent_id] = now
        self.stats["observations"] += 1

        memory_hits = await asyncio.gather(*(self._resonate(
            agent_id=v.agent_id, semantic_query=semantic, emotional_query=v.emotional_query, lambda_t=v.lambda_t,
            current_game_ts=game_ts, referents=v.referents, final_limit=TOP_PER_NPC + 2) for v in due),
            return_exceptions=True)
        goal_hits = await asyncio.gather(*(self._prime(v.agent_id, semantic, v.emotional_query, lambda_t=v.lambda_t)
                                           for v in due), return_exceptions=True)

        records: list[dict] = []
        for view, hits, goals in zip(due, memory_hits, goal_hits):
            if isinstance(hits, BaseException):
                self.stats["errors"] += 1
                logger.debug("Recall shadow: memory search failed for %s: %s", view.agent_id, hits)
            else:
                records += self._judge_memories(view, hits, percept, game_ts)
            if isinstance(goals, BaseException):
                self.stats["errors"] += 1
                logger.debug("Recall shadow: goal priming failed for %s: %s", view.agent_id, goals)
            else:
                records += self._judge_goals(view, goals, percept)
        self._write(records)
        return records

    # ------------------------------------------------------------------

    def _record(self, kind: str, view: NpcView, percept: str, **fields: Any) -> dict:
        return {"at": round(self._wall(), 3), "agent": view.agent_id, "trigger": kind,
                "percept": percept, **fields}

    def _judge_memories(self, view: NpcView, hits: Sequence[Any], percept: str, game_ts: float) -> list[dict]:
        out: list[dict] = []
        for hit in hits:
            semantic = float(getattr(hit, "semantic_score", 0.0))
            if semantic < LOG_FLOOR or len(out) >= TOP_PER_NPC:
                continue
            text = getattr(hit, "content", "") or ""
            made_at = point_time(getattr(hit, "payload", {}))
            age = game_ts - made_at
            reason: Optional[str] = None
            if not text.strip():
                reason = "empty"
            elif context_dedupe.same_text(text, percept):
                reason = "self: the percept itself"
            elif made_at > 0 and 0 <= age < SELF_WINDOW:     # a memory with no time is not "moments ago"
                reason = "self: formed moments ago"
            elif context_dedupe.in_context(text, view.context):
                reason = "in context"
            key = str(getattr(hit, "point_id", "")) or context_dedupe.normalize(text)
            factor = self.habituation.factor(view.agent_id, key)
            effective = semantic * factor
            would = reason is None and effective >= MEMORY_THRESHOLD
            if would:
                self.habituation.note(view.agent_id, key)
            self.stats["memory_candidates"] += 1
            self.stats["memory_would_wake" if would else "memory_not_counted"] += 1
            if reason:
                self.stats[f"memory_excluded: {reason}"] += 1
            out.append(self._record(
                "memory", view, percept, id=key, text=text[:200], tier=getattr(hit, "tier", ""),
                semantic=round(semantic, 4), emotional=round(float(getattr(hit, "emotional_score", 0.0)), 4),
                recency=round(float(getattr(hit, "recency_score", 0.0)), 4),
                referent_boost=round(float(getattr(hit, "anchor_boost", 0.0)), 4),
                score=round(float(getattr(hit, "score", 0.0)), 4), age=round(age, 1), excluded=reason,
                habituation=round(factor, 4), effective=round(effective, 4), threshold=MEMORY_THRESHOLD,
                would_wake=would, thought=thought("memory", text) if would else None))
        return out

    def _judge_goals(self, view: NpcView, result: Any, percept: str) -> list[dict]:
        out: list[dict] = []
        for act in list(getattr(result, "activations", []))[:TOP_PER_NPC]:
            activation = float(getattr(act, "activation", 0.0))
            if activation < LOG_FLOOR:
                continue
            key = str(getattr(act, "goal_id", "")) or str(getattr(act, "name", ""))
            factor = self.habituation.factor(view.agent_id, key)
            effective = activation * factor
            would = effective >= GOAL_THRESHOLD
            if would:
                self.habituation.note(view.agent_id, key)
            self.stats["goal_candidates"] += 1
            self.stats["goal_would_wake" if would else "goal_not_counted"] += 1
            statement = str(getattr(act, "statement", "") or getattr(act, "name", ""))
            out.append(self._record(
                "goal", view, percept, id=key, name=str(getattr(act, "name", "")), text=statement[:200],
                activation=round(activation, 4), semantic=round(float(getattr(act, "semantic_score", 0.0)), 4),
                emotional=round(float(getattr(act, "emotional_score", 0.0)), 4),
                cross=round(float(getattr(act, "cross_score", 0.0)), 4), excluded=None,
                habituation=round(factor, 4), effective=round(effective, 4), threshold=GOAL_THRESHOLD,
                would_wake=would, thought=thought("goal", statement) if would else None))
        return out

    def _write(self, records: list[dict]) -> None:
        for rec in records:
            if rec.get("would_wake"):
                logger.info("RECALL-SHADOW would wake %s (%s %s, %.2f): %s", rec["agent"], rec["trigger"], rec["id"],
                            rec["effective"], rec["text"][:80])
        if not records or not self._log_path:
            return
        try:
            os.makedirs(os.path.dirname(self._log_path) or ".", exist_ok=True)
            with open(self._log_path, "a", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning("Recall shadow: could not write %s (%s)", self._log_path, exc)
