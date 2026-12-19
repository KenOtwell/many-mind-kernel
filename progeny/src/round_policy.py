"""Who answers a player's turn, and how many (queue Phase 2, step B; Ken's rule, 2026-12-18).

ONE policy replaces the old tier cadence filter ("Tier 2 every 4th turn, Tier 3 every 16th"):

  - the addressee always fires first;
  - then the others by PRIORITY, highest first, until the round holds ROUND_SIZE NPCs in all (the addressee
    included; with nobody in particular addressed the best ROUND_SIZE fire);
  - everyone not chosen stays eligible. Nobody is excluded and nobody is dropped: their priority simply keeps
    growing with the time they have been silent, so a quiet, distant NPC reaches the front sooner or later.

The cap limits how many START per round, not who may ever speak. (Idle-time rounds reuse the same score and
take the next few; that is a later step.)

Priority, for an NPC that is not the addressee:

    priority = proximity * (BASE + salience + staleness + WAKE_WEIGHT * has_wake) + TASK_BONUS * has_task

  proximity  1 / (1 + distance / PROXIMITY_SCALE), 0.5 at PROXIMITY_SCALE game units. The distance is the scene
             poll's (Falcon's `mmk_scene`); without it, the game's "far away" flag stands in (FAR_AWAY_PROXIMITY
             when flagged), and with neither every NPC gets the same neutral value, so distance does not choose.
  salience   (curvature + |snap|) / SALIENCE_SATURATION, at most 1: how much this NPC's emotional state is
             moving (the harmonic buffers already compute both).
  staleness  seconds since the NPC last fired / STALENESS_SECONDS. It is NOT capped: that is what keeps a far,
             quiet NPC from being starved. An NPC that has never fired starts at NEVER_FIRED_STALENESS, so a
             newcomer gets an early turn (its recognition and introduction machinery runs on its first one).
  task       an NPC on a task (a collaborator) gets a flat bonus: it may be mid-errand.
  wake       an NPC with a wake pending (progeny/src/wakes.py) has something to react to: it adds WAKE_WEIGHT inside the
             bracket, like salience, so distance still counts. A wake makes an NPC eligible; this score and the cap
             still decide who actually fires.

Combat gets no override. An NPC in a fight shows up through its salience (curvature and snap) like anything
else (Ken, 2026-12-18: combat is information, not control).

Every constant is an estimate to tune against the real game; the environment variables below exist for that.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Optional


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


# NPCs fired per player round, the addressee included (0 or less: no cap).
ROUND_SIZE = _env_int("MMK_ROUND_SIZE", 3)
# Game units at which proximity is 0.5. About 4 m (a unit is about 1.43 cm); the June 9 listener was at
# 84 to 332 units while talking.
PROXIMITY_SCALE = _env_float("MMK_PROXIMITY_SCALE", 300.0)
# Seconds of silence that add 1.0 to the score.
STALENESS_SECONDS = _env_float("MMK_STALENESS_SECONDS", 60.0)

BASE = 0.25                    # so proximity alone orders NPCs that are otherwise equal
SALIENCE_SATURATION = 0.5      # curvature + |snap| at which salience reaches 1 (the crisis threshold)
TASK_BONUS = 0.5
# A pending wake (progeny/src/wakes.py) counts like fully saturated salience, so it is scaled by proximity too: a far NPC
# with a wake does not jump ahead of a near one that is otherwise as ready.
WAKE_WEIGHT = _env_float("MMK_WAKE_WEIGHT", 1.0)
UNKNOWN_PROXIMITY = 0.5        # no distance and no flag: everyone alike
FAR_AWAY_PROXIMITY = 0.15      # the game says "(far away)"
NEVER_FIRED_STALENESS = 1.0


@dataclass(frozen=True)
class NpcSignal:
    """What the policy knows about one NPC when it ranks them."""
    agent_id: str
    distance: Optional[float] = None   # game units from the player (scene poll), None if unknown
    far_away: Optional[bool] = None    # the game's "(far away)" flag, None if never listed
    curvature: float = 0.0
    snap: float = 0.0
    staleness: float = 0.0             # silence in units of STALENESS_SECONDS (see FireLog.staleness)
    has_task: bool = False
    has_wake: bool = False             # a wake is pending for it: it has something to react to


def proximity(distance: Optional[float], far_away: Optional[bool]) -> float:
    """1.0 at the player's side, falling toward 0; a neutral value when nothing is known."""
    if distance is not None and distance >= 0:
        return 1.0 / (1.0 + distance / PROXIMITY_SCALE)
    if far_away:
        return FAR_AWAY_PROXIMITY
    return UNKNOWN_PROXIMITY


def salience(curvature: float, snap: float) -> float:
    return min(1.0, (abs(curvature) + abs(snap)) / SALIENCE_SATURATION)


def priority(signal: NpcSignal) -> float:
    """The score one NPC is ranked by (see the module docstring)."""
    weight = (BASE + salience(signal.curvature, signal.snap) + max(0.0, signal.staleness)
              + (WAKE_WEIGHT if signal.has_wake else 0.0))
    score = proximity(signal.distance, signal.far_away) * weight
    return score + (TASK_BONUS if signal.has_task else 0.0)


def rank(signals: list[NpcSignal]) -> list[NpcSignal]:
    """Highest priority first. Ties keep the order given (the roster order), so the result is deterministic."""
    return sorted(signals, key=lambda s: -priority(s))


def choose(signals: list[NpcSignal], addressee: Optional[str], size: Optional[int] = None) -> list[str]:
    """The NPCs that fire this round, in firing order: the addressee first, then the best of the rest.

    `size` counts the addressee (default: ROUND_SIZE, read when called). size <= 0 means no cap (everyone fires,
    ranked). An addressee who is not among the signals is ignored, and nobody in particular addressed (None)
    leaves all the places to the ranking.
    """
    if size is None:
        size = ROUND_SIZE
    known = {s.agent_id for s in signals}
    chosen: list[str] = [addressee] if addressee is not None and addressee in known else []
    for signal in rank([s for s in signals if s.agent_id not in chosen]):
        if size > 0 and len(chosen) >= size:
            break
        chosen.append(signal.agent_id)
    return chosen


class FireLog:
    """When each NPC last fired, for staleness. In memory only: a restart starts everyone fresh."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._last: dict[str, float] = {}

    def mark(self, agent_id: str) -> None:
        self._last[agent_id] = self._clock()

    def since(self, agent_id: str) -> Optional[float]:
        """Seconds since the NPC last fired, or None if it has not in this session."""
        last = self._last.get(agent_id)
        return None if last is None else max(0.0, self._clock() - last)

    def staleness(self, agent_id: str) -> float:
        """Silence in units of STALENESS_SECONDS; NEVER_FIRED_STALENESS for an NPC that has not fired."""
        last = self._last.get(agent_id)
        if last is None:
            return NEVER_FIRED_STALENESS
        return max(0.0, self._clock() - last) / STALENESS_SECONDS if STALENESS_SECONDS > 0 else 0.0

    def reset(self) -> None:
        """A new session: nobody has fired in it."""
        self._last.clear()
