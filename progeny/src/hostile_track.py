"""How fast is a hostile closing on the player? (Ken, 2026-12-24; scene poller v2 `scene.hostiles`.)

Falcon sends only the LATEST scene poll, so Progeny keeps a few positions per hostile. Pure: no I/O, the caller gives the time.

What is measured: the NEAREST hostile of a name, sampled once per poll (the same poll is stamped on several ticks; `age_ms` says when it
was taken, so a repeat is not a new sample). Closing speed = how much nearer to the player's CURRENT position the creature's own movement
has brought it, per second, over the samples held (a few seconds to MMK_CLOSING_WINDOW_SECONDS), in game units per second. The player's
own movement is left out on purpose: a player running at a mudcrab that stands still is not a mudcrab coming at the player (the first
version measured the distance and called exactly that "closing in fast"). It is reported only when the creature came nearer at every step
(a little noise allowed), so one that wanders, or two of one name swapping places, is not "closing".
Known limits: two hostiles of one name are one track (the count changing starts the track again), and the direction is toward the player,
not toward any NPC. A unit is about 1.43 cm (from memory, unverified): a walking player is roughly 175 units per second, running about 385.
"""
from __future__ import annotations

import math
import os
from collections import deque
from typing import Optional

from shared.schemas import SceneSnapshot


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, str(default)))
    except ValueError:
        return default


# Samples older than this (seconds, scene clock) are dropped.
WINDOW_SECONDS = _env_float("MMK_CLOSING_WINDOW_SECONDS", 20.0)
# A speed is not reported from samples spanning less than this: two polls a moment apart say nothing.
MIN_SPAN_SECONDS = 4.0
# A step may grow by this many units (noise) and the track still counts as approaching.
NOISE_UNITS = 25.0
# A scene poll older than this (ms, as of the tick) is not used for hostiles: positions go stale in seconds.
MAX_SCENE_AGE_MS = int(_env_float("MMK_HOSTILE_SCENE_MAX_AGE_MS", 20000.0))
# `closing` at or above this (game units per second) is "closing fast": about a walking pace.
CLOSING_UNITS_PER_SECOND = _env_float("MMK_WAKE_CLOSING_UNITS_PER_SECOND", 200.0)
# Hostiles farther than this (game units) do not get the closing wake; 3000 is the poller's radius.
CLOSING_MAX_DISTANCE = _env_float("MMK_WAKE_CLOSING_MAX_DISTANCE", 3000.0)

# About 1.43 cm per game unit (unverified): for wording distances to the NPCs, never for logic.
METRES_PER_UNIT = 0.0143


def approx_metres(units: float) -> int:
    return max(1, round(units * METRES_PER_UNIT))


def key_of(name: str) -> str:
    """The poller gives `wolf` where `infonpc` says `Wolf`: names are matched without case."""
    return " ".join(str(name).casefold().split())


class HostileTracker:
    def __init__(self) -> None:
        # key -> deque of (time, creature position, how many of the name), and the player's latest position
        self._samples: dict[str, deque] = {}
        self._player: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        self._samples.clear()

    def observe(self, scene: Optional[SceneSnapshot], now: float) -> None:
        """Take one sample per hostile name from a scene poll. No scene, or a stale one, changes nothing."""
        if scene is None or scene.age_ms > MAX_SCENE_AGE_MS:
            return
        taken = now - scene.age_ms / 1000.0
        self._player = (float(scene.player.x), float(scene.player.y), float(scene.player.z))
        groups: dict[str, list] = {}
        for hostile in scene.hostiles:
            groups.setdefault(key_of(hostile.name), []).append(hostile)
        for key in list(self._samples):
            if key not in groups:
                del self._samples[key]          # out of the poll: it is gone, or too far; a return starts a new track
        for key, distances in groups.items():
            track = self._samples.setdefault(key, deque(maxlen=12))
            if track and track[-1][2] != len(distances):
                track.clear()                    # another of the name appeared or left: the nearest may be a different one
            if track and taken <= track[-1][0] + 0.5:
                continue                         # the same poll again
            nearest = min(distances, key=lambda h: h.distance)
            track.append((taken, (float(nearest.x), float(nearest.y), float(nearest.z)), len(distances)))
            while track and track[-1][0] - track[0][0] > WINDOW_SECONDS:
                track.popleft()

    def closing_speed(self, name_or_key: str) -> Optional[float]:
        """Units per second toward the player (negative = receding), or None when there is not enough to say."""
        track = self._samples.get(key_of(name_or_key))
        if not track or len(track) < 2:
            return None
        first, last = track[0], track[-1]
        span = last[0] - first[0]
        if span < MIN_SPAN_SECONDS:
            return None
        # How far each place the creature was at is from where the player is NOW: only its own movement changes this.
        away = [math.dist(sample[1], self._player) for sample in track]
        if any(b > a + NOISE_UNITS for a, b in zip(away, away[1:])):
            return None                          # it did not keep coming: not an approach
        return (away[0] - away[-1]) / span
