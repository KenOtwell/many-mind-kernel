"""Game-clock tracking for Progeny.

Every memory point is stamped with the *game* clock (CHIM ``gamets``), and every
retrieval measures age against it. Wall time must never be mixed in: the two
scales differ by orders of magnitude (the game clock runs ~2,300 units per real
second at the default timescale, while wall seconds are ~1.8e9), so a point
stamped with ``time.time()`` looks ~1.7e9 units "newer" than everything else.

``GameClock`` follows the most recent timed event in arrival order. It
deliberately does NOT keep a running maximum: loading an older save moves the
game clock backwards, and the "now" used for stamping and recency must follow it
down so the loaded timeline stays self-consistent.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any


class GameClock:
    """Latest game-clock reading observed on inbound events."""

    def __init__(self) -> None:
        self._now: float = 0.0

    def observe(self, events: Iterable[Any]) -> float:
        """Advance (or rewind) to the last timed event in ``events``.

        Events whose ``game_ts`` is missing, non-numeric or <= 0 carry no clock
        reading and are ignored. Returns the clock value after observing.
        """
        for event in events:
            ts = getattr(event, "game_ts", None)
            if isinstance(ts, (int, float)) and not isinstance(ts, bool) and ts > 0:
                self._now = float(ts)
        return self._now

    def now(self) -> float:
        """Current game-clock reading; 0.0 until a timed event has been seen."""
        return self._now

    def reset(self) -> None:
        """Forget the clock (new session / test isolation)."""
        self._now = 0.0
