"""Progeny's own spoken lines: intended when generated, settled by Falcon, remembered only as spoken.

Ken's rule (2026-12-18): when an NPC's line is interrupted, or its fate is unknown, risk the NPC saying
it again rather than risk it never being said. So an NPC does not remember a line as said until Falcon
reports what became of it (`settlement` frame: played, cut_off, never_spoken):

  played        the whole line is remembered.
  cut_off       only the part that was spoken (`spoken_text`) is remembered, and the speaker alone keeps a
                private note of what it had still to say (`OwnLine.unsaid`). Nobody else sees it.
  never_spoken  nothing is remembered.
  unknown       nothing is remembered. No settlement arrived: the link dropped, the session reset, or the
                next turn came and Falcon had still said nothing.

"Remembered" means the speaker's dialogue history, the shared timeline, the Qdrant memory and the
introduction hearsay. The NPC's emotional state still follows what it MEANT to say; that is its own
interior, not something the room heard.

This module is pure bookkeeping: no I/O and no Qdrant. progeny/api/routes.py registers lines when a turn is
generated, feeds in Falcon's settlements, and commits the ones that are final, in the order they were said,
under the pipeline lock (so the state they touch is never changed from two places at once).

When Falcon is not reporting (no WebSocket, or an old Falcon that never announces the floor) nothing here is
used and lines are remembered the moment they are generated, as before: there is no one to settle them.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional
from uuid import UUID

from shared.schemas import LineSettlement

logger = logging.getLogger(__name__)

# About 14 characters a second is a normal speaking pace; the same figure Falcon's ledger uses.
DEFAULT_CHARS_PER_SECOND = 14.0
# A line still unsettled this long after its estimated end is given up on (a settlement lost to a dropped link).
DEFAULT_STALE_GRACE_SECONDS = 30.0
# How many committed lines to keep for inspection.
_KEEP_COMMITTED = 128

PENDING = "pending"
PLAYED = "played"
CUT_OFF = "cut_off"
NEVER_SPOKEN = "never_spoken"
UNKNOWN = "unknown"


@dataclass
class OwnLine:
    """One line an NPC meant to say. `(turn_id, agent_id)` is how Falcon names it."""
    turn_id: UUID
    agent_id: str
    text: str                      # what the NPC meant to say
    game_ts: float = 0.0           # game time of the turn that produced it (stamps the memory)
    listeners: tuple[str, ...] = ()  # who was present, for the introduction hearsay
    # Who heard it, when it was said to nobody in particular (an idle round's line): they remember it, as far as it is spoken.
    heard_by: tuple[str, ...] = ()
    felt: Optional[list[float]] = None  # the speaker's fast buffer when it spoke (felt_at_speaking)
    created: float = 0.0           # monotonic
    status: str = PENDING
    spoken_text: str = ""
    committed: bool = False

    @property
    def final(self) -> bool:
        return self.status != PENDING

    @property
    def committed_text(self) -> str:
        """What the NPC (and everyone who heard it) gets to remember: only what was actually said."""
        if self.status == PLAYED:
            return self.text
        if self.status == CUT_OFF:
            return self.spoken_text.strip()
        return ""

    @property
    def unsaid(self) -> str:
        """What a cut-off line still had to say, for the speaker's private note; "" for any other line.

        The rest of the intended text after the spoken part. Falcon cuts the text it was given, so the
        spoken part is a prefix of it; if it is not, nothing is trusted and there is no note.
        A line that was never spoken (or whose fate is unknown) leaves no note: the NPC moves on.
        """
        if self.status != CUT_OFF:
            return ""
        spoken = self.spoken_text.strip()
        if not spoken or not self.text.startswith(spoken):
            return ""
        return self.text[len(spoken):].lstrip(" ,;")


class LineLedger:
    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 chars_per_second: float = DEFAULT_CHARS_PER_SECOND,
                 stale_grace_seconds: float = DEFAULT_STALE_GRACE_SECONDS) -> None:
        self._clock = clock
        self._cps = chars_per_second
        self._grace = stale_grace_seconds
        self._lines: list[OwnLine] = []  # in the order they were registered
        self._changed = asyncio.Event()

    # -- inputs ---------------------------------------------------------------

    def register(self, turn_id: UUID, agent_id: str, text: str, *, game_ts: float = 0.0,
                 listeners: tuple[str, ...] = (), felt: Optional[list[float]] = None,
                 heard_by: tuple[str, ...] = ()) -> OwnLine:
        """An NPC's line was generated and handed to Falcon. It is pending until Falcon says what became of it."""
        line = OwnLine(turn_id=turn_id, agent_id=agent_id, text=text, game_ts=game_ts,
                       listeners=listeners, heard_by=heard_by, felt=felt, created=self._clock())
        self._lines.append(line)
        return line

    def on_settlement(self, settlement: LineSettlement) -> bool:
        """Apply a `settlement` frame. True if it settled a pending line, False if it was not needed.

        A line already given up on (unknown) stays unknown: it was decided in the direction that risks
        repeating, and the NPC's history is already moving on.
        """
        for line in reversed(self._lines):
            if line.turn_id == settlement.turn_id and line.agent_id == settlement.agent_id:
                if line.status != PENDING:
                    logger.debug("Late settlement for %s ignored (the line is already %s)",
                                 line.agent_id, line.status)
                    return False
                line.status = settlement.status
                line.spoken_text = settlement.spoken_text
                self._changed.set()
                return True
        return False

    def give_up(self, reason: str) -> int:
        """Every line still pending becomes unknown. Returns how many."""
        n = 0
        for line in self._lines:
            if line.status == PENDING:
                line.status = UNKNOWN
                n += 1
                logger.info("Line by %s given up (%s): %.60s", line.agent_id, reason, line.text)
        if n:
            self._changed.set()
        return n

    def reset(self, reason: str = "session reset") -> None:
        """A new session: nothing the old one said is remembered.

        Lines still pending become unknown, and lines settled but not yet committed are dropped: the
        buffers they would be written into have been cleared, and the new session must not inherit them.
        """
        self.give_up(reason)
        for line in self._lines:
            line.committed = True
        self._prune()

    def expire_stale(self) -> int:
        """Pending lines whose estimated end passed long ago become unknown. Returns how many."""
        now = self._clock()
        n = 0
        for line in self._lines:
            if line.status == PENDING and now - line.created > self._estimate(line.text) + self._grace:
                line.status = UNKNOWN
                n += 1
                logger.info("Line by %s given up (no settlement long after its end): %.60s",
                            line.agent_id, line.text)
        if n:
            self._changed.set()
        return n

    def _estimate(self, text: str) -> float:
        return max(0.8, len(text) / self._cps)

    # -- outputs --------------------------------------------------------------

    def pending(self) -> list[OwnLine]:
        return [line for line in self._lines if line.status == PENDING]

    def take_committable(self) -> list[OwnLine]:
        """Final lines not yet committed, in the order they were said, stopping at the first line still pending.

        Stopping keeps the NPC's history in the order things were said: a later line is never remembered
        ahead of an earlier one whose fate is not known yet. They are marked committed.
        """
        out: list[OwnLine] = []
        for line in self._lines:
            if line.committed:
                continue
            if not line.final:
                break
            line.committed = True
            out.append(line)
        self._prune()
        return out

    async def wait_resolved(self, timeout: float) -> bool:
        """Wait until no line is pending (True) or `timeout` seconds pass (False)."""
        async def _until() -> None:
            while self.pending():
                self._changed.clear()
                await self._changed.wait()

        try:
            await asyncio.wait_for(_until(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def all(self) -> list[OwnLine]:
        return list(self._lines)

    def _prune(self) -> None:
        committed = [line for line in self._lines if line.committed]
        excess = len(committed) - _KEEP_COMMITTED
        if excess > 0:
            drop = {id(line) for line in committed[:excess]}
            self._lines = [line for line in self._lines if id(line) not in drop]
