"""Speech ledger: Falcon's ESTIMATE of what became of each generated line, and who holds the floor.

The game reports nothing about playback of the lines Falcon hands it: no start, no end, no cut-off
(Living Doc, 2026-12-05). Progeny's queue needs to know anyway (when may the next NPC speak, what
did the NPC actually get to say), so Falcon estimates from what it does know:

  * when a line was handed to the game (the game's `request` poll took it),
  * how long it should take to say: the synthesized WAV's duration once xVASynth has finished, else
    its length in characters at a fixed speaking rate,
  * whether the player spoke while it was (estimated to be) playing.

Lines in one hand-over play in order; a hand-over while earlier lines are still scheduled queues
behind them. Everything here is a heuristic and labelled as one in the frames sent to Progeny
(`shared.schemas.LineSettlement.basis`). If the real DLL ever reports playback, replace the
estimates feeding `poll()` and `player_spoke()`; the interface to Progeny stays the same.

Pure logic with an injectable clock: no asyncio, no I/O.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional
from uuid import UUID

from shared.schemas import FloorState, LineSettlement

# About 14 characters a second is a normal speaking pace (roughly 150 words a minute).
DEFAULT_CHARS_PER_SECOND = 14.0
MIN_LINE_SECONDS = 0.8
# Pause between consecutive lines of one hand-over.
GAP_SECONDS = 0.35


@dataclass(frozen=True)
class LineInfo:
    """One generated line as handed to the game."""
    turn_id: UUID
    agent_id: str
    text: str
    utterance_key: Optional[str] = None


@dataclass
class _Line:
    info: LineInfo
    delivered_at: float          # monotonic
    start: float                 # monotonic, scheduled
    end: float                   # monotonic, scheduled
    basis: str = "text"          # "text" until a WAV duration is known


@dataclass
class _Output:
    settlements: list[LineSettlement] = field(default_factory=list)
    floor: list[FloorState] = field(default_factory=list)


def cut_at_fraction(text: str, fraction: float) -> str:
    """The first `fraction` of `text`, cut back to a word boundary ('' when nothing was spoken)."""
    if fraction >= 1.0:
        return text
    if fraction <= 0.0 or not text:
        return ""
    cut = int(len(text) * fraction)
    head = text[:cut]
    if cut < len(text) and not text[cut].isspace() and " " in head:
        head = head[: head.rfind(" ")]  # do not end mid-word
    return head.rstrip()


class SpeechLedger:
    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        chars_per_second: float = DEFAULT_CHARS_PER_SECOND,
        gap_seconds: float = GAP_SECONDS,
    ) -> None:
        self._clock = clock
        self._cps = chars_per_second
        self._gap = gap_seconds
        self._mono0 = clock()
        self._wall0 = wall()
        self._pending: list[_Line] = []
        self._out = _Output()
        self._floor_free = True
        self._floor_since = self._wall0

    # -- time helpers ---------------------------------------------------------

    def _to_wall(self, mono: float) -> datetime:
        return self._wall0 + timedelta(seconds=mono - self._mono0)

    def _estimate(self, text: str) -> float:
        return max(MIN_LINE_SECONDS, len(text) / self._cps)

    # -- inputs ---------------------------------------------------------------

    def deliver(self, lines: list[LineInfo]) -> None:
        """The game just took these lines (in order). Schedule them behind anything still playing."""
        lines = [info for info in lines if info.text and info.text.strip()]
        if not lines:
            return
        now = self._clock()
        tail = max((pending.end for pending in self._pending), default=None)
        t = now if tail is None or tail <= now else tail + self._gap
        for info in lines:
            dur = self._estimate(info.text)
            self._pending.append(_Line(info=info, delivered_at=now, start=t, end=t + dur))
            t += dur + self._gap
        self._set_floor(False, "line delivered", now)

    def set_wav_seconds(self, turn_id: UUID, agent_id: str, seconds: float) -> None:
        """The line's WAV has been synthesized: use its real duration, and shift later lines to fit."""
        if seconds <= 0:
            return
        for i, line in enumerate(self._pending):
            if line.info.turn_id == turn_id and line.info.agent_id == agent_id:
                delta = (line.start + seconds) - line.end
                line.end = line.start + seconds
                line.basis = "wav"
                for later in self._pending[i + 1:]:
                    later.start += delta
                    later.end += delta
                return

    def player_spoke(self) -> None:
        """The player started talking: the line playing is cut off, later ones never get said."""
        self._interrupt("player spoke")

    def discard(self, lines: list[LineInfo]) -> None:
        """Lines that were queued for the game but dropped before it took them: never spoken.

        They were never delivered, so the ledger holds no schedule for them; each is reported
        straight away as `never_spoken` (delivered and settled at the same moment).
        """
        now = self._clock()
        for info in lines:
            if info.text and info.text.strip():
                self._settle(_Line(info=info, delivered_at=now, start=now, end=now), "never_spoken", 0.0, now)

    # -- outputs --------------------------------------------------------------

    def poll(self) -> tuple[list[LineSettlement], list[FloorState]]:
        """Settle every line whose estimated end has passed; return (settlements, floor changes) so far."""
        now = self._clock()
        still: list[_Line] = []
        for line in self._pending:
            if line.end <= now:
                self._settle(line, "played", 1.0, line.end)
            else:
                still.append(line)
        self._pending = still
        if not self._pending:
            self._set_floor(True, "lines finished", now)
        out, self._out = self._out, _Output()
        return out.settlements, out.floor

    def floor(self) -> FloorState:
        """The current floor state (sent after each reconnect)."""
        return FloorState(free=self._floor_free, since=self._floor_since, reason="current")

    @property
    def floor_free(self) -> bool:
        return self._floor_free

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def reset(self) -> None:
        """A new session: nothing the old one scheduled is still playing.

        The lines it drops are reported (a line estimated to be playing as `cut_off`, the rest as
        `never_spoken`) and the floor is freed with a change frame, so a consumer that holds the old
        session's state is told, not left believing the floor is taken. Output not yet sent is kept.
        """
        self._interrupt("session reset")

    # -- internals ------------------------------------------------------------

    def _interrupt(self, reason: str) -> None:
        """Settle everything pending as of now and free the floor."""
        now = self._clock()
        for line in self._pending:
            if line.start < now < line.end:
                frac = (now - line.start) / (line.end - line.start)
                self._settle(line, "cut_off", frac, now)
            elif now <= line.start:  # not begun (or begun this very instant): nothing was said
                self._settle(line, "never_spoken", 0.0, now)
            else:
                self._settle(line, "played", 1.0, line.end)
        self._pending.clear()
        self._set_floor(True, reason, now)

    def _settle(self, line: _Line, status: str, fraction: float, at: float) -> None:
        self._out.settlements.append(LineSettlement(
            turn_id=line.info.turn_id,
            agent_id=line.info.agent_id,
            utterance_key=line.info.utterance_key,
            status=status,
            fraction=round(max(0.0, min(1.0, fraction)), 3),
            spoken_text=cut_at_fraction(line.info.text, fraction),
            basis=line.basis,
            delivered_at=self._to_wall(line.delivered_at),
            settled_at=self._to_wall(at),
        ))

    def _set_floor(self, free: bool, reason: str, at: float) -> None:
        if free == self._floor_free:
            return
        self._floor_free = free
        self._floor_since = self._to_wall(at)
        self._out.floor.append(FloorState(free=free, since=self._floor_since, reason=reason))
