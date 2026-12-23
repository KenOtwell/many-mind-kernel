"""Speech ledger: Falcon's ESTIMATE of what became of each generated line, and who holds the floor.

The game reports no start, end or cut-off of the lines Falcon hands it (Living Doc, 2026-12-05), but two
things it does show were verified in the game on 2026-12-21: the CHIM plugin asks Falcon for a line's
audio at the moment it starts to speak it (and never asks for a line it silently skips, as in combat
with combat dialogue off), and it reports a spoken line back as a `_speech` event about 0.15 s after
the audio ends. Progeny's queue needs to know what became of each line (when may the next NPC speak,
what did the NPC actually get to say), so Falcon combines those two signals with estimates:

  * when a line was handed to the game (the game's `request` poll took it),
  * how long it should take to say: the synthesized WAV's duration once xVASynth has finished, else
    its length in characters at a fixed speaking rate,
  * whether the player spoke while it was (estimated to be) playing,
  * (evidence) when the plugin fetched its audio: playback starts then, with the real duration,
  * (evidence) the game's own `_speech` report of the line: it was played, to its end.

In `evidence` mode (production) a line the plugin never fetched within FETCH_GRACE_SECONDS of its
scheduled start is `never_spoken`, not `played`; without it (the default, and the old behaviour)
every line is assumed played at its estimated end.

Lines in one hand-over play in order; a hand-over while earlier lines are still scheduled queues
behind them. What is not evidence is a heuristic and labelled as one in the frames sent to Progeny
(`shared.schemas.LineSettlement.basis`: `text`, `wav` or `echo`).

Pure logic with an injectable clock: no asyncio, no I/O.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional
from uuid import UUID

from falcon.src.speech_audio import audio_key
from shared.schemas import FloorState, LineSettlement

# About 14 characters a second is a normal speaking pace (roughly 150 words a minute).
DEFAULT_CHARS_PER_SECOND = 14.0
MIN_LINE_SECONDS = 0.8
# Pause between consecutive lines of one hand-over.
GAP_SECONDS = 0.35
# Measured 2026-12-21 (7 of 7 lines): the game's `_speech` report of a line arrives this long after its
# audio ends.
ECHO_DELAY_SECONDS = 0.15
# Evidence mode: how long after its scheduled start a line may go unfetched before it counts as skipped
# (the plugin asks for the audio within about a second of taking a line; one that waits behind a line it
# is still speaking is scheduled after it).
FETCH_GRACE_SECONDS = 6.0
# Evidence mode: a fetched line whose audio has ended is settled as played this long after, if the game
# has not reported it.
ECHO_GRACE_SECONDS = 2.0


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
    key: str = ""                # md5 of the wire text: what the plugin asks for
    fetched: bool = False        # the plugin asked for (and got) this line's audio


@dataclass
class _Output:
    settlements: list[LineSettlement] = field(default_factory=list)
    floor: list[FloorState] = field(default_factory=list)


def _norm(text: str) -> str:
    """Letters and digits only, lowercased: how a spoken line is compared with the text it was generated as."""
    return re.sub(r"[^0-9a-z]+", "", (text or "").lower())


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
        evidence: bool = False,
    ) -> None:
        self._evidence = evidence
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
            self._pending.append(_Line(info=info, delivered_at=now, start=t, end=t + dur, key=audio_key(info.text)))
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

    def audio_served(self, key: str, seconds: Optional[float] = None) -> bool:
        """The plugin fetched the audio of the line with this key: it starts speaking it NOW.

        Playback begins as the audio arrives, so the line is re-timed to start at this moment (with the
        WAV's real duration when given), and the unfetched lines behind it are packed after it. Returns
        False if no waiting line has this key.
        """
        now = self._clock()
        for i, line in enumerate(self._pending):
            if line.key != key or line.fetched:
                continue
            duration = seconds if seconds and seconds > 0 else line.end - line.start
            line.fetched = True
            line.start, line.end = now, now + duration
            if seconds and seconds > 0:
                line.basis = "wav"
            t = line.end + self._gap
            for later in self._pending[i + 1:]:
                if not later.fetched:
                    length = later.end - later.start
                    later.start, later.end = t, t + length
                t = later.end + self._gap
            return True
        return False

    def audio_failed(self, key: str) -> bool:
        """The plugin asked for this line's audio and there is none (synthesis failed): it cannot be heard."""
        now = self._clock()
        for line in self._pending:
            if line.key == key and not line.fetched:
                self._settle(line, "never_spoken", 0.0, now)
                self._pending.remove(line)
                if not self._pending:
                    self._set_floor(True, "line has no audio", now)
                return True
        return False

    def speech_echo(self, speaker: str, text: str) -> bool:
        """The game reported `speaker` saying `text` (a `_speech` event): that line was played, to its end.

        The report arrives ECHO_DELAY_SECONDS after the audio ends, so the line is settled as `played` at
        that earlier moment. Returns False when no waiting line matches (the player's own speech, canned
        dialogue, or a line already settled).
        """
        now = self._clock()
        who, said = (speaker or "").strip().lower(), _norm(text)
        if not who or not said:
            return False
        for line in self._pending:
            if line.info.agent_id.strip().lower() == who and _norm(line.info.text) == said:
                line.basis = "echo"
                self._settle(line, "played", 1.0, max(line.start, now - ECHO_DELAY_SECONDS))
                self._pending.remove(line)
                if not self._pending:
                    self._set_floor(True, "lines finished", now)
                return True
        return False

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
            if not self._evidence:
                done = line.end <= now
                if done:
                    self._settle(line, "played", 1.0, line.end)
            elif line.fetched:
                done = line.end + ECHO_GRACE_SECONDS <= now
                if done:
                    self._settle(line, "played", 1.0, line.end)
            else:
                done = line.start + FETCH_GRACE_SECONDS <= now
                if done:  # the game never asked for its audio: it skipped the line
                    self._settle(line, "never_spoken", 0.0, now)
            if not done:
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
            elif self._evidence and not line.fetched:  # its time has passed and the game never asked for it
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
