"""Falcon's speech-floor reports, as Progeny receives them (WebSocket frames `floor` and `settlement`).

A passive store: it records what Falcon says and answers questions about it; it decides nothing.
The queue that uses it (hold a finished utterance until the floor is free, record a line as played
or cut off) is Progeny's to build. Everything here is Falcon's ESTIMATE (see falcon/src/speech_ledger.py):
the game reports nothing about playback.

When may Progeny speak? `can_speak`: the link to Falcon is up, Falcon has reported the floor since it
connected (`known`), and the last report says free. Anything else is NOT permission. Two cases look
like "free" and are not:
  * The link is down, or has just come back and Falcon has not announced the floor yet. Falcon's ledger
    may still have a line playing, so the held state is stale; `free` keeps the last report (it is a
    record, not a verdict) and `can_speak` is False. Falcon announces the floor once after every
    (re)connect, which makes the state known again.
  * A new session. Falcon clears its ledger on init, wipe and playerdied, and sends no frame when it
    does; `reset()` (called on those events) is how this side learns the floor is clear.
When in doubt the answer is "not yet": a line held a moment too long is cheaper than speaking over
someone (and an interrupted line is simply said again, see the Living Doc, 2026-12-18 decisions).

  floor       {"free": bool, "since": iso time, "reason": str}   sent on every change, and once per connect
  settlement  {"turn_id", "agent_id", "utterance_key", "status": played|cut_off|never_spoken,
               "fraction", "spoken_text", "basis": wav|text, "delivered_at", "settled_at"}
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Optional

from pydantic import ValidationError

from shared.schemas import FloorState, LineSettlement

logger = logging.getLogger(__name__)

_KEEP = 128

# Session events on which Falcon clears its speech ledger (falcon/api/routes.py): nothing the old session
# scheduled is still playing.
SESSION_RESET_TYPES: frozenset[str] = frozenset({"init", "wipe", "playerdied"})


class SpeechFloor:
    def __init__(self) -> None:
        self._state = FloorState(free=True, since=_epoch(), reason="initial")
        self._settlements: deque[LineSettlement] = deque(maxlen=_KEEP)
        # Not connected, and nothing reported yet: the floor is unknown until Falcon says.
        self._link_up = False
        self._known = False

    @property
    def free(self) -> bool:
        """What Falcon last reported (initially True). A record, not permission: see `can_speak`."""
        return self._state.free

    @property
    def link_up(self) -> bool:
        return self._link_up

    @property
    def known(self) -> bool:
        """True when the state is current: Falcon has reported it since the link came up."""
        return self._known

    @property
    def can_speak(self) -> bool:
        """True only when the link is up, the state is current and the floor is free."""
        return self._link_up and self._known and self._state.free

    @property
    def state(self) -> FloorState:
        return self._state

    def connected(self) -> None:
        """Falcon's WebSocket opened. Whatever was held is from an earlier connection: unknown until it reports."""
        self._link_up = True
        self._known = False

    def disconnected(self) -> None:
        """The link dropped. Frames sent meanwhile are lost, and Falcon's ledger may still have a line playing.

        The last report is kept (`free`), but it is no longer known to be current. The floor is NOT set
        to free: that would claim nobody is speaking when Progeny cannot tell.
        """
        self._link_up = False
        self._known = False

    def on_floor(self, data: dict) -> Optional[FloorState]:
        """Apply a `floor` frame. Returns the new state, or None if the frame was malformed."""
        try:
            self._state = FloorState.model_validate(data)
        except ValidationError:
            logger.warning("Malformed floor frame ignored: %.120s", data)
            return None
        self._known = True
        logger.debug("Speech floor %s (%s)", "free" if self._state.free else "taken", self._state.reason)
        return self._state

    def on_settlement(self, data: dict) -> Optional[LineSettlement]:
        """Record a `settlement` frame. Returns it, or None if it was malformed."""
        try:
            settlement = LineSettlement.model_validate(data)
        except ValidationError:
            logger.warning("Malformed settlement frame ignored: %.120s", data)
            return None
        self._settlements.append(settlement)
        logger.info("Line settled: %s %s (%.0f%%, %s)", settlement.agent_id, settlement.status,
                    settlement.fraction * 100, settlement.basis)
        return settlement

    def settlement_for(self, turn_id, agent_id: str) -> Optional[LineSettlement]:
        """The latest settlement for one generated line, or None (not settled yet, or forgotten)."""
        for settlement in reversed(self._settlements):
            if settlement.turn_id == turn_id and settlement.agent_id == agent_id:
                return settlement
        return None

    def recent(self) -> list[LineSettlement]:
        return list(self._settlements)

    def reset(self) -> None:
        """A new session (Falcon cleared its ledger): the floor is free and old settlements are moot.

        Falcon sends no floor frame when it resets, so this is what tells us. It knows the state only if
        the link is up; with the link down the state stays unknown until Falcon announces itself.
        """
        self._state = FloorState(free=True, since=_epoch(), reason="reset")
        self._known = self._link_up
        self._settlements.clear()


def _epoch():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)
