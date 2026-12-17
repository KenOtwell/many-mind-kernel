"""Falcon's speech-floor reports, as Progeny receives them (WebSocket frames `floor` and `settlement`).

A passive store: it records what Falcon says and answers questions about it; it decides nothing.
The queue that uses it (hold a finished utterance until the floor is free, record a line as played
or cut off) is Progeny's to build. Everything here is Falcon's ESTIMATE (see falcon/src/speech_ledger.py):
the game reports nothing about playback.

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


class SpeechFloor:
    def __init__(self) -> None:
        # Until Falcon says otherwise nobody is speaking (also the state after Falcon disconnects).
        self._state = FloorState(free=True, since=_epoch(), reason="initial")
        self._settlements: deque[LineSettlement] = deque(maxlen=_KEEP)

    @property
    def free(self) -> bool:
        return self._state.free

    @property
    def state(self) -> FloorState:
        return self._state

    def on_floor(self, data: dict) -> Optional[FloorState]:
        """Apply a `floor` frame. Returns the new state, or None if the frame was malformed."""
        try:
            self._state = FloorState.model_validate(data)
        except ValidationError:
            logger.warning("Malformed floor frame ignored: %.120s", data)
            return None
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
        self._state = FloorState(free=True, since=_epoch(), reason="reset")
        self._settlements.clear()


def _epoch():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)
