"""Shared pytest fixtures.

The round policy (progeny/src/round_policy.py) ranks NPCs partly by how long each has been silent, and that
clock lives in a module-level `FireLog` in progeny/api/routes.py, and the pending wakes (progeny/src/wakes.py) are
process-wide too. Without a reset, which NPCs fired or were woken in an earlier test would decide who is chosen in the
next one.
"""
from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True)
def _speak_range_off(monkeypatch):
    """The player-range limit on speech (progeny/src/idle.py SPEAK_RANGE_UNITS) is off unless a test turns it on."""
    from progeny.src import idle
    monkeypatch.setattr(idle, "SPEAK_RANGE_UNITS", 0.0)


@pytest.fixture(autouse=True)
def _player_name_known_to_all(monkeypatch):
    """Hiding the player's name from NPCs that have not been introduced (progeny/src/player_name.py) is off unless a test turns it on."""
    from progeny.src import player_name
    monkeypatch.setattr(player_name, "ENABLED", False)


@pytest.fixture(autouse=True)
def _reset_round_policy_state():
    """Nobody has fired and no round is in flight, at the start of every test (and after it)."""
    def reset() -> None:
        routes = sys.modules.get("progeny.api.routes")  # do not import it for tests that never touch it
        if routes is not None:
            routes._fire_log.reset()
            routes._wake_board.reset()
            routes._presence.reset()
            routes._wake_detector.reset()
            routes._identity_retry_after.clear()
            routes._active_round = None
            routes._idle_sink = None
            if routes._idle_task is not None and not routes._idle_task.done():
                try:
                    routes._idle_task.cancel()
                except RuntimeError:  # its loop is already closed
                    pass
            routes._idle_task = None
            routes._idle_chain = 0
            routes._players_waiting = 0
            routes._recent_directed.clear()
            routes._recent_spoken.clear()
            routes._last_npc_speech = None
            routes._last_heartbeat = None
            routes._recall_shadow = None
            routes._shadow_tasks.clear()
            from progeny.src import player_name
            routes._player_names = player_name.PlayerNameBoard(None)  # in memory: a test never reads or writes ~/.mmk
    reset()
    yield
    reset()
