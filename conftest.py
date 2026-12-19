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
def _reset_round_policy_state():
    """Nobody has fired and no round is in flight, at the start of every test (and after it)."""
    def reset() -> None:
        routes = sys.modules.get("progeny.api.routes")  # do not import it for tests that never touch it
        if routes is not None:
            routes._fire_log.reset()
            routes._wake_board.reset()
            routes._wake_detector.reset()
            routes._identity_retry_after.clear()
            routes._active_round = None
    reset()
    yield
    reset()
