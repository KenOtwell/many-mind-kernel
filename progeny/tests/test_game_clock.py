"""GameClock: the single game-time source for memory stamps and recency."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from progeny.src.game_clock import GameClock


def _ev(ts):
    return SimpleNamespace(game_ts=ts)


def test_starts_at_zero():
    assert GameClock().now() == 0.0


def test_follows_the_last_timed_event_in_arrival_order():
    clock = GameClock()
    assert clock.observe([_ev(100.0), _ev(250.0), _ev(180.0)]) == 180.0
    assert clock.now() == 180.0


def test_rewinds_when_an_older_save_is_loaded():
    """A running maximum would be wrong: loading an older save moves time back."""
    clock = GameClock()
    clock.observe([_ev(38_000_000.0)])
    clock.observe([_ev(4_119_449.0)])
    assert clock.now() == 4_119_449.0


@pytest.mark.parametrize("bad", [0, 0.0, -5.0, None, "12345", True])
def test_events_without_a_clock_reading_are_ignored(bad):
    clock = GameClock()
    clock.observe([_ev(500.0)])
    clock.observe([_ev(bad)])
    assert clock.now() == 500.0


def test_event_missing_game_ts_attribute_is_ignored():
    clock = GameClock()
    clock.observe([_ev(500.0)])
    clock.observe([SimpleNamespace(other=1)])
    assert clock.now() == 500.0


def test_empty_tick_leaves_clock_unchanged():
    clock = GameClock()
    clock.observe([_ev(500.0)])
    assert clock.observe([]) == 500.0


def test_integer_timestamps_are_accepted_and_returned_as_float():
    clock = GameClock()
    clock.observe([_ev(13333334)])
    assert clock.now() == 13333334.0
    assert isinstance(clock.now(), float)


def test_reset():
    clock = GameClock()
    clock.observe([_ev(500.0)])
    clock.reset()
    assert clock.now() == 0.0
