"""Who is actually here: Falcon's registry only grows, so the game's `infonpc` lists say who has been left behind.

An NPC missing from ABSENT_AFTER_LISTS lists in a row is ABSENT; it is present again the moment a list shows it. Nothing is
removed from the registry: absent only keeps the idle worker, the heartbeat and named-listener wakes from treating a registered
NPC who is nowhere near as if it were in the room.
"""
from __future__ import annotations

import pytest

from progeny.src import event_accumulator
from progeny.src.event_accumulator import EventAccumulator
from shared.schemas import TickPackage, TypedEvent

IDS = ["Lydia", "Hulda", "Mikael"]


def _list(*names: str) -> TypedEvent:
    beings = [{"name": n, "far_away": False} for n in names]
    return TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="(beings in range:" + ",".join(names) + ",)",
                      parsed_data={"beings": beings})


def _tick(acc: EventAccumulator, *names: str) -> None:
    acc.ingest(TickPackage(events=[_list(*names)], active_npc_ids=list(IDS), tick_interval_ms=2000))


class TestAbsent:
    def test_nobody_is_absent_before_the_first_list(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[], active_npc_ids=list(IDS)))
        assert acc.absent_npcs() == frozenset() and acc.present_npc_ids() == IDS

    def test_missing_from_enough_lists_in_a_row_makes_an_npc_absent(self):
        acc = EventAccumulator()
        for _ in range(event_accumulator.ABSENT_AFTER_LISTS - 1):
            _tick(acc, "Lydia", "Mikael")
        assert acc.absent_npcs() == frozenset()                       # not yet: one more list
        _tick(acc, "Lydia", "Mikael")
        assert acc.absent_npcs() == {"Hulda"} and acc.present_npc_ids() == ["Lydia", "Mikael"]

    def test_one_list_that_shows_it_makes_it_present_again(self):
        acc = EventAccumulator()
        for _ in range(5):
            _tick(acc, "Lydia", "Mikael")
        assert "Hulda" in acc.absent_npcs()
        _tick(acc, "Lydia", "Hulda", "Mikael")
        assert acc.absent_npcs() == frozenset()

    def test_a_far_away_npc_is_still_listed_and_so_present(self):
        acc = EventAccumulator()
        far = TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="(beings in range:Hulda (far away),)",
                         parsed_data={"beings": [{"name": "Hulda", "far_away": True}]})
        for _ in range(6):
            acc.ingest(TickPackage(events=[far], active_npc_ids=["Hulda"]))
        assert acc.absent_npcs() == frozenset()

    def test_an_interrupted_streak_does_not_count(self):
        acc = EventAccumulator()
        _tick(acc, "Lydia")
        _tick(acc, "Lydia")
        _tick(acc, "Lydia", "Hulda", "Mikael")                         # shown: the count starts again
        _tick(acc, "Lydia")
        assert "Hulda" not in acc.absent_npcs()

    def test_the_threshold_is_adjustable(self, monkeypatch):
        monkeypatch.setattr(event_accumulator, "ABSENT_AFTER_LISTS", 1)
        acc = EventAccumulator()
        _tick(acc, "Lydia", "Mikael")
        assert acc.absent_npcs() == {"Hulda"}
        monkeypatch.setattr(event_accumulator, "ABSENT_AFTER_LISTS", 0)   # off
        assert acc.absent_npcs() == frozenset()

    def test_an_npc_that_left_the_registry_is_not_reported(self):
        acc = EventAccumulator()
        for _ in range(4):
            _tick(acc, "Lydia", "Mikael")
        acc.ingest(TickPackage(events=[], active_npc_ids=["Lydia", "Mikael"]))   # Falcon dropped Hulda (a reset)
        assert acc.absent_npcs() == frozenset()

    def test_a_session_reset_forgets_it(self):
        acc = EventAccumulator()
        for _ in range(4):
            _tick(acc, "Lydia", "Mikael")
        acc._handle_reset()
        assert acc._unlisted == {} and acc.absent_npcs() == frozenset()
