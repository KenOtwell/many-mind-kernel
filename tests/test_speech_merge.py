"""Tests for falcon.src.speech_merge — duplicate player `_speech` events.

Payload shapes are copied from the real 2026-06-09 live session
(falcon-20260609-144619.log): every player utterance arrived as a resolved
event (real listener, `distance`, "Ken:"-prefixed text) plus a placeholder
event (listener `#HERIKA_NPC1#`, no `distance`, bare text), same game_ts,
either order.
"""
from __future__ import annotations

import json

from falcon.src.event_parsers import parse_speech
from falcon.src.speech_merge import SpeechMerger, is_unresolved_listener
from falcon.src.tick_accumulator import TickAccumulator
from shared.schemas import TickPackage, TypedEvent

GAME_TS = 4770594.0
COMPANIONS = ["Bryst", "Deem-Ja"]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _speech(listener: str, speech: str, *, speaker: str = "Ken",
            game_ts: float = GAME_TS, distance: float | None = None) -> TypedEvent:
    payload: dict = {
        "companions": COMPANIONS,
        "listener": listener,
        "location": "Skyrim, outdoors",
        "speaker": speaker,
        "speech": speech,
    }
    if distance is not None:
        payload["distance"] = distance
    raw = json.dumps(payload)
    return TypedEvent(
        event_type="_speech", local_ts="2026-06-09T14:47:49", game_ts=game_ts,
        raw_data=raw, parsed_data=parse_speech(raw),
    )


def _resolved(speech: str = "anyway", game_ts: float = GAME_TS) -> TypedEvent:
    return _speech("Deem-Ja", f"Ken:{speech}", game_ts=game_ts, distance=83.67)


def _placeholder(speech: str = "anyway", game_ts: float = GAME_TS) -> TypedEvent:
    return _speech("#HERIKA_NPC1#", speech, game_ts=game_ts)


def _other(event_type: str = "infonpc") -> TypedEvent:
    return TypedEvent(event_type=event_type, local_ts="t", game_ts=GAME_TS, raw_data="x")


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

class TestIsUnresolvedListener:
    def test_template_tokens(self):
        assert is_unresolved_listener("#HERIKA_NPC1#")
        assert is_unresolved_listener(" #HERIKA_NPC2# ")

    def test_real_names_and_empty(self):
        for name in ("Deem-Ja", "Ken", "", "Bryst", "#", "##", "a#b#", "#has space#"):
            assert not is_unresolved_listener(name), name

    def test_non_string(self):
        assert not is_unresolved_listener(None)
        assert not is_unresolved_listener(42)


# ---------------------------------------------------------------------------
# SpeechMerger
# ---------------------------------------------------------------------------

class TestSpeechMerger:
    def test_placeholder_first_then_resolved(self):
        m = SpeechMerger(clock=FakeClock())
        assert m.offer(_placeholder()) is False   # held
        assert m.offer(_resolved()) is True       # resolved wins
        assert m.merged == 1
        assert m.release_due() == []              # nothing left to forward

    def test_resolved_first_then_placeholder(self):
        m = SpeechMerger(clock=FakeClock())
        assert m.offer(_resolved()) is True
        assert m.offer(_placeholder()) is False   # dropped immediately
        assert m.merged == 1

    def test_lone_placeholder_released_after_grace(self):
        clock = FakeClock()
        m = SpeechMerger(grace_s=0.5, clock=clock)
        ph = _placeholder()
        assert m.offer(ph) is False
        clock.advance(0.4)
        assert m.release_due() == []              # still inside grace
        clock.advance(0.2)
        assert m.release_due() == [ph]            # forwarded unchanged
        assert m.released_solo == 1
        assert m.release_due() == []              # only once

    def test_late_resolved_after_release_is_not_lost(self):
        """Partner arrives after the grace expired: both survive (fail open)."""
        clock = FakeClock()
        m = SpeechMerger(grace_s=0.5, clock=clock)
        ph = _placeholder()
        m.offer(ph)
        clock.advance(1.0)
        assert m.release_due() == [ph]
        assert m.offer(_resolved()) is True

    def test_non_speech_events_pass_through(self):
        m = SpeechMerger(clock=FakeClock())
        assert m.offer(_other("infonpc")) is True
        assert m.offer(_other("_quest")) is True

    def test_speech_without_parsed_data_passes_through(self):
        m = SpeechMerger(clock=FakeClock())
        ev = TypedEvent(event_type="_speech", local_ts="t", game_ts=GAME_TS, raw_data="{bad")
        assert m.offer(ev) is True

    def test_npc_speaker_with_real_listener_unaffected(self):
        m = SpeechMerger(clock=FakeClock())
        ev = _speech("Ken", "Come back when you've got the coin.", speaker="Bryst")
        assert m.offer(ev) is True
        assert m.merged == 0

    def test_distinct_utterances_not_merged(self):
        m = SpeechMerger(clock=FakeClock())
        assert m.offer(_resolved("hello", game_ts=1.0)) is True
        assert m.offer(_placeholder("goodbye", game_ts=1.0)) is False   # different text: held
        assert m.offer(_placeholder("hello", game_ts=2.0)) is False     # different ts: held
        assert m.merged == 0

    def test_prefix_strip_is_case_insensitive(self):
        m = SpeechMerger(clock=FakeClock())
        m.offer(_placeholder("Hello there"))
        m.offer(_speech("Deem-Ja", "KEN:Hello there", distance=1.0))
        assert m.merged == 1

    def test_repeat_placeholder_dropped(self):
        m = SpeechMerger(clock=FakeClock())
        assert m.offer(_placeholder()) is False
        assert m.offer(_placeholder()) is False
        assert m.merged == 1

    def test_resolved_memory_expires(self):
        clock = FakeClock()
        m = SpeechMerger(memory_s=10.0, clock=clock)
        m.offer(_resolved())
        clock.advance(11.0)
        # Memory pruned: a placeholder with the same key is now treated as new.
        assert m.offer(_placeholder()) is False
        assert m.merged == 0
        assert len(m._held) == 1

    def test_table_full_fails_open(self):
        m = SpeechMerger(max_tracked=2, clock=FakeClock())
        assert m.offer(_placeholder("a", game_ts=1.0)) is False
        assert m.offer(_placeholder("b", game_ts=2.0)) is False
        assert m.offer(_placeholder("c", game_ts=3.0)) is True   # forwarded, not lost

    def test_reset_clears_state(self):
        m = SpeechMerger(clock=FakeClock())
        m.offer(_placeholder())
        m.offer(_resolved("other", game_ts=9.0))
        m.reset()
        assert m._held == {} and m._resolved == {}

    def test_many_pairs_both_orders(self):
        """Mirror the live log: 111 pairs, placeholder last in 80 of them."""
        m = SpeechMerger(clock=FakeClock())
        forwarded = 0
        for i in range(111):
            pair = [_resolved(f"line {i}", game_ts=float(i)),   # placeholder last (80)
                    _placeholder(f"line {i}", game_ts=float(i))]
            if i >= 80:
                pair.reverse()                                   # placeholder first (31)
            forwarded += sum(m.offer(ev) for ev in pair)
        assert forwarded == 111      # exactly one event per utterance
        assert m.merged == 111


# ---------------------------------------------------------------------------
# TickAccumulator integration
# ---------------------------------------------------------------------------

class TestTickAccumulatorMerge:
    async def _acc(self, clock: FakeClock):
        shipped: list[TickPackage] = []

        async def capture(pkg: TickPackage) -> None:
            shipped.append(pkg)

        acc = TickAccumulator(interval_seconds=60.0, on_package=capture)
        acc._speech_merger = SpeechMerger(clock=clock)
        return acc, shipped

    async def test_pair_ships_only_resolved_event(self):
        clock = FakeClock()
        acc, shipped = await self._acc(clock)
        await acc.push(_placeholder())
        await acc.push(_resolved())
        await acc.force_tick()
        assert len(shipped) == 1
        listeners = [e.parsed_data["listener"] for e in shipped[0].events]
        assert listeners == ["Deem-Ja"]

    async def test_pair_in_either_order_ships_one(self):
        clock = FakeClock()
        acc, shipped = await self._acc(clock)
        await acc.push(_resolved())
        await acc.push(_placeholder())
        await acc.force_tick()
        assert [e.parsed_data["listener"] for e in shipped[0].events] == ["Deem-Ja"]

    async def test_lone_placeholder_ships_after_grace(self):
        clock = FakeClock()
        acc, shipped = await self._acc(clock)
        await acc.push(_placeholder())
        await acc.force_tick()
        assert shipped == []                      # held, nothing else buffered
        clock.advance(1.0)
        await acc.force_tick()                    # empty buffer, but a due placeholder
        assert len(shipped) == 1
        assert shipped[0].events[0].parsed_data["listener"] == "#HERIKA_NPC1#"

    async def test_other_events_unaffected(self):
        clock = FakeClock()
        acc, shipped = await self._acc(clock)
        await acc.push(_other("infonpc"))
        await acc.push(_placeholder())
        await acc.push(_resolved())
        await acc.push(_other("infoloc"))
        await acc.force_tick()
        types = [e.event_type for e in shipped[0].events]
        assert types == ["infonpc", "_speech", "infoloc"]

    async def test_clear_npcs_resets_held_placeholders(self):
        clock = FakeClock()
        acc, shipped = await self._acc(clock)
        await acc.push(_placeholder())
        await acc.clear_npcs()
        clock.advance(5.0)
        await acc.force_tick()
        assert shipped == []                      # held placeholder was forgotten
