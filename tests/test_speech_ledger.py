"""Falcon's estimate of what became of each delivered line, and of who holds the speech floor."""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from falcon.src.speech_ledger import GAP_SECONDS, LineInfo, SpeechLedger, cut_at_fraction

T0 = datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def ledger(clock):
    # 10 characters a second keeps the arithmetic easy: a 50-character line takes 5 s.
    return SpeechLedger(clock=clock, wall=lambda: T0, chars_per_second=10.0)


def line(agent: str, chars: int = 50, turn=None, key=None) -> LineInfo:
    text = ("word " * 100)[: chars - 1] + "."  # exactly `chars` characters, ends in a full stop
    return LineInfo(turn_id=turn or uuid4(), agent_id=agent, text=text, utterance_key=key)


class TestFloor:
    def test_it_starts_free(self, ledger):
        assert ledger.floor_free and ledger.floor().free

    def test_delivery_takes_the_floor(self, ledger):
        ledger.deliver([line("Lydia")])
        settlements, floor = ledger.poll()
        assert settlements == [] and [f.free for f in floor] == [False]
        assert not ledger.floor_free

    def test_the_floor_frees_when_the_last_line_ends(self, ledger, clock):
        ledger.deliver([line("Lydia", 50)])
        ledger.poll()
        clock.now += 4.9
        assert ledger.poll() == ([], [])
        clock.now += 0.2
        settlements, floor = ledger.poll()
        assert [s.status for s in settlements] == ["played"] and [f.free for f in floor] == [True]
        assert ledger.floor_free

    def test_each_change_is_reported_once(self, ledger, clock):
        ledger.deliver([line("Lydia")])
        ledger.poll()
        clock.now += 10
        ledger.poll()
        assert ledger.poll() == ([], [])

    def test_nothing_delivered_means_no_change(self, ledger):
        ledger.deliver([])
        ledger.deliver([LineInfo(uuid4(), "Lydia", "   ")])
        assert ledger.poll() == ([], []) and ledger.floor_free

    def test_floor_state_after_a_reconnect_is_the_current_one(self, ledger):
        ledger.deliver([line("Lydia")])
        assert ledger.floor().free is False


class TestPlayed:
    def test_a_bundle_plays_in_order_with_gaps(self, ledger, clock):
        turn = uuid4()
        ledger.deliver([line("Lydia", 50, turn), line("Belethor", 30, turn)])
        ledger.poll()
        clock.now += 5.0
        first, _ = ledger.poll()
        assert [s.agent_id for s in first] == ["Lydia"]
        clock.now += GAP_SECONDS + 3.0
        second, floor = ledger.poll()
        assert [s.agent_id for s in second] == ["Belethor"] and [f.free for f in floor] == [True]

    def test_a_minimum_length_applies_to_a_very_short_line(self, ledger, clock):
        ledger.deliver([LineInfo(uuid4(), "Lydia", "Hm.")])
        ledger.poll()
        clock.now += 0.5
        assert ledger.poll() == ([], [])
        clock.now += 0.5
        assert [s.status for s in ledger.poll()[0]] == ["played"]

    def test_a_second_delivery_queues_behind_the_first(self, ledger, clock):
        ledger.deliver([line("Lydia", 50)])
        clock.now += 2.0
        ledger.deliver([line("Belethor", 30)])
        ledger.poll()
        clock.now += 3.0  # Lydia ends at +5 s
        assert [s.agent_id for s in ledger.poll()[0]] == ["Lydia"]
        clock.now += GAP_SECONDS + 2.9
        assert ledger.poll()[0] == []
        clock.now += 0.2
        assert [s.agent_id for s in ledger.poll()[0]] == ["Belethor"]

    def test_a_played_settlement_carries_the_identity_and_the_whole_text(self, ledger, clock):
        turn = uuid4()
        ledger.deliver([line("Lydia", 20, turn, key="abc")])
        clock.now += 5
        s = ledger.poll()[0][0]
        assert (s.turn_id, s.agent_id, s.utterance_key, s.fraction) == (turn, "Lydia", "abc", 1.0)
        assert s.spoken_text == line("Lydia", 20).text and s.basis == "text"
        assert s.settled_at >= s.delivered_at


class TestInterruption:
    def test_the_player_cuts_off_the_line_that_is_playing(self, ledger, clock):
        ledger.deliver([line("Lydia", 100)])  # 10 s
        clock.now += 4.0
        ledger.player_spoke()
        settlements, floor = ledger.poll()
        s = settlements[0]
        assert s.status == "cut_off" and s.fraction == pytest.approx(0.4, abs=0.01)
        assert 0 < len(s.spoken_text) < len(line("Lydia", 100).text)
        assert not s.spoken_text.endswith(" ") and [f.free for f in floor] == [False, True]

    def test_later_lines_are_never_spoken(self, ledger, clock):
        turn = uuid4()
        ledger.deliver([line("Lydia", 100, turn), line("Belethor", 40, turn), line("Ysolda", 40, turn)])
        clock.now += 2.0
        ledger.player_spoke()
        by_agent = {s.agent_id: s for s in ledger.poll()[0]}
        assert by_agent["Lydia"].status == "cut_off"
        assert by_agent["Belethor"].status == by_agent["Ysolda"].status == "never_spoken"
        assert by_agent["Belethor"].fraction == 0.0 and by_agent["Belethor"].spoken_text == ""
        assert ledger.pending_count == 0 and ledger.floor_free

    def test_a_line_that_already_finished_is_played_not_cut(self, ledger, clock):
        ledger.deliver([line("Lydia", 20)])  # 2 s
        clock.now += 3.0
        ledger.player_spoke()  # before any poll settled it
        assert [s.status for s in ledger.poll()[0]] == ["played"]

    def test_the_player_speaking_over_silence_does_nothing(self, ledger):
        ledger.player_spoke()
        assert ledger.poll() == ([], [])

    def test_nothing_is_reported_twice(self, ledger, clock):
        ledger.deliver([line("Lydia", 100)])
        clock.now += 1
        ledger.player_spoke()
        ledger.poll()
        clock.now += 60
        assert ledger.poll() == ([], [])


class TestWavDuration:
    def test_a_real_duration_replaces_the_estimate_and_is_labelled(self, ledger, clock):
        turn = uuid4()
        ledger.deliver([line("Lydia", 50, turn)])  # estimate 5 s
        ledger.set_wav_seconds(turn, "Lydia", 2.0)
        clock.now += 2.1
        s = ledger.poll()[0][0]
        assert s.status == "played" and s.basis == "wav"

    def test_later_lines_shift_with_it(self, ledger, clock):
        turn = uuid4()
        ledger.deliver([line("Lydia", 50, turn), line("Belethor", 30, turn)])
        ledger.set_wav_seconds(turn, "Lydia", 8.0)  # 3 s longer than estimated
        # Lydia now ends at +8.0 s; Belethor starts 0.35 s later and ends at +11.35 s (was +8.35 s).
        clock.now += 7.9
        assert ledger.poll()[0] == []  # Lydia is still speaking
        clock.now += 0.2  # +8.1 s
        assert [s.agent_id for s in ledger.poll()[0]] == ["Lydia"]
        clock.now += 3.3  # +11.4 s
        assert [s.agent_id for s in ledger.poll()[0]] == ["Belethor"]

    def test_a_duration_for_a_line_not_pending_is_ignored(self, ledger):
        ledger.set_wav_seconds(uuid4(), "Nobody", 3.0)
        ledger.set_wav_seconds(uuid4(), "Nobody", -1.0)
        assert ledger.poll() == ([], [])

    def test_the_interruption_fraction_uses_the_real_duration(self, ledger, clock):
        turn = uuid4()
        ledger.deliver([line("Lydia", 100, turn)])  # estimate 10 s
        ledger.set_wav_seconds(turn, "Lydia", 4.0)
        clock.now += 2.0
        ledger.player_spoke()
        s = ledger.poll()[0][0]
        assert s.fraction == pytest.approx(0.5, abs=0.01) and s.basis == "wav"


class TestReset:
    def test_a_reset_reports_the_lines_it_drops_and_frees_the_floor(self, ledger, clock):
        turn = uuid4()
        ledger.deliver([line("Lydia", 100, turn), line("Belethor", 40, turn)])
        ledger.poll()
        clock.now += 3.0  # Lydia is 30% through
        ledger.reset()
        settlements, floor = ledger.poll()
        by_agent = {s.agent_id: s for s in settlements}
        assert by_agent["Lydia"].status == "cut_off" and by_agent["Lydia"].fraction == pytest.approx(0.3, abs=0.01)
        assert by_agent["Belethor"].status == "never_spoken"
        assert [(f.free, f.reason) for f in floor] == [(True, "session reset")]
        assert ledger.floor_free and ledger.pending_count == 0

    def test_a_line_that_has_not_begun_is_never_spoken(self, ledger):
        ledger.deliver([line("Lydia")])
        ledger.reset()  # same instant: nothing has been said
        assert [s.status for s in ledger.poll()[0]] == ["never_spoken"]

    def test_a_reset_with_nothing_pending_says_nothing(self, ledger):
        ledger.reset()
        assert ledger.poll() == ([], []) and ledger.floor_free

    def test_output_not_yet_sent_survives_a_reset(self, ledger, clock):
        ledger.deliver([line("Lydia", 20)])
        clock.now += 5.0
        ledger.poll()  # settles Lydia as played and hands it over
        ledger.deliver([line("Belethor", 20)])
        clock.now += 1.0
        ledger.player_spoke()  # settlement queued, not yet polled
        ledger.reset()
        assert [s.agent_id for s in ledger.poll()[0]] == ["Belethor"]


class TestDiscard:
    def test_discarded_lines_are_never_spoken_and_cost_no_floor(self, ledger):
        turn = uuid4()
        ledger.discard([line("Lydia", 50, turn, key="k1"), line("Hulda", 30, turn)])
        settlements, floor = ledger.poll()
        assert [(s.agent_id, s.status, s.fraction, s.spoken_text) for s in settlements] == [
            ("Lydia", "never_spoken", 0.0, ""), ("Hulda", "never_spoken", 0.0, ""),
        ]
        assert settlements[0].turn_id == turn and settlements[0].utterance_key == "k1"
        assert floor == [] and ledger.floor_free

    def test_blank_lines_are_ignored(self, ledger):
        ledger.discard([LineInfo(uuid4(), "Lydia", "  ")])
        assert ledger.poll() == ([], [])

    def test_it_does_not_disturb_lines_that_are_playing(self, ledger):
        ledger.deliver([line("Lydia")])
        ledger.discard([line("Hulda")])
        assert ledger.pending_count == 1 and not ledger.floor_free


class TestCutAtFraction:
    @pytest.mark.parametrize("fraction,expected", [
        (1.0, "Aye, my lord, we ride at dawn."),
        (0.0, ""),
        (0.5, "Aye, my lord,"),
        (0.25, "Aye, my"),
        (0.01, ""),
    ])
    def test_cuts_back_to_a_word_boundary(self, fraction, expected):
        assert cut_at_fraction("Aye, my lord, we ride at dawn.", fraction) == expected

    def test_a_cut_that_lands_on_a_space_keeps_the_whole_word(self):
        assert cut_at_fraction("one two", 4 / 7) == "one"

    def test_empty_text(self):
        assert cut_at_fraction("", 0.5) == ""
