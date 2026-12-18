"""progeny.src.line_ledger: an NPC's line is remembered only as far as Falcon says it was spoken (2026-12-18)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from progeny.src.line_ledger import LineLedger
from shared.schemas import LineSettlement

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _settle(turn, agent: str, status: str, spoken: str = "") -> LineSettlement:
    return LineSettlement(turn_id=turn, agent_id=agent, status=status, fraction=1.0 if status == "played" else 0.4,
                          spoken_text=spoken, delivered_at=NOW, settled_at=NOW)


class TestWhatIsRemembered:
    def test_a_new_line_is_pending_and_remembered_as_nothing(self):
        ledger = LineLedger()
        line = ledger.register(uuid4(), "Lydia", "I am sworn to carry your burdens.")
        assert not line.final and line.committed_text == ""

    def test_a_played_line_is_remembered_whole(self):
        ledger, turn = LineLedger(), uuid4()
        line = ledger.register(turn, "Lydia", "I am sworn to carry your burdens.")
        assert ledger.on_settlement(_settle(turn, "Lydia", "played", "I am sworn to carry your burdens."))
        assert line.committed_text == "I am sworn to carry your burdens."

    def test_a_played_line_is_remembered_from_what_the_npc_meant_not_the_estimate(self):
        ledger, turn = LineLedger(), uuid4()
        line = ledger.register(turn, "Lydia", "The whole line.")
        ledger.on_settlement(_settle(turn, "Lydia", "played", ""))
        assert line.committed_text == "The whole line."

    def test_a_cut_off_line_is_remembered_only_as_far_as_it_was_spoken(self):
        ledger, turn = LineLedger(), uuid4()
        line = ledger.register(turn, "Lydia", "I am sworn to carry your burdens, my Thane.")
        ledger.on_settlement(_settle(turn, "Lydia", "cut_off", "I am sworn to carry "))
        assert line.committed_text == "I am sworn to carry"

    def test_a_line_cut_off_before_a_word_was_said_is_not_remembered(self):
        ledger, turn = LineLedger(), uuid4()
        line = ledger.register(turn, "Lydia", "Hello there.")
        ledger.on_settlement(_settle(turn, "Lydia", "cut_off", ""))
        assert line.final and line.committed_text == ""

    def test_a_line_never_spoken_is_not_remembered(self):
        ledger, turn = LineLedger(), uuid4()
        line = ledger.register(turn, "Lydia", "Hello there.")
        ledger.on_settlement(_settle(turn, "Lydia", "never_spoken"))
        assert line.final and line.committed_text == ""


class TestSettlementMatching:
    def test_only_the_named_line_is_settled(self):
        ledger, turn = LineLedger(), uuid4()
        lydia = ledger.register(turn, "Lydia", "One.")
        belethor = ledger.register(turn, "Belethor", "Two.")
        ledger.on_settlement(_settle(turn, "Belethor", "played"))
        assert belethor.final and not lydia.final

    def test_the_same_agent_on_another_turn_is_a_different_line(self):
        ledger = LineLedger()
        first, second = uuid4(), uuid4()
        a = ledger.register(first, "Lydia", "Earlier.")
        b = ledger.register(second, "Lydia", "Later.")
        ledger.on_settlement(_settle(second, "Lydia", "played"))
        assert b.final and not a.final

    def test_an_unknown_line_is_ignored(self):
        assert LineLedger().on_settlement(_settle(uuid4(), "Lydia", "played")) is False

    def test_a_late_settlement_does_not_revive_a_line_given_up_on(self):
        ledger, turn = LineLedger(), uuid4()
        line = ledger.register(turn, "Lydia", "Hello there.")
        ledger.give_up("test")
        assert ledger.on_settlement(_settle(turn, "Lydia", "played")) is False
        assert line.status == "unknown" and line.committed_text == ""


class TestCommitOrder:
    def test_final_lines_come_out_once_in_the_order_they_were_said(self):
        ledger, turn = LineLedger(), uuid4()
        ledger.register(turn, "Lydia", "First.")
        ledger.register(turn, "Belethor", "Second.")
        ledger.on_settlement(_settle(turn, "Belethor", "played"))
        ledger.on_settlement(_settle(turn, "Lydia", "played"))
        assert [line.agent_id for line in ledger.take_committable()] == ["Lydia", "Belethor"]
        assert ledger.take_committable() == []

    def test_a_later_line_waits_for_an_earlier_one_still_pending(self):
        """History must not remember what was said second before what was said first."""
        ledger = LineLedger()
        first, second = uuid4(), uuid4()
        ledger.register(first, "Lydia", "First.")
        ledger.register(second, "Lydia", "Second.")
        ledger.on_settlement(_settle(second, "Lydia", "played"))
        assert ledger.take_committable() == []
        ledger.on_settlement(_settle(first, "Lydia", "played"))
        assert [line.text for line in ledger.take_committable()] == ["First.", "Second."]


class TestGivingUp:
    def test_give_up_makes_every_pending_line_unknown(self):
        ledger = LineLedger()
        ledger.register(uuid4(), "Lydia", "One.")
        ledger.register(uuid4(), "Belethor", "Two.")
        assert ledger.give_up("test") == 2
        assert ledger.pending() == []
        assert all(line.committed_text == "" for line in ledger.take_committable())

    def test_a_line_long_past_its_end_is_given_up_but_a_recent_one_is_not(self):
        clock = Clock()
        ledger = LineLedger(clock=clock, chars_per_second=10.0, stale_grace_seconds=30.0)
        line = ledger.register(uuid4(), "Lydia", "x" * 100)  # about 10 s to say
        clock.now += 39
        assert ledger.expire_stale() == 0 and not line.final
        clock.now += 2  # past 10 s + 30 s
        assert ledger.expire_stale() == 1 and line.status == "unknown"

    def test_a_session_reset_drops_pending_and_settled_but_uncommitted_lines(self):
        ledger = LineLedger()
        a, b = uuid4(), uuid4()
        ledger.register(a, "Lydia", "Settled.")
        ledger.register(b, "Lydia", "Pending.")
        ledger.on_settlement(_settle(a, "Lydia", "played"))
        ledger.reset()
        assert ledger.pending() == [] and ledger.take_committable() == []

    def test_a_reset_leaves_the_ledger_usable(self):
        ledger = LineLedger()
        ledger.register(uuid4(), "Lydia", "Old.")
        ledger.reset()
        turn = uuid4()
        ledger.register(turn, "Lydia", "New.")
        ledger.on_settlement(_settle(turn, "Lydia", "played"))
        assert [line.text for line in ledger.take_committable()] == ["New."]


class TestWaiting:
    @pytest.mark.asyncio
    async def test_returns_at_once_when_nothing_is_pending(self):
        assert await LineLedger().wait_resolved(5.0) is True

    @pytest.mark.asyncio
    async def test_returns_when_the_settlement_arrives(self):
        ledger, turn = LineLedger(), uuid4()
        ledger.register(turn, "Lydia", "Hello.")
        asyncio.get_running_loop().call_later(0.02, ledger.on_settlement, _settle(turn, "Lydia", "played"))
        assert await ledger.wait_resolved(2.0) is True

    @pytest.mark.asyncio
    async def test_times_out_when_it_never_does(self):
        ledger = LineLedger()
        ledger.register(uuid4(), "Lydia", "Hello.")
        assert await ledger.wait_resolved(0.05) is False
        assert len(ledger.pending()) == 1  # the caller decides what that means

    @pytest.mark.asyncio
    async def test_waits_for_every_pending_line(self):
        ledger = LineLedger()
        turn = uuid4()
        ledger.register(turn, "Lydia", "One.")
        ledger.register(turn, "Belethor", "Two.")
        loop = asyncio.get_running_loop()
        loop.call_later(0.02, ledger.on_settlement, _settle(turn, "Lydia", "played"))
        loop.call_later(0.06, ledger.on_settlement, _settle(turn, "Belethor", "cut_off", "Tw"))
        assert await ledger.wait_resolved(2.0) is True
        assert ledger.pending() == []


class TestTheUnsaidNote:
    """A cut-off line gives its speaker a private note of the rest; no other line does."""

    def _line(self, text: str, status: str, spoken: str = ""):
        ledger, turn = LineLedger(), uuid4()
        line = ledger.register(turn, "Lydia", text)
        ledger.on_settlement(_settle(turn, "Lydia", status, spoken))
        return line

    def test_a_cut_off_line_has_the_rest_of_its_text_as_the_note(self):
        line = self._line("Aye. Bandits on the road to Rorikstead, so keep your sword close.", "cut_off",
                          "Aye. Bandits on the road")
        assert line.unsaid == "to Rorikstead, so keep your sword close."

    def test_the_cut_falls_before_a_comma_without_leaving_it_in_the_note(self):
        assert self._line("Well, then, follow me.", "cut_off", "Well").unsaid == "then, follow me."

    def test_a_played_line_has_no_note(self):
        assert self._line("Hello there.", "played", "Hello there.").unsaid == ""

    def test_a_line_never_spoken_has_no_note(self):
        assert self._line("Hello there.", "never_spoken").unsaid == ""

    def test_a_line_whose_fate_is_unknown_has_no_note(self):
        ledger = LineLedger()
        line = ledger.register(uuid4(), "Lydia", "Hello there.")
        ledger.give_up("test")
        assert line.unsaid == ""

    def test_a_line_cut_off_before_a_word_was_said_has_no_note(self):
        assert self._line("Hello there.", "cut_off", "").unsaid == ""

    def test_a_spoken_part_that_is_not_a_prefix_of_the_text_is_not_trusted(self):
        assert self._line("Hello there, friend.", "cut_off", "Goodbye").unsaid == ""

    def test_a_cut_that_swallowed_the_whole_line_leaves_nothing_to_note(self):
        assert self._line("Hello there.", "cut_off", "Hello there.").unsaid == ""
