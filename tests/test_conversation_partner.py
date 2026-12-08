"""Sticky conversation partner, stage 1 (no geometry): progeny.src.conversation_partner."""
from __future__ import annotations

import pytest

from progeny.src.conversation_partner import (
    ConversationPartner, parse_participants, resolve_with_partner,
)
from progeny.src.event_accumulator import EventAccumulator
from progeny.src.prompt_formatter import resolve_addressee_with_source
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_inputtext_event

IDS = ["Hulda", "Mikael", "Saadia"]


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def partner(clock):
    return ConversationPartner(idle_seconds=60.0, clock=clock)


class TestRemembering:
    def test_nobody_until_set(self, partner):
        assert partner.current(IDS) is None

    def test_set_partner_is_remembered(self, partner):
        partner.set("Mikael")
        assert partner.current(IDS) == "Mikael"

    def test_forgotten_after_the_idle_timeout(self, partner, clock):
        partner.set("Mikael")
        clock.now += 61
        assert partner.current(IDS) is None and partner.partner is None

    def test_speaking_to_them_refreshes_the_timer(self, partner, clock):
        partner.set("Mikael")
        clock.now += 50
        partner.touch()
        clock.now += 50
        assert partner.current(IDS) == "Mikael"

    def test_forgotten_when_they_leave_the_scene(self, partner):
        partner.set("Mikael")
        assert partner.current(IDS, present_ids=["Hulda", "Saadia"]) is None
        assert partner.partner is None

    def test_remembered_but_not_returned_when_present_yet_not_scheduled(self, partner):
        partner.set("Mikael")
        assert partner.current(["Hulda"], present_ids=IDS) is None
        assert partner.partner == "Mikael"  # may be scheduled again next turn

    def test_conversation_end_forgets_a_participant_only(self, partner):
        partner.set("Mikael")
        assert not partner.end_conversation(["Hulda", "Ken"])
        assert partner.partner == "Mikael"
        assert partner.end_conversation(["Mikael", "Ken"])
        assert partner.partner is None


class TestResolution:
    def _turn(self, partner, text, earshot=None, ids=IDS):
        return resolve_with_partner(partner, resolve_addressee_with_source(text, ids, earshot), ids, ids)

    def test_a_name_sets_the_partner(self, partner):
        assert self._turn(partner, "Hulda, an ale please") == "Hulda"
        assert partner.partner == "Hulda"

    def test_a_bare_follow_up_stays_with_the_partner(self, partner):
        self._turn(partner, "Hulda, an ale please")
        assert self._turn(partner, "ok") == "Hulda"
        assert self._turn(partner, "and some bread") == "Hulda"

    def test_a_new_name_replaces_the_partner(self, partner):
        self._turn(partner, "Hulda, an ale please")
        assert self._turn(partner, "Mikael, play something") == "Mikael"
        assert self._turn(partner, "ok") == "Mikael"

    def test_a_fresh_listener_takes_over_and_is_remembered(self, partner):
        self._turn(partner, "Hulda, an ale please")
        earshot = {"speaker": "Ken", "listener": "Saadia"}
        assert self._turn(partner, "hello", earshot) == "Saadia"
        assert self._turn(partner, "ok") == "Saadia"

    def test_the_partner_beats_an_npc_who_spoke_last(self, partner):
        self._turn(partner, "Hulda, an ale please")
        npc_spoke = {"speaker": "Mikael", "listener": "Player"}
        assert self._turn(partner, "ok", npc_spoke) == "Hulda"

    def test_an_npc_who_spoke_last_is_used_only_without_a_partner(self, partner):
        npc_spoke = {"speaker": "Mikael", "listener": "Player"}
        assert self._turn(partner, "ok", npc_spoke) == "Mikael"
        assert partner.partner == "Mikael"

    def test_nobody_without_any_signal_or_partner(self, partner):
        assert self._turn(partner, "ok") is None

    def test_a_partner_who_left_does_not_get_the_turn(self, partner):
        self._turn(partner, "Hulda, an ale please")
        ids_without_hulda = ["Mikael", "Saadia"]
        assert self._turn(partner, "ok", ids=ids_without_hulda) is None

    def test_an_idle_partner_is_not_resurrected(self, partner, clock):
        self._turn(partner, "Hulda, an ale please")
        clock.now += 61
        assert self._turn(partner, "ok") is None


class TestParticipants:
    def test_slash_separated_with_an_empty_slot(self):
        assert parse_participants("Deem-Ja/Bryst//Ken") == ["Deem-Ja", "Bryst", "Ken"]

    def test_parsed_data_lists_win(self):
        assert parse_participants("x", {"participants": ["A", " B ", ""]}) == ["A", "B"]

    def test_empty(self):
        assert parse_participants("") == [] and parse_participants() == []


def _close(participants: str) -> TypedEvent:
    return TypedEvent(event_type="infonpc_close", local_ts="2026-12-08T12:00:00", game_ts=300.0,
                      raw_data=participants, parsed_data=None)


class TestAccumulatorHoldsThePartner:
    def test_infonpc_close_ends_the_conversation(self):
        acc = EventAccumulator()
        acc.partner.set("Mikael")
        acc.ingest(TickPackage(events=[_close("Mikael/Hulda//Ken")], active_npc_ids=IDS))
        assert acc.partner.partner is None

    def test_infonpc_close_for_other_npcs_keeps_the_partner(self):
        acc = EventAccumulator()
        acc.partner.set("Mikael")
        acc.ingest(TickPackage(events=[_close("Hulda/Saadia//Ken")], active_npc_ids=IDS))
        assert acc.partner.partner == "Mikael"

    def test_session_reset_forgets_the_partner(self):
        acc = EventAccumulator()
        acc.partner.set("Mikael")
        init = TypedEvent(event_type="init", local_ts="2026-12-08T12:00:00", game_ts=0.0, raw_data="1.0.0",
                          parsed_data=None)
        acc.ingest(TickPackage(events=[init], active_npc_ids=[]))
        assert acc.partner.partner is None

    def test_a_player_turn_alone_does_not_invent_a_partner(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[make_inputtext_event("hello")], active_npc_ids=IDS))
        assert acc.partner.partner is None
