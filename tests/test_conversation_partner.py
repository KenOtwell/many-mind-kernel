"""Sticky conversation partner, minimal rule (2026-12-13): progeny.src.conversation_partner."""
from __future__ import annotations

import pytest

from progeny.src.conversation_partner import (
    ConversationPartner, has_attention_cue, parse_beings, parse_participants, reference_terms,
    referenced_ids, resolve_with_partner,
)
from progeny.src.event_accumulator import EventAccumulator
from progeny.src.prompt_formatter import resolve_addressee_with_source
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_inputtext_event

IDS = ["Hulda", "Mikael", "Saadia"]

DESCRIPTORS = {
    "Hulda": {"occupation": "Innkeeper", "race": "Nord", "gender": "Female"},
    "Mikael": {"occupation": "Bard", "race": "Nord", "gender": "Male"},
    "Saadia": {"occupation": "Servant", "race": "Redguard", "gender": "Female"},
}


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
    """No idle timeout (the default): the partner stays until something releases them."""
    return ConversationPartner(idle_seconds=0.0, clock=clock)


class TestRemembering:
    def test_nobody_until_set(self, partner):
        assert partner.current(IDS) is None

    def test_set_partner_is_remembered(self, partner):
        partner.set("Mikael")
        assert partner.current(IDS) == "Mikael"

    def test_no_idle_timeout_by_default(self, partner, clock):
        partner.set("Mikael")
        clock.now += 100_000
        assert partner.current(IDS) == "Mikael"

    def test_an_explicit_idle_timeout_still_works(self, clock):
        timed = ConversationPartner(idle_seconds=60.0, clock=clock)
        timed.set("Mikael")
        clock.now += 61
        assert timed.current(IDS) is None and timed.partner is None

    def test_speaking_to_them_refreshes_the_timer(self, clock):
        timed = ConversationPartner(idle_seconds=60.0, clock=clock)
        timed.set("Mikael")
        clock.now += 50
        timed.touch()
        clock.now += 50
        assert timed.current(IDS) == "Mikael"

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


def _turn(partner, text, earshot=None, ids=IDS, **kwargs):
    """One turn through the resolver the way routes.py runs it."""
    return resolve_with_partner(partner, resolve_addressee_with_source(text, ids, earshot), ids, ids,
                                player_input=text, **kwargs)


class TestResolution:
    def test_a_name_sets_the_partner(self, partner):
        assert _turn(partner, "Hulda, an ale please") == "Hulda"
        assert partner.partner == "Hulda"

    def test_a_bare_follow_up_stays_with_the_partner(self, partner):
        _turn(partner, "Hulda, an ale please")
        assert _turn(partner, "ok") == "Hulda"
        assert _turn(partner, "and some bread") == "Hulda"

    def test_a_new_name_replaces_the_partner(self, partner):
        _turn(partner, "Hulda, an ale please")
        assert _turn(partner, "Mikael, play something") == "Mikael"
        assert _turn(partner, "ok") == "Mikael"

    def test_a_fresh_listener_does_not_take_a_partner_away(self, partner):
        """Turning to face someone else changes nothing without a name or a cue (Ken's rule)."""
        _turn(partner, "Hulda, an ale please")
        earshot = {"speaker": "Ken", "listener": "Saadia"}
        assert _turn(partner, "ok", earshot) == "Hulda"
        assert partner.partner == "Hulda"

    def test_the_listener_becomes_the_partner_when_there_is_none(self, partner):
        earshot = {"speaker": "Ken", "listener": "Saadia"}
        assert _turn(partner, "hello", earshot) == "Saadia"
        assert _turn(partner, "ok") == "Saadia"

    def test_the_partner_beats_an_npc_who_spoke_last(self, partner):
        _turn(partner, "Hulda, an ale please")
        npc_spoke = {"speaker": "Mikael", "listener": "Player"}
        assert _turn(partner, "ok", npc_spoke) == "Hulda"

    def test_an_npc_who_spoke_last_is_used_only_without_a_partner(self, partner):
        npc_spoke = {"speaker": "Mikael", "listener": "Player"}
        assert _turn(partner, "ok", npc_spoke) == "Mikael"
        assert partner.partner == "Mikael"

    def test_several_npcs_and_no_signal_means_nobody_in_particular(self, partner):
        assert _turn(partner, "ok") is None
        assert partner.partner is None

    def test_a_lone_npc_in_earshot_is_the_addressee(self, partner):
        assert _turn(partner, "ok", ids=["Hulda"]) == "Hulda"
        assert partner.partner == "Hulda"

    def test_earshot_narrows_the_field_to_one(self, partner):
        assert _turn(partner, "ok", earshot_ids=["Mikael"]) == "Mikael"

    def test_nobody_in_earshot_means_nobody(self, partner):
        assert _turn(partner, "ok", earshot_ids=[]) is None

    def test_a_partner_who_left_does_not_get_the_turn(self, partner):
        _turn(partner, "Hulda, an ale please")
        ids_without_hulda = ["Mikael", "Saadia"]
        assert _turn(partner, "ok", ids=ids_without_hulda) is None

    def test_a_partner_out_of_earshot_is_released(self, partner):
        _turn(partner, "Hulda, an ale please")
        assert _turn(partner, "ok", earshot_ids=["Mikael", "Saadia"]) is None
        assert partner.partner is None

    def test_a_partner_within_earshot_is_kept(self, partner):
        _turn(partner, "Hulda, an ale please")
        assert _turn(partner, "ok", earshot_ids=["Hulda", "Mikael"]) == "Hulda"

    def test_a_long_silence_does_not_release_the_partner(self, partner, clock):
        _turn(partner, "Hulda, an ale please")
        clock.now += 100_000
        assert _turn(partner, "ok") == "Hulda"


class TestAttentionCues:
    @pytest.mark.parametrize("text", [
        "excuse me", "Excuse me, sir", "pardon me", "HEY YOU", "hey, you there",
        "you behind the bar", "you with the sword out", "you, in the red cloak", "over here!", "psst", "oi",
    ])
    def test_cues(self, text):
        assert has_attention_cue(text)

    @pytest.mark.parametrize("text", ["ok", "what do you think", "thank you", "heyday of the empire", ""])
    def test_not_cues(self, text):
        assert not has_attention_cue(text)

    def test_a_cue_lifts_the_stickiness_and_the_listener_decides(self, partner):
        _turn(partner, "Hulda, an ale please")
        earshot = {"speaker": "Ken", "listener": "Saadia"}
        assert _turn(partner, "excuse me", earshot) == "Saadia"
        assert partner.partner == "Saadia"

    def test_without_a_listener_a_cue_leaves_it_to_the_group(self, partner):
        _turn(partner, "Hulda, an ale please")
        assert _turn(partner, "hey you") is None
        assert partner.partner is None

    def test_the_old_partner_is_not_excluded_by_a_cue(self, partner):
        _turn(partner, "Hulda, an ale please")
        earshot = {"speaker": "Ken", "listener": "Hulda"}
        assert _turn(partner, "excuse me", earshot) == "Hulda"

    def test_a_cue_with_one_npc_in_earshot_picks_that_npc(self, partner):
        _turn(partner, "Hulda, an ale please")
        assert _turn(partner, "excuse me", earshot_ids=["Mikael"]) == "Mikael"

    def test_a_name_beats_a_cue(self, partner):
        _turn(partner, "Hulda, an ale please")
        assert _turn(partner, "hey Mikael") == "Mikael"

    def test_a_cue_is_not_needed_to_keep_the_partner(self, partner):
        _turn(partner, "Hulda, an ale please")
        assert _turn(partner, "what a fine inn") == "Hulda"


class TestReferences:
    def test_terms_come_from_occupation_race_and_gender(self):
        assert {"innkeeper", "nord", "woman", "lady"} <= reference_terms(DESCRIPTORS["Hulda"])
        assert {"bard", "man", "sir"} <= reference_terms(DESCRIPTORS["Mikael"])
        assert "man" not in reference_terms(DESCRIPTORS["Hulda"])  # "female" contains "male"
        assert reference_terms({}) == set()

    def test_profile_genders_are_lowercase_strings(self):
        """The seeded profiles say 'male' / 'female' (checked against skyrim_npc_profiles, 2026-12-13)."""
        assert "woman" in reference_terms({"gender": "female"}) and "man" not in reference_terms({"gender": "female"})
        assert "man" in reference_terms({"gender": "male"}) and "woman" not in reference_terms({"gender": "male"})
        assert reference_terms({"occupation": "Priest of Talos"}) == {"priest", "talos"}

    def test_a_vocative_description_picks_one_npc(self, partner):
        assert _turn(partner, "Innkeeper, a room please", descriptors=DESCRIPTORS) == "Hulda"
        assert partner.partner == "Hulda"

    def test_a_description_replaces_the_partner(self, partner):
        _turn(partner, "Mikael, play something")
        assert _turn(partner, "Innkeeper, a room please", descriptors=DESCRIPTORS) == "Hulda"

    def test_a_topic_later_in_the_sentence_is_not_an_address(self, partner):
        _turn(partner, "Mikael, play something")
        assert _turn(partner, "I am looking for the innkeeper", descriptors=DESCRIPTORS) == "Mikael"

    def test_with_a_cue_the_description_can_be_anywhere(self, partner):
        assert _turn(partner, "excuse me, I need the innkeeper", descriptors=DESCRIPTORS) == "Hulda"

    def test_a_description_shared_by_several_means_they_all_may_answer(self, partner):
        _turn(partner, "Saadia, hello")
        assert _turn(partner, "hey you, the nord", descriptors=DESCRIPTORS) is None
        assert partner.partner is None

    def test_gender_nouns_work(self, partner):
        assert _turn(partner, "excuse me sir", descriptors=DESCRIPTORS) == "Mikael"
        assert _turn(partner, "excuse me miss", descriptors=DESCRIPTORS) is None  # Hulda and Saadia

    def test_a_name_beats_a_description(self, partner):
        assert _turn(partner, "Saadia, innkeeper said hello", descriptors=DESCRIPTORS) == "Saadia"

    def test_referenced_ids_only_among_the_candidates(self):
        assert referenced_ids("Innkeeper, hello", DESCRIPTORS, False, ["Mikael", "Saadia"]) == []
        assert referenced_ids("hello", None, True, IDS) == []


class TestParticipants:
    def test_slash_separated_with_an_empty_slot(self):
        assert parse_participants("Deem-Ja/Bryst//Ken") == ["Deem-Ja", "Bryst", "Ken"]

    def test_parsed_data_lists_win(self):
        assert parse_participants("x", {"participants": ["A", " B ", ""]}) == ["A", "B"]

    def test_empty(self):
        assert parse_participants("") == [] and parse_participants() == []


class TestBeings:
    def test_falcons_parsed_form(self):
        parsed = {"beings": [{"name": "Bryst", "far_away": False}, {"name": "Deem-Ja", "far_away": True}]}
        assert parse_beings("", parsed) == {"Bryst": False, "Deem-Ja": True}

    def test_the_raw_wire_form(self):
        assert parse_beings("(beings in range:Bryst,Deem-Ja (far away),)") == {"Bryst": False, "Deem-Ja": True}

    def test_the_last_being_far_away_without_a_trailing_comma(self):
        assert parse_beings("(beings in range:Bryst,Deem-Ja (far away))") == {"Bryst": False, "Deem-Ja": True}

    def test_nobody_in_range(self):
        assert parse_beings("(beings in range:)") == {}

    def test_other_text_is_unreadable(self):
        assert parse_beings("something else") is None and parse_beings() is None


def _close(participants: str) -> TypedEvent:
    return TypedEvent(event_type="infonpc_close", local_ts="2026-12-08T12:00:00", game_ts=300.0,
                      raw_data=participants, parsed_data=None)


def _infonpc(beings: list[tuple[str, bool]] | None, raw: str = "(beings in range:)") -> TypedEvent:
    parsed = None if beings is None else {"beings": [{"name": n, "far_away": f} for n, f in beings]}
    return TypedEvent(event_type="infonpc", local_ts="2026-12-13T12:00:00", game_ts=400.0,
                      raw_data=raw, parsed_data=parsed)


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


class TestEarshotFromInfonpc:
    def test_unknown_until_the_game_lists_who_is_in_range(self):
        assert EventAccumulator().earshot_ids() is None

    def test_in_range_and_not_far_away_is_earshot(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[_infonpc([("Hulda", False), ("Mikael", True)])], active_npc_ids=IDS))
        assert acc.earshot_ids() == frozenset({"Hulda"})

    def test_a_partner_who_is_far_away_is_released(self):
        acc = EventAccumulator()
        acc.partner.set("Mikael")
        acc.ingest(TickPackage(events=[_infonpc([("Hulda", False), ("Mikael", True)])], active_npc_ids=IDS))
        assert acc.partner.partner is None

    def test_a_partner_who_is_no_longer_listed_is_released(self):
        acc = EventAccumulator()
        acc.partner.set("Mikael")
        acc.ingest(TickPackage(events=[_infonpc([("Hulda", False)])], active_npc_ids=IDS))
        assert acc.partner.partner is None

    def test_a_partner_who_is_listed_near_is_kept(self):
        acc = EventAccumulator()
        acc.partner.set("Mikael")
        acc.ingest(TickPackage(events=[_infonpc([("Hulda", False), ("Mikael", False)])], active_npc_ids=IDS))
        assert acc.partner.partner == "Mikael"

    def test_the_raw_wire_form_works_when_falcon_sent_no_parsed_data(self):
        acc = EventAccumulator()
        acc.partner.set("Mikael")
        acc.ingest(TickPackage(events=[_infonpc(None, "(beings in range:Hulda,Mikael (far away),)")],
                               active_npc_ids=IDS))
        assert acc.partner.partner is None and acc.earshot_ids() == frozenset({"Hulda"})

    def test_an_unreadable_infonpc_changes_nothing(self):
        acc = EventAccumulator()
        acc.partner.set("Mikael")
        acc.ingest(TickPackage(events=[_infonpc(None, "garbled")], active_npc_ids=IDS))
        assert acc.partner.partner == "Mikael" and acc.earshot_ids() is None

    def test_session_reset_forgets_earshot(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[_infonpc([("Hulda", False)])], active_npc_ids=IDS))
        init = TypedEvent(event_type="init", local_ts="2026-12-13T12:00:00", game_ts=0.0, raw_data="1.0.0",
                          parsed_data=None)
        acc.ingest(TickPackage(events=[init], active_npc_ids=[]))
        assert acc.earshot_ids() is None


def _player_line(player: str, listener: str = "Hulda") -> TypedEvent:
    return TypedEvent(
        event_type="_speech", local_ts="2026-12-13T12:00:00", game_ts=500.0, raw_data="hello",
        parsed_data={"speaker": player, "listener": listener, "speech": f"{player}: hello",
                     "location": "Whiterun", "companions": [listener, player], "distance": 90.0})


class TestPlayerName:
    """The player's own name (it changes per game; Falcon supplies it) is never an NPC."""

    def test_without_a_name_the_player_still_gets_a_buffer(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[_player_line("Ken")], active_npc_ids=["Hulda"]))
        assert "Ken" in acc._agent_buffers  # the old behaviour, until Falcon says who the player is

    def test_with_a_name_the_player_gets_no_buffer(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[_player_line("Ken")], active_npc_ids=["Hulda"], player_name="Ken"))
        assert acc.player_name == "Ken"
        assert "Ken" not in acc._agent_buffers and "Hulda" in acc._agent_buffers

    def test_the_name_may_change_between_games(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[], active_npc_ids=["Hulda"], player_name="Ken"))
        acc.ingest(TickPackage(events=[_player_line("Aela")], active_npc_ids=["Hulda"], player_name="Aela"))
        assert acc.player_name == "Aela"
        assert "Aela" not in acc._agent_buffers

    def test_the_player_is_not_a_companion_in_the_fact_pool_or_earshot(self):
        from progeny.src.fact_pool import FactPool
        pool = FactPool()
        acc = EventAccumulator(fact_pool=pool)
        acc.ingest(TickPackage(events=[_player_line("Ken")], active_npc_ids=["Hulda"], player_name="Ken"))
        assert "Ken" not in acc._earshot_index.all_names()

    def test_a_blank_name_is_ignored(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[], active_npc_ids=[], player_name="  "))
        assert acc.player_name is None
