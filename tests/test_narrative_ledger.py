"""Narrative events are cached per NPC until it next fires, none skipped (Ken, 2026-12-19).

  - event_kinds: which event types are something that happened (cached, shown) and which are state (neither);
  - narrative_ledger: a cursor per NPC; an arrival sees nothing from before it was there; an aborted generation moves
    nothing; the oldest entries go only when the cache itself is over its cap;
  - through the pipeline: who perceives which event, no duplicate with the shared scene, a Tier 3 stub shows no events
    so it has seen none.
"""
from __future__ import annotations

import pytest

from progeny.api import routes
from progeny.src import agent_scheduler, event_kinds
from progeny.src.event_accumulator import EventAccumulator
from progeny.src.narrative_ledger import NarrativeLedger
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_inputtext_event, make_info_event
from tests.test_round_abort import IDS, Watched, _patched, _turn
from tests.test_round_delivery import Frames, _state  # noqa: F401  (_state is an autouse fixture)


def _ev(event_type: str, raw: str = "", parsed: dict | None = None) -> TypedEvent:
    return TypedEvent(event_type=event_type, local_ts="t", game_ts=1.0, raw_data=raw, parsed_data=parsed)


def _line(speaker: str, listener: str, speech: str, companions=()) -> TypedEvent:
    return _ev("_speech", '{"envelope": true}', {"speaker": speaker, "listener": listener, "speech": speech,
                                                  "companions": list(companions), "distance": 2.0})


class TestWhatIsNarrative:
    @pytest.mark.parametrize("kind", ["_speech", "chat", "rechat", "death", "itemtransfer", "location", "quest",
                                      "_quest", "_uquest", "_questdata", "book", "contentbook",
                                      "info", "infoaction", "infoloc", "infoitems", "infoplayer"])
    def test_something_that_happened(self, kind):
        assert event_kinds.is_narrative(kind)

    @pytest.mark.parametrize("kind", ["infonpc", "infonpc_close", "infosave", "updatestats", "addnpc", "playerinfo",
                                      "mmk_scene", "setconf", "util_location_npc", "named_cell", "enable_bg",
                                      "switchrace", "init", "wipe", "goodnight", "inputtext", "some_new_type"])
    def test_state_and_everything_unclassified_is_not(self, kind):
        assert not event_kinds.is_narrative(kind)


class TestHowAnEventReads:
    def test_a_line_is_the_line_not_the_envelope(self):
        assert event_kinds.describe(_line("Lydia", "Belethor", "Mind the step.")) == "Lydia said to Belethor: Mind the step."

    def test_a_line_to_the_player_has_no_to(self):
        text = event_kinds.describe(_line("Lydia", "Ken", "Well met."), is_non_agent=lambda n: n == "Ken")
        assert text == "Lydia said: Well met."

    def test_a_line_with_no_words_says_nothing(self):
        assert event_kinds.describe(_line("Lydia", "Ken", "  ")) == ""

    def test_other_events_read_as_the_game_wrote_them(self):
        assert event_kinds.describe(_ev("death", "  Bandit was killed by Lydia ")) == "Bandit was killed by Lydia"

    def test_a_long_line_is_clipped_for_display(self):
        assert len(event_kinds.clip("x" * 1000)) == event_kinds.MAX_TEXT

    def test_only_a_line_whose_speaker_is_not_an_npc_is_the_players(self):
        assert event_kinds.is_players_speech(_line("Ken", "Lydia", "Hi"), ["Lydia"])
        assert not event_kinds.is_players_speech(_line("Lydia", "Ken", "Hi"), ["Lydia"])
        assert not event_kinds.is_players_speech(_ev("info", "x"), ["Lydia"])


class TestTheLedger:
    def test_an_npc_sees_what_came_after_it_arrived_and_only_that(self):
        ledger = NarrativeLedger()
        ledger.append(_ev("info"), "before")
        ledger.watch("Lydia")
        ledger.append(_ev("info"), "after")
        assert [e.text for e in ledger.unseen("Lydia")] == ["after"]

    def test_an_unwatched_npc_sees_nothing(self):
        ledger = NarrativeLedger()
        ledger.append(_ev("info"), "x")
        assert ledger.unseen("Nobody") == []

    def test_the_audience_decides_who_perceived_it(self):
        ledger = NarrativeLedger()
        for who in ("Lydia", "Belethor"):
            ledger.watch(who)
        ledger.append(_ev("info"), "for everyone")
        ledger.append(_ev("itemtransfer"), "for Lydia", audience={"Lydia"})
        assert [e.text for e in ledger.unseen("Lydia")] == ["for everyone", "for Lydia"]
        assert [e.text for e in ledger.unseen("Belethor")] == ["for everyone"]

    def test_marking_seen_moves_only_that_npcs_cursor(self):
        ledger = NarrativeLedger()
        ledger.watch("Lydia"); ledger.watch("Belethor")
        ledger.append(_ev("info"), "one")
        ledger.mark_seen("Lydia", ledger.last_seq())
        assert ledger.unseen("Lydia") == [] and [e.text for e in ledger.unseen("Belethor")] == ["one"]

    def test_what_arrived_after_the_prompt_was_built_stays_unseen(self):
        ledger = NarrativeLedger()
        ledger.watch("Lydia")
        ledger.append(_ev("info"), "in the prompt")
        built_at = ledger.last_seq()
        ledger.append(_ev("info"), "arrived while the model generated")
        ledger.mark_seen("Lydia", built_at)
        assert [e.text for e in ledger.unseen("Lydia")] == ["arrived while the model generated"]

    def test_a_cursor_never_moves_back(self):
        ledger = NarrativeLedger()
        ledger.watch("Lydia")
        ledger.append(_ev("info"), "a"); ledger.append(_ev("info"), "b")
        ledger.mark_seen("Lydia", 2)
        ledger.mark_seen("Lydia", 1)
        assert ledger.unseen("Lydia") == []

    def test_events_everyone_has_seen_are_pruned(self):
        ledger = NarrativeLedger()
        ledger.watch("Lydia"); ledger.watch("Belethor")
        ledger.append(_ev("info"), "a")
        ledger.mark_seen("Lydia", 1)
        assert len(ledger._entries) == 1  # Belethor has not seen it
        ledger.mark_seen("Belethor", 1)
        assert ledger._entries == []

    def test_only_when_over_its_cap_are_the_oldest_dropped(self):
        ledger = NarrativeLedger(keep=5)
        ledger.watch("Lydia")
        for n in range(8):
            ledger.append(_ev("info"), f"e{n}")
        assert [e.text for e in ledger.unseen("Lydia")] == [f"e{n}" for n in range(3, 8)]

    def test_events_already_shown_another_way_can_be_left_out(self):
        ledger = NarrativeLedger()
        ledger.watch("Lydia")
        shown, other = _ev("info"), _ev("info")
        ledger.append(shown, "in the scene"); ledger.append(other, "only here")
        assert [e.text for e in ledger.unseen("Lydia", exclude={id(shown)})] == ["only here"]

    def test_a_reset_forgets_everything(self):
        ledger = NarrativeLedger()
        ledger.watch("Lydia"); ledger.append(_ev("info"), "x"); ledger.reset()
        assert ledger.unseen("Lydia") == [] and ledger.cursor("Lydia") is None


def _feed(acc: EventAccumulator, events, ids=("Lydia", "Belethor", "Ysolda"), name="Ken") -> None:
    acc.ingest(TickPackage(events=list(events), active_npc_ids=list(ids), player_name=name))


def _texts(acc: EventAccumulator, agent: str) -> list[str]:
    return [e.text for e in acc.ledger.unseen(agent)]


class TestWhoPerceivesWhat:
    def test_a_line_is_news_to_its_listener_and_the_companions_the_game_lists_not_to_its_speaker(self):
        """The speaker has her own line in her own history (record_npc_speech); telling it to her again as news was a duplicate."""
        acc = EventAccumulator()
        _feed(acc, [_line("Lydia", "Ken", "Well met.", companions=["Belethor"])])
        assert _texts(acc, "Belethor") == ["Lydia said: Well met."]
        assert _texts(acc, "Lydia") == []                                                    # her own words
        assert [m["content"] for m in acc._get_or_create_buffer("Lydia").dialogue_history] == ["Well met."]
        assert _texts(acc, "Ysolda") == []  # out of earshot

    def test_a_chat_between_npcs_is_heard_by_both(self):
        acc = EventAccumulator()
        _feed(acc, [_ev("chat", "x", {"speaker": "Belethor", "listener": "Ysolda", "speech": "Prices are up."})])
        assert _texts(acc, "Ysolda") == _texts(acc, "Belethor") == ["Belethor said to Ysolda: Prices are up."]
        assert _texts(acc, "Lydia") == []

    def test_an_item_transfer_is_known_to_both_parties(self):
        acc = EventAccumulator()
        _feed(acc, [_ev("itemtransfer", "Lydia gave 5 gold to Belethor",
                        {"source": "Lydia", "dest": "Belethor", "item_name": "gold", "count": 5})])
        assert _texts(acc, "Lydia") == _texts(acc, "Belethor") == ["Lydia gave 5 gold to Belethor"]
        assert _texts(acc, "Ysolda") == []

    def test_a_death_or_a_place_reached_is_for_everyone_present(self):
        acc = EventAccumulator()
        _feed(acc, [_ev("death", "Bandit was killed by Lydia"), _ev("location", "Whiterun")])
        for who in ("Lydia", "Belethor", "Ysolda"):
            assert _texts(acc, who) == ["Bandit was killed by Lydia", "Whiterun"]

    def test_the_players_own_speech_is_not_an_event(self):
        acc = EventAccumulator()
        _feed(acc, [_line("Ken", "Lydia", "Hello", companions=["Belethor"])])
        assert all(_texts(acc, who) == [] for who in ("Lydia", "Belethor", "Ysolda"))

    def test_state_is_not_cached(self):
        acc = EventAccumulator()
        _feed(acc, [_ev("updatestats", "Lydia@1@50", {"npc_name": "Lydia"}), _ev("addnpc", "x" * 200, {"name": "Lydia"}),
                    _ev("infonpc", "(beings)", {"beings": [{"name": "Lydia", "far_away": False, "status": []}]})])
        assert all(_texts(acc, who) == [] for who in ("Lydia", "Belethor", "Ysolda"))

    def test_an_npc_that_arrives_later_does_not_see_the_past(self):
        acc = EventAccumulator()
        _feed(acc, [_ev("death", "Bandit was killed")], ids=("Lydia",))
        _feed(acc, [_ev("info", "A cart rolls by")], ids=("Lydia", "Belethor"))
        assert _texts(acc, "Lydia") == ["Bandit was killed", "A cart rolls by"]
        assert _texts(acc, "Belethor") == ["A cart rolls by"]

    def test_a_session_reset_clears_it(self):
        acc = EventAccumulator()
        _feed(acc, [_ev("death", "Bandit was killed")])
        _feed(acc, [_ev("init", "1.0")])
        assert _texts(acc, "Lydia") == []


class TestThroughTheRound:
    @pytest.mark.asyncio
    async def test_an_event_in_the_shared_scene_is_not_also_in_the_npcs_own_list(self, monkeypatch):
        """The scene shows this tick's world events to everyone; the NPC's own list holds only what it MISSED."""
        monkeypatch.setattr(routes.round_policy, "ROUND_SIZE", 1)
        llm = Watched()
        ids = ["Lydia", "Belethor"]
        near = {"Belethor": 100.0, "Lydia": 900.0}
        with _patched(llm):
            await routes.ingest_tick(TickPackage(events=[make_info_event("A cart rolls by.")], active_npc_ids=ids))
            await routes.ingest_tick(_turn("Belethor, hello", ids, near), emit=Frames())      # Lydia waits
            await routes.ingest_tick(TickPackage(events=[make_info_event("A dog barks.")], active_npc_ids=ids))
            await routes.ingest_tick(_turn("Lydia, hello", ids, near), emit=Frames())          # now Lydia fires
        from tests.fixtures.factories import prompt_payload
        lydia_prompt = [m for _, a, m in llm.history if a == "Lydia"][-1]
        data = prompt_payload(lydia_prompt)
        assert data["group_context"]["shared_events"] == ["A dog barks."]
        assert data["agents"][0]["recent_events"] == ["A cart rolls by."]  # what Lydia missed, and not the dog twice

    @pytest.mark.asyncio
    async def test_a_tier_3_stub_shows_no_events_so_it_has_seen_none(self, monkeypatch):
        real = agent_scheduler._compute_tier
        monkeypatch.setattr(agent_scheduler, "_compute_tier",
                            lambda info, pos, cfg: 3 if info is not None and info.agent_id == "Ysolda" else real(info, pos, cfg))
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(TickPackage(events=[_ev("death", "Bandit was killed")], active_npc_ids=IDS[:3]))
            await routes.ingest_tick(_turn("Hello everyone!", IDS[:3]), emit=Frames())
        assert "Ysolda" in [a for _, a in llm.calls]                                  # the stub did fire
        assert [e.text for e in routes._accumulator.ledger.unseen("Ysolda")] == ["Bandit was killed"]  # and saw nothing
        assert routes._accumulator.ledger.unseen("Lydia") == []                       # a full block did

    @pytest.mark.asyncio
    async def test_the_prompt_reads_a_line_not_the_envelope(self):
        llm = Watched()
        ids = ["Lydia", "Belethor"]
        with _patched(llm):
            await routes.ingest_tick(TickPackage(events=[_line("Belethor", "Lydia", "Prices are up.")], active_npc_ids=ids,
                                                 player_name="Ken"))
            await routes.ingest_tick(_turn("Lydia, any news?", ids), emit=Frames())
        shown = llm.recent_events("Lydia")
        assert "Belethor said to Lydia: Prices are up." in shown
        assert not any("envelope" in line or "{" in line for line in shown)
