"""What the player said is remembered by every NPC who heard it, whether or not that NPC answers (Ken, 2026-12-18).

  - only NPCs in hearing range hear it (the game's listener and companions, and the NPCs `infonpc` lists in range
    and not far away); with no information about hearing everyone present heard it, as before;
  - each hearer gets it in its dialogue history and as a Qdrant memory (event_type `player_speech`), keyed by its own
    emotional reaction, so a later retrieval can find it. The NPCs a round does not fire still get it;
  - a `_speech` memory is the line, not the JSON envelope the game sent, and the player's own `_speech` is not
    stored a second time for the addressee;
  - goal priming runs BEFORE the round policy chooses, because it moves the emotional state the choice reads.
"""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from progeny.api import routes
from progeny.src.event_accumulator import EventAccumulator
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_inputtext_event
from tests.test_round_abort import IDS, NEAR_TO_FAR, Watched, _patched, _scene
from tests.test_round_delivery import Frames, _state  # noqa: F401  (_state is an autouse fixture)


def _speech(text: str, listener: str, companions: list[str], speaker: str = "Ken") -> TypedEvent:
    return TypedEvent(
        event_type="_speech", local_ts="t", game_ts=54321.0, raw_data=json.dumps({"speech": text}),
        parsed_data={"speaker": speaker, "listener": listener, "speech": text, "location": "Whiterun",
                     "companions": companions, "distance": 2.0})


def _infonpc(*beings: tuple[str, bool]) -> TypedEvent:
    """The game's list of who is in range: (name, far_away)."""
    return TypedEvent(
        event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="(beings in range)",
        parsed_data={"beings": [{"name": n, "far_away": far, "status": []} for n, far in beings]})


def _pkg(events, ids, distances=None, name: str | None = "Ken") -> TickPackage:
    return TickPackage(events=events, active_npc_ids=list(ids), scene=_scene(distances), player_name=name,
                       tick_interval_ms=2000)


@pytest.fixture
def memory(monkeypatch):
    """Stand-ins for the Qdrant client and the enrichment gate; the tests read what was written."""
    ingest = AsyncMock(return_value="key")
    monkeypatch.setattr(routes.progeny_qdrant, "get_client", lambda: object())
    monkeypatch.setattr(routes.qdrant_wrapper, "ingest", ingest)
    return ingest


def _written(ingest: AsyncMock, event_type: str | None = None) -> list[dict]:
    calls = [c.kwargs for c in ingest.await_args_list]
    return [c for c in calls if event_type is None or c["event_type"] == event_type]


class TestWhoHeardThePlayer:
    @staticmethod
    def _ctx(acc: EventAccumulator, pkg: TickPackage):
        ctx = acc.ingest(pkg)
        assert ctx is not None
        return ctx

    def test_a_typed_line_with_no_information_about_hearing_is_heard_by_everyone_present(self):
        acc = EventAccumulator()
        ctx = self._ctx(acc, _pkg([make_inputtext_event("Hello")], ["Lydia", "Belethor", "Ysolda"]))
        assert acc.hearers_of_player(ctx) == ["Lydia", "Belethor", "Ysolda"]

    def test_a_spoken_line_is_heard_by_the_listener_and_the_companions(self):
        acc = EventAccumulator()
        ctx = self._ctx(acc, _pkg([_speech("Hello", "Lydia", ["Belethor"]), make_inputtext_event("Hello")],
                                  ["Lydia", "Belethor", "Ysolda"]))
        assert acc.hearers_of_player(ctx) == ["Lydia", "Belethor"]  # Ysolda was out of earshot

    def test_infonpc_adds_who_is_in_range_and_leaves_out_who_is_far_away(self):
        acc = EventAccumulator()
        ctx = self._ctx(acc, _pkg([_infonpc(("Lydia", False), ("Belethor", False), ("Ysolda", True)),
                                   make_inputtext_event("Hello")], ["Lydia", "Belethor", "Ysolda", "Heimskr"]))
        assert acc.hearers_of_player(ctx) == ["Lydia", "Belethor"]  # Heimskr is not listed at all, Ysolda is far

    def test_the_npc_the_player_faced_always_hears_even_if_the_list_forgot_them(self):
        acc = EventAccumulator()
        ctx = self._ctx(acc, _pkg([_infonpc(("Belethor", False)), _speech("Hello", "Lydia", []),
                                   make_inputtext_event("Hello")], ["Lydia", "Belethor"]))
        assert acc.hearers_of_player(ctx) == ["Lydia", "Belethor"]

    def test_the_dead_do_not_hear(self):
        acc = EventAccumulator()
        dead = TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="x", parsed_data={
            "beings": [{"name": "Lydia", "far_away": False, "status": []},
                       {"name": "Belethor", "far_away": False, "status": ["dead"]}]})
        ctx = self._ctx(acc, _pkg([dead, make_inputtext_event("Hello")], ["Lydia", "Belethor"]))
        assert acc.hearers_of_player(ctx) == ["Lydia"]

    def test_an_npcs_canned_line_is_not_the_players_speech(self):
        """The context kept for 'who spoke to the player last' must not make that NPC's companions hearers."""
        acc = EventAccumulator()
        canned = _speech("Well met.", "Ken", ["Ysolda"], speaker="Lydia")
        ctx = self._ctx(acc, _pkg([canned, make_inputtext_event("Hello")], ["Lydia", "Belethor", "Ysolda"]))
        assert acc.hearers_of_player(ctx) == ["Lydia", "Belethor", "Ysolda"]  # no usable hearing data: all present


class TestTheirDialogueHistory:
    def test_the_addressee_gets_the_line_and_the_others_who_heard_it_overhear_it(self):
        acc = EventAccumulator()
        ctx = acc.ingest(_pkg([_speech("Hello", "Lydia", ["Belethor"]), make_inputtext_event("Hello")],
                              ["Lydia", "Belethor", "Ysolda"]))
        acc.record_player_input("Hello", hearers=acc.hearers_of_player(ctx), addressing_context=ctx.addressing_context)
        history = {n: acc._agent_buffers[n].dialogue_history for n in ("Lydia", "Belethor")}
        assert history["Lydia"] == [{"role": "user", "content": "Hello"}]
        assert history["Belethor"] == [{"role": "user", "content": "Player [to Lydia]: Hello"}]
        assert "Ysolda" not in acc._agent_buffers or acc._agent_buffers["Ysolda"].dialogue_history == []

    def test_a_typed_line_goes_to_everyone_present_plainly(self):
        acc = EventAccumulator()
        ctx = acc.ingest(_pkg([make_inputtext_event("Hello")], ["Lydia", "Belethor"]))
        acc.record_player_input("Hello", hearers=acc.hearers_of_player(ctx), addressing_context=ctx.addressing_context)
        assert [acc._agent_buffers[n].dialogue_history for n in ("Lydia", "Belethor")] == [
            [{"role": "user", "content": "Hello"}]] * 2

    def test_without_the_hearers_the_old_rule_still_applies(self):
        acc = EventAccumulator()
        acc.ingest(_pkg([make_inputtext_event("Hello")], ["Lydia"]))
        acc.record_player_input("Hello")
        assert acc._agent_buffers["Lydia"].dialogue_history == [{"role": "user", "content": "Hello"}]


class TestTheirMemory:
    @pytest.mark.asyncio
    async def test_every_hearer_gets_a_memory_including_the_ones_that_do_not_answer(self, memory):
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_pkg([make_inputtext_event("Hello everyone!")], IDS, NEAR_TO_FAR),
                                     emit=Frames())
        assert sorted(agent for _, agent in llm.calls) == ["Belethor", "Heimskr", "Lydia"]  # a round of 3
        heard = _written(memory, "player_speech")
        assert sorted(c["agent_id"] for c in heard) == sorted(IDS)  # all five, two of whom never answered

    @pytest.mark.asyncio
    async def test_the_memory_says_who_said_what_to_whom(self, memory):
        with _patched(Watched()):
            await routes.ingest_tick(
                _pkg([_speech("Any news?", "Lydia", ["Belethor"]), make_inputtext_event("Any news?")],
                     ["Lydia", "Belethor", "Ysolda"]), emit=Frames())
        by_agent = {c["agent_id"]: c for c in _written(memory, "player_speech")}
        assert set(by_agent) == {"Lydia", "Belethor"}  # Ysolda was out of earshot
        assert by_agent["Lydia"]["text"] == "Ken said to Lydia: Any news?"
        assert by_agent["Belethor"]["text"] == "Ken said to Lydia: Any news?"  # overheard, and says to whom

    @pytest.mark.asyncio
    async def test_the_key_is_the_hearers_own_reaction_and_the_referents_are_who_was_there(self, memory):
        with _patched(Watched()):
            await routes.ingest_tick(
                _pkg([_speech("Any news?", "Lydia", ["Belethor"]), make_inputtext_event("Any news?")],
                     ["Lydia", "Belethor", "Ysolda"]), emit=Frames())
        for call in _written(memory, "player_speech"):
            assert call["emotional_override"] is not None and len(call["emotional_override"]) == 15
            assert call["extra_payload"]["referents"] == ["Ken", "Lydia", "Belethor"]

    @pytest.mark.asyncio
    async def test_far_away_npcs_do_not_remember_it(self, memory):
        with _patched(Watched()):
            await routes.ingest_tick(
                _pkg([_infonpc(("Lydia", False), ("Belethor", True)), make_inputtext_event("Hello")],
                     ["Lydia", "Belethor"]), emit=Frames())
        assert [c["agent_id"] for c in _written(memory, "player_speech")] == ["Lydia"]

    @pytest.mark.asyncio
    async def test_the_players_own_speech_event_is_not_stored_again_as_json(self, memory):
        with _patched(Watched()):
            await routes.ingest_tick(
                _pkg([_speech("Hello", "Lydia", []), make_inputtext_event("Hello")], ["Lydia"]), emit=Frames())
        assert _written(memory, "_speech") == []
        assert len(_written(memory, "player_speech")) == 1

    @pytest.mark.asyncio
    async def test_an_npcs_line_is_stored_as_the_line_not_the_envelope(self, memory):
        canned = _speech("Well met, traveler.", "Ken", [], speaker="Lydia")
        with _patched(Watched()):
            await routes.ingest_tick(_pkg([canned, make_inputtext_event("Hello")], ["Lydia"]), emit=Frames())
        texts = [c["text"] for c in _written(memory, "_speech")]
        assert texts and all(t == "Lydia said: Well met, traveler." for t in texts)  # no "to Ken": the player is not an NPC

    @pytest.mark.asyncio
    async def test_no_player_words_no_memory(self, memory):
        with _patched(Watched()):
            await routes.ingest_tick(_pkg([make_inputtext_event("   ")], ["Lydia"]), emit=Frames())
        assert _written(memory, "player_speech") == []


class TestGoalPrimingComesBeforeSelection:
    @pytest.mark.asyncio
    async def test_priming_runs_before_the_round_policy_chooses(self, monkeypatch):
        order: list[str] = []
        real_prime = routes._prime_goals_for_turn
        real_choose = routes.round_policy.choose

        async def prime(turn_context):
            order.append("prime")
            return await real_prime(turn_context)

        def choose(*args, **kwargs):
            order.append("choose")
            return real_choose(*args, **kwargs)

        monkeypatch.setattr(routes, "_prime_goals_for_turn", prime)
        monkeypatch.setattr(routes.round_policy, "choose", choose)
        with _patched(Watched()):
            await routes.ingest_tick(_pkg([make_inputtext_event("Hello")], ["Lydia", "Belethor"]), emit=Frames())
        assert order == ["prime", "choose"]
