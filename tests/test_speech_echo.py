"""The game reports every line it speaks as a `_speech` event, the ones Progeny generated included (Ken, 2026-12-26).

Recorded a second time, each such line stood twice in the shared timeline (`shared_recent`) and in the speaker's own history, and from there in the
compressed summaries: measured in the 12-25 and 12-26 sessions, 116 of 126, 126 of 131 and 38 of 39 prompts had a line repeated. A line this server
generated is recorded once (at generation, or when Falcon settles it); the game's report of it is not a second line. Vanilla lines (the game's own
dialogue) are still adopted, and so is a line that only LOOKS the same once the dedupe window is over.
"""
from __future__ import annotations

import pytest

from progeny.api import routes
from progeny.src.event_accumulator import EventAccumulator
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_turn_package, prompt_payload
from tests.test_round_delivery import Frames, Scripted, _play, _state  # noqa: F401  (_state is an autouse fixture)

LINE = "Aye, my Thane."


def _speech(speaker: str, text: str, listener: str = "Player") -> TypedEvent:
    return TypedEvent(event_type="_speech", local_ts="t", game_ts=5.0, raw_data=f"{speaker}: {text}",
                      parsed_data={"speaker": speaker, "speech": text, "listener": listener})


def _timeline() -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in routes._accumulator._group_memory.verbatim]


def _own_history(agent: str) -> list[str]:
    return [m["content"] for m in routes._accumulator._get_or_create_buffer(agent).dialogue_history if m["role"] == "assistant"]


class TestAtTheAccumulator:
    def _package(self, *events) -> TickPackage:
        return TickPackage(events=list(events), active_npc_ids=["Lydia"])

    def test_a_reported_line_is_recorded_as_before_when_nothing_says_it_is_ours(self):
        acc = EventAccumulator()
        acc.ingest(self._package(_speech("Lydia", "I am sworn to carry your burdens.")))
        assert acc._group_memory.verbatim == [{"role": "Lydia", "content": "I am sworn to carry your burdens."}]

    def test_a_reported_line_that_is_ours_is_not_recorded_again(self):
        acc = EventAccumulator()
        acc.ingest(self._package(_speech("Lydia", LINE)), is_own_line=lambda speaker, text: (speaker, text) == ("Lydia", LINE))
        assert acc._group_memory.verbatim == [] and acc._get_or_create_buffer("Lydia").dialogue_history == []

    def test_only_the_line_that_is_ours_is_skipped(self):
        acc = EventAccumulator()
        acc.ingest(self._package(_speech("Lydia", LINE), _speech("Lydia", "Watch out!")),
                   is_own_line=lambda speaker, text: text == LINE)
        assert [m["content"] for m in acc._group_memory.verbatim] == ["Watch out!"]


class TestThroughRoutes:
    @pytest.mark.asyncio
    async def test_the_report_of_a_generated_line_leaves_it_in_the_timeline_and_the_history_once(self):
        await _play(make_turn_package("Lydia, hello", ["Lydia"]), Scripted(), Frames())
        assert _timeline() == [("Lydia", LINE)] and _own_history("Lydia") == [LINE]
        await routes.ingest_tick(TickPackage(events=[_speech("Lydia", LINE)], active_npc_ids=["Lydia"]))   # the game reports it
        assert _timeline() == [("Lydia", LINE)] and _own_history("Lydia") == [LINE]

    @pytest.mark.asyncio
    async def test_the_match_ignores_case_and_punctuation_like_the_rest_of_the_dedupe(self):
        await _play(make_turn_package("Lydia, hello", ["Lydia"]), Scripted(), Frames())
        await routes.ingest_tick(TickPackage(events=[_speech("Lydia", "aye my thane")], active_npc_ids=["Lydia"]))
        assert _timeline() == [("Lydia", LINE)]

    @pytest.mark.asyncio
    async def test_the_games_own_dialogue_is_still_adopted(self):
        await _play(make_turn_package("Lydia, hello", ["Lydia"]), Scripted(), Frames())
        await routes.ingest_tick(TickPackage(events=[_speech("Lydia", "Let me carry your burdens.")], active_npc_ids=["Lydia"]))
        assert _timeline() == [("Lydia", LINE), ("Lydia", "Let me carry your burdens.")]
        assert _own_history("Lydia") == [LINE, "Let me carry your burdens."]

    @pytest.mark.asyncio
    async def test_the_same_words_said_again_after_the_window_are_a_new_line(self, monkeypatch):
        await _play(make_turn_package("Lydia, hello", ["Lydia"]), Scripted(), Frames())
        monkeypatch.setattr(routes, "DIRECTED_DEDUPE_SECONDS", 0.0)                                     # the window is over
        await routes.ingest_tick(TickPackage(events=[_speech("Lydia", LINE)], active_npc_ids=["Lydia"]))
        assert _timeline() == [("Lydia", LINE), ("Lydia", LINE)]

    @pytest.mark.asyncio
    async def test_the_prompt_has_the_line_once_in_each_record_and_never_as_news(self):
        """Once in the shared timeline, once in the speaker's own history. Not again as a `recent_events` sentence (\"Lydia said: ...\"): the
        game's report of her own line is no news to her, and everyone who needed it heard it when it was generated."""
        await _play(make_turn_package("Lydia, hello", ["Lydia"]), Scripted(), Frames())
        await routes.ingest_tick(TickPackage(events=[_speech("Lydia", LINE)], active_npc_ids=["Lydia"]))
        llm = Scripted()
        await _play(make_turn_package("Lydia, and now?", ["Lydia"]), llm, Frames())
        prompt = prompt_payload(llm.prompts["Lydia"])
        timeline = [e["content"] for e in prompt["group_context"].get("shared_recent", [])]
        history = [e["content"] for e in prompt["agents"][0]["dialogue_history"] if e["role"] == "assistant"]
        assert timeline == [LINE] and history == [LINE]
        assert not any(LINE in event for event in prompt["agents"][0].get("recent_events", []))
