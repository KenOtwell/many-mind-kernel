"""The NPCs of a round hear each other (Ken, 2026-12-19): a conversation, not serial monologues.

When Falcon is reporting playback, an NPC's line is only INTENDED when it is generated: it is remembered once Falcon settles
it. The NPCs fired after it would never see it. So the round keeps the lines said so far (`_Round.said`) and shows them to the
later NPCs in `shared_recent`, marked `just_said`. This changes those prompts only: what anyone remembers still waits for the
settlement, so an interrupted line can still be said again.
"""
from __future__ import annotations

import json

import pytest

from progeny.api import routes
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import AgentBuffer, TieredMemory, TurnContext
from progeny.src.prompt_formatter import SYSTEM_PROMPT, build_prompt
from progeny.src.speech_floor import SpeechFloor
from tests.fixtures.factories import make_turn_package, prompt_payload
from tests.test_round_delivery import NOW, Frames, Scripted, _patched, _play, _reply, _silent, _state  # noqa: F401

LYDIA_SAYS = "Stay close, Belethor."


def _falcon_reporting() -> None:
    store = SpeechFloor()
    store.connected()
    store.on_floor({"free": True, "since": NOW.isoformat(), "reason": "lines finished"})
    routes._speech_floor = store


def _recent(llm: Scripted, agent: str) -> list[dict]:
    return prompt_payload(llm.prompts[agent])["group_context"].get("shared_recent", [])


class TestInARound:
    @pytest.mark.asyncio
    async def test_the_second_npc_hears_what_the_first_has_decided_to_say(self):
        _falcon_reporting()
        llm = Scripted({"Lydia": _reply("Lydia", LYDIA_SAYS)})
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, Frames())
        assert _recent(llm, "Lydia") == []  # the first has nobody to hear
        assert _recent(llm, "Belethor") == [{"role": "Lydia", "content": LYDIA_SAYS, "just_said": True}]

    @pytest.mark.asyncio
    async def test_the_third_hears_both(self):
        _falcon_reporting()
        llm = Scripted({"Lydia": _reply("Lydia", LYDIA_SAYS), "Belethor": _reply("Belethor", "Mind the prices.")})
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor", "Ysolda"]), llm, Frames())
        assert [(l["role"], l["just_said"]) for l in _recent(llm, "Ysolda")] == [("Lydia", True), ("Belethor", True)]

    @pytest.mark.asyncio
    async def test_it_is_for_the_prompt_only_memory_still_waits_for_falcon(self):
        _falcon_reporting()
        llm = Scripted({"Lydia": _reply("Lydia", LYDIA_SAYS)})
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, Frames())
        assert routes._accumulator._group_memory.verbatim == []          # nothing remembered yet
        assert {l.agent_id for l in routes._own_lines.pending()} == {"Lydia", "Belethor"}

    @pytest.mark.asyncio
    async def test_a_silent_first_npc_leaves_nothing_to_hear(self):
        _falcon_reporting()
        llm = Scripted({"Lydia": _silent("Lydia")})
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, Frames())
        assert _recent(llm, "Belethor") == []

    @pytest.mark.asyncio
    async def test_the_next_round_does_not_carry_them(self):
        _falcon_reporting()
        llm = Scripted({"Lydia": _reply("Lydia", LYDIA_SAYS)})
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, Frames())
        routes._own_lines.give_up("test")  # nothing settled: the lines are unknown and not remembered
        llm2 = Scripted({"Lydia": _silent("Lydia"), "Belethor": _silent("Belethor")})
        await _play(make_turn_package("Lydia, anything?", ["Lydia", "Belethor"]), llm2, Frames())
        assert not any(l.get("just_said") for l in _recent(llm2, "Lydia") + _recent(llm2, "Belethor"))

    @pytest.mark.asyncio
    async def test_without_falcon_the_line_is_in_the_timeline_too_and_is_shown_once(self):
        llm = Scripted({"Lydia": _reply("Lydia", LYDIA_SAYS)})  # the fixture's floor has no link: recorded at once
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, Frames())
        assert _recent(llm, "Belethor") == [{"role": "Lydia", "content": LYDIA_SAYS, "just_said": True}]
        assert routes._accumulator._group_memory.verbatim[0] == {"role": "Lydia", "content": LYDIA_SAYS}


IDS = ["Lydia", "Belethor"]
ROSTER = [ScheduledAgent(agent_id="Belethor", tier=0, ticks_since_last_action=0)]
LINES = [{"role": "Lydia", "content": LYDIA_SAYS}]


def _ctx(verbatim: list[dict] | None = None) -> TurnContext:
    return TurnContext(player_input="hi", agent_buffers={n: AgentBuffer(agent_id=n) for n in IDS}, active_npc_ids=IDS,
                       world_events=[], session_events=[], group_memory=TieredMemory(verbatim=list(verbatim or [])))


class TestInThePrompt:
    def test_the_lines_come_last_and_are_marked(self):
        old = [{"role": "Belethor", "content": "Welcome."}]
        data = prompt_payload(build_prompt(_ctx(old), ROSTER, all_active_npc_ids=IDS, round_lines=LINES))
        assert data["group_context"]["shared_recent"] == [
            {"role": "Belethor", "content": "Welcome."}, {"role": "Lydia", "content": LYDIA_SAYS, "just_said": True}]

    def test_the_input_lines_are_not_changed(self):
        lines = [dict(l) for l in LINES]
        build_prompt(_ctx(), ROSTER, all_active_npc_ids=IDS, round_lines=lines)
        assert lines == LINES

    def test_both_layouts_carry_them(self):
        for split in (True, False):
            data = prompt_payload(build_prompt(_ctx(), ROSTER, all_active_npc_ids=IDS, round_lines=LINES,
                                               split_stable=split))
            assert data["group_context"]["shared_recent"][-1]["just_said"] is True

    def test_at_most_ten_entries_and_the_newest_survive(self):
        old = [{"role": "Belethor", "content": f"old {i}"} for i in range(10)]
        recent = prompt_payload(build_prompt(_ctx(old), ROSTER, all_active_npc_ids=IDS,
                                             round_lines=LINES))["group_context"]["shared_recent"]
        assert len(recent) == 10 and recent[-1]["content"] == LYDIA_SAYS and recent[0]["content"] == "old 1"

    def test_a_crisis_drops_the_old_history_but_not_what_is_being_said_now(self):
        from mindcore.harmonic_buffer import EmotionalDelta
        crisis = {"Belethor": EmotionalDelta(semagram=[0.0] * 9, delta=[0.0] * 9, curvature=0.8, snap=0.5,
                                             coherence=0.3, lambda_t=0.9)}
        old = [{"role": "Belethor", "content": "old news"}]
        data = prompt_payload(build_prompt(_ctx(old), ROSTER, all_active_npc_ids=IDS, round_lines=LINES,
                                           emotional_deltas=crisis))
        assert [l["content"] for l in data["group_context"]["shared_recent"]] == [LYDIA_SAYS]

    def test_without_round_lines_nothing_changes(self):
        old = [{"role": "Belethor", "content": "Welcome."}]
        a = build_prompt(_ctx(old), ROSTER, all_active_npc_ids=IDS)
        b = build_prompt(_ctx(old), ROSTER, all_active_npc_ids=IDS, round_lines=[])
        assert a == b
        assert prompt_payload(a)["group_context"]["shared_recent"] == old

    def test_a_line_already_in_the_timeline_is_shown_once_as_just_said(self):
        old = [{"role": "Belethor", "content": "Welcome."}, {"role": "Lydia", "content": LYDIA_SAYS}]
        data = prompt_payload(build_prompt(_ctx(old), ROSTER, all_active_npc_ids=IDS, round_lines=LINES))
        assert data["group_context"]["shared_recent"] == [
            {"role": "Belethor", "content": "Welcome."}, {"role": "Lydia", "content": LYDIA_SAYS, "just_said": True}]

    def test_the_system_prompt_says_what_just_said_means(self):
        assert "just_said" in SYSTEM_PROMPT and "answer it or let it pass" in SYSTEM_PROMPT
