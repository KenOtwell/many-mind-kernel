"""The closing line of an idle turn and the standing presence flag (Ken, 2026-12-20; measured in the Living Doc).

Pins down: the line's parts (the news ranked most pressing first, "nothing has just happened", the presence sentence, the digest on a turn
with no news); what it must not do (no line when the player has just come back, none on a player turn, none when switched off); the
presence board (set by `player_left`, cleared by `player_entered`, by hearing the player and by a session reset); and that an idle round's
prompt carries all of it while the stable message is untouched.
"""
from __future__ import annotations

import pytest

from progeny.api import routes
from progeny.src import closing_line as cl
from progeny.src import prompt_formatter as pf
from progeny.src import wakes
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import AgentBuffer, TieredMemory, TurnContext
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_turn_package, prompt_payload
from tests.test_idle_worker import IdleLLM, _fast_idle, _silent_for, news, play, reply, scene  # noqa: F401
from tests.test_round_delivery import Frames, Scripted, _play, _state  # noqa: F401

PLAYER_GONE = "Not present: Ken has left The Bannered Mare and cannot see or hear you."


def note(**kw) -> cl.AgentNote:
    return cl.AgentNote(agent_id=kw.pop("agent_id", "Hulda"), **kw)


def tail(llm: IdleLLM, agent: str) -> str:
    return llm.prompts[agent][-1]["content"].partition("\n\n")[2]


class TestTheParts:
    def test_no_news_says_so(self):
        assert cl.wake_clause([]) == "nothing has just happened."

    def test_one_item_is_the_item(self):
        assert cl.wake_clause([("hostile_seen", "A hostile Bear is in range, not known to be attacking.")]) == "A hostile Bear is in range, not known to be attacking."

    def test_several_are_ranked_danger_first_then_a_line_then_arrivals_then_the_player_leaving(self):
        wakes_ = [("player_left", "The player has left The Bannered Mare."), ("arrived", "Belethor has come near."),
                  ("spoken_to", 'Mikael said to you: "A round?"'), ("combat_started", "Fighting has broken out: Lydia, Bandit.")]
        assert cl.wake_clause(wakes_) == (
            "most pressing: Fighting has broken out: Lydia, Bandit. Also: Mikael said to you: \"A round?\" Belethor has come near. "
            "The player has left The Bannered Mare.")

    def test_the_order_within_a_rank_is_kept(self):
        got = cl.wake_clause([("hostile_seen", "A Bear."), ("hostile_near", "The Bear is closing in.")])
        assert got == "most pressing: A Bear. Also: The Bear is closing in."

    def test_the_presence_sentence_with_and_without_a_name_or_a_place(self):
        assert cl.presence_sentence("Ken", "The Bannered Mare") == PLAYER_GONE
        assert cl.presence_sentence("", "") == "Not present: The player is not here and cannot see or hear you."

    def test_how_long_ago(self):
        assert cl.age_phrase(None) == "" and cl.age_phrase(40) == "40 seconds" and cl.age_phrase(240) == "4 minutes"
        assert cl.age_phrase(7200) == "2 hours"

    def test_the_digest_has_the_task_and_the_last_line_with_its_age(self):
        n = note(task="Serving drinks to Mikael", last_line="Coming right up, Mikael.", last_age=30)
        assert cl.digest(n) == 'You are on a task: Serving drinks to Mikael. You last said, 30 seconds ago: "Coming right up, Mikael."'

    def test_the_digest_without_a_task_or_an_age(self):
        assert cl.digest(note(last_line="Evening.")) == 'You are not on a task. You last said: "Evening."'
        assert cl.digest(note()) == "You are not on a task."

    def test_a_long_last_line_is_cut(self):
        text = cl.digest(note(last_line="word " * 100))
        assert text.endswith("\u2026\"") and len(text) < 260


class TestTheLine:
    def test_one_npc_with_news_has_the_news_and_no_digest(self):
        line = cl.closing_line([note(wakes=[("hostile_seen", "A Bear.")], task="Guarding", last_line="Hello.")])
        assert line == "Right now: A Bear."

    def test_one_npc_without_news_has_the_digest(self):
        line = cl.closing_line([note(last_line="Welcome to the Bannered Mare.", last_age=40)])
        assert line == ('Right now: nothing has just happened. You are not on a task. '
                        'You last said, 40 seconds ago: "Welcome to the Bannered Mare."')

    def test_while_the_player_is_gone_it_says_so_after_the_news(self):
        line = cl.closing_line([note(wakes=[("player_left", "The player has left The Bannered Mare.")],
                                     player_name="Ken", gone_from="The Bannered Mare")])
        assert line == f"Right now: The player has left The Bannered Mare. {PLAYER_GONE}"

    def test_a_player_who_just_came_back_gets_no_line_so_a_promise_in_the_history_is_not_lost(self):
        assert cl.closing_line([note(wakes=[("player_entered", "The player has come into The Bannered Mare.")])]) == ""

    def test_in_a_batch_the_one_who_has_the_player_back_is_left_out(self):
        line = cl.closing_line([note(agent_id="Lydia", wakes=[("player_entered", "x")]),
                                note(agent_id="Hulda", wakes=[("hostile_seen", "A Bear.")])])
        assert line == "Right now: A Bear."

    def test_a_batch_names_each_npc(self):
        line = cl.closing_line([note(agent_id="Lydia", wakes=[("hostile_seen", "A Bear.")]), note(agent_id="Hulda", wakes=[("arrived", "Belethor has come near.")])])
        assert line == "Right now, for Lydia: A Bear. for Hulda: Belethor has come near."

    def test_no_notes_no_line(self):
        assert cl.closing_line([]) == ""

    def test_switched_off_no_line(self, monkeypatch):
        monkeypatch.setattr(cl, "ENABLED", False)
        assert cl.closing_line([note(wakes=[("hostile_seen", "A Bear.")])]) == ""


class TestPresenceBoard:
    def test_left_and_returned(self):
        board = wakes.PresenceBoard()
        assert board.gone_from("Lydia") is None
        board.left("Lydia", "The Bannered Mare")
        assert board.gone_from("Lydia") == "The Bannered Mare" and board.gone_from("Hulda") is None
        board.returned("Lydia")
        assert board.gone_from("Lydia") is None

    def test_an_unknown_place_is_still_gone(self):
        board = wakes.PresenceBoard()
        board.left("Lydia", "")
        assert board.gone_from("Lydia") == ""

    def test_reset_clears_everyone(self):
        board = wakes.PresenceBoard()
        board.left("Lydia", "x")
        board.reset()
        assert board.gone_from("Lydia") is None


class TestThePrompt:
    def _ctx(self, **kw):
        return TurnContext(player_input="", agent_buffers={"Hulda": AgentBuffer(agent_id="Hulda")}, active_npc_ids=["Hulda"],
                           world_events=[], session_events=[], group_memory=TieredMemory(), **kw)

    def _build(self, ctx, closing=None, idle=True, **kw):
        return pf.build_prompt(ctx, [ScheduledAgent(agent_id="Hulda", tier=0, ticks_since_last_action=1)], all_active_npc_ids=["Hulda"],
                               idle=idle, closing=closing, **kw)

    def test_the_line_goes_in_front_of_the_last_sentence(self):
        tail_ = self._build(self._ctx(), "Right now: A Bear.")[-1]["content"].partition("\n\n")[2]
        assert tail_.endswith("Right now: A Bear. Return only valid JSON matching the response format.")
        assert tail_.startswith("For each agent listed, produce a response appropriate to their tier and current situation.")

    def test_without_one_the_instruction_is_the_generic_text(self):
        assert self._build(self._ctx())[-1]["content"].endswith("\n\n" + pf.INSTRUCTION_PROMPT)

    def test_the_merged_layout_gets_it_too(self):
        msgs = self._build(self._ctx(), "Right now: A Bear.", split_stable=False)
        assert len(msgs) == 2 and "Right now: A Bear. Return only valid JSON" in msgs[-1]["content"]

    def test_the_player_status_is_in_the_fresh_layer_and_never_in_the_stable_one(self):
        gone, here = self._ctx(player_status=PLAYER_GONE), self._ctx()
        a, b = self._build(gone), self._build(here)
        assert prompt_payload(a)["group_context"]["player_status"] == PLAYER_GONE
        assert "player_status" not in prompt_payload(b)["group_context"]
        assert a[1]["content"] == b[1]["content"]        # the stable message stays byte-identical: prefix reuse is untouched

    def test_the_system_prompt_says_what_player_status_is(self):
        assert "player_status (only when the player is not here)" in pf.SYSTEM_PROMPT


class TestInAnIdleRound:
    @pytest.mark.asyncio
    async def test_the_news_ends_the_prompt(self):
        scene(["Lydia"])
        news("Lydia")
        llm = IdleLLM()
        await play(llm)
        assert tail(llm, "Lydia").endswith("Right now: A hostile Bear is in range, not known to be attacking. Return only valid JSON matching the response format.")

    @pytest.mark.asyncio
    async def test_several_wakes_come_most_pressing_first(self):
        scene(["Lydia"])
        news("Lydia", "Belethor has come near.", "arrived", "Belethor")
        news("Lydia")
        llm = IdleLLM()
        await play(llm)
        assert "most pressing: A hostile Bear is in range, not known to be attacking. Also: Belethor has come near." in tail(llm, "Lydia")

    @pytest.mark.asyncio
    async def test_a_turn_with_no_news_carries_the_task_and_the_last_line(self):
        scene(["Lydia"])
        buf = routes._accumulator._get_or_create_buffer("Lydia")
        buf.active_task = "Guarding the door"
        buf.dialogue_history.append({"role": "assistant", "content": "Welcome to the Bannered Mare."})
        _silent_for(500)
        llm = IdleLLM()
        await play(llm)
        text = tail(llm, "Lydia")
        assert "Right now: nothing has just happened. You are on a task: Guarding the door. You last said" in text
        assert '"Welcome to the Bannered Mare."' in text

    @pytest.mark.asyncio
    async def test_the_age_is_how_long_since_it_fired(self):
        scene(["Lydia"])
        buf = routes._accumulator._get_or_create_buffer("Lydia")
        buf.dialogue_history.append({"role": "assistant", "content": "Evening."})
        routes._fire_log.mark("Lydia")
        _silent_for(500)
        llm = IdleLLM()
        await play(llm)
        assert "You last said, " in tail(llm, "Lydia") and " seconds ago:" in tail(llm, "Lydia")

    @pytest.mark.asyncio
    async def test_switched_off_the_instruction_is_generic_and_no_status_is_shown(self, monkeypatch):
        monkeypatch.setattr(cl, "ENABLED", False)
        scene(["Lydia"])
        routes._presence.left("Lydia", "The Bannered Mare")
        news("Lydia")
        llm = IdleLLM()
        await play(llm)
        assert tail(llm, "Lydia") == pf.INSTRUCTION_PROMPT
        assert "player_status" not in prompt_payload(llm.prompts["Lydia"])["group_context"]


class TestThePlayerIsGone:
    def _leave(self, agent="Lydia"):
        routes._accumulator.player_name = "Ken"
        routes._apply_posting(wakes.Posting(agent, "player_left", "The Bannered Mare", "The player has left The Bannered Mare."))

    @pytest.mark.asyncio
    async def test_the_departure_is_a_standing_state_the_wake_is_not(self):
        scene(["Lydia"])
        self._leave()
        assert routes._presence.gone_from("Lydia") == "The Bannered Mare"
        llm = IdleLLM()
        await play(llm)                                      # the wake is shown and cleared here
        assert not routes._wake_board.has("Lydia") and routes._presence.gone_from("Lydia") == "The Bannered Mare"
        data = prompt_payload(llm.prompts["Lydia"])
        assert data["group_context"]["player_status"] == PLAYER_GONE          # the fresh layer
        assert f"Right now: The player has left The Bannered Mare. {PLAYER_GONE}" in tail(llm, "Lydia")   # and the line

    @pytest.mark.asyncio
    async def test_a_later_turn_with_no_wake_still_says_so(self):
        scene(["Lydia"])
        self._leave()
        await play(IdleLLM())
        _silent_for(500)
        llm = IdleLLM()
        await play(llm)                                      # the heartbeat: no news, the player still gone
        assert PLAYER_GONE in tail(llm, "Lydia") and prompt_payload(llm.prompts["Lydia"])["group_context"]["player_status"] == PLAYER_GONE

    @pytest.mark.asyncio
    async def test_an_npc_that_still_sees_him_is_told_nothing(self):
        scene(["Lydia", "Hulda"])
        self._leave("Lydia")
        news("Hulda")
        llm = IdleLLM()
        await play(llm)
        assert "player_status" not in prompt_payload(llm.prompts["Hulda"])["group_context"] and PLAYER_GONE not in tail(llm, "Hulda")

    @pytest.mark.asyncio
    async def test_coming_back_clears_it_and_the_arrival_turn_gets_no_line(self):
        scene(["Lydia"])
        self._leave()
        routes._apply_posting(wakes.Posting("Lydia", "player_entered", "The Bannered Mare", "The player has come into The Bannered Mare."))
        assert routes._presence.gone_from("Lydia") is None
        llm = IdleLLM()
        await play(llm)
        assert tail(llm, "Lydia") == pf.INSTRUCTION_PROMPT      # the promise in her history is not drowned by a line
        assert "player_status" not in prompt_payload(llm.prompts["Lydia"])["group_context"]

    @pytest.mark.asyncio
    async def test_hearing_the_player_speak_clears_it(self):
        routes._presence.left("Lydia", "The Bannered Mare")
        await _play(make_turn_package("Hello", ["Lydia"]), Scripted(), Frames())
        assert routes._presence.gone_from("Lydia") is None

    @pytest.mark.asyncio
    async def test_a_new_session_clears_it(self):
        routes._presence.left("Lydia", "The Bannered Mare")
        init = TypedEvent(event_type="init", local_ts="t", game_ts=1.0, raw_data="v")
        await routes.ingest_tick(TickPackage(events=[init], active_npc_ids=["Lydia"]))
        assert routes._presence.gone_from("Lydia") is None


class TestPlayerTurnsAreUntouched:
    @pytest.mark.asyncio
    async def test_a_player_round_keeps_the_generic_instruction(self):
        llm = Scripted()
        await _play(make_turn_package("Hello everyone", ["Lydia"]), llm, Frames())
        assert llm.prompts["Lydia"][-1]["content"].endswith("\n\n" + pf.INSTRUCTION_PROMPT)
