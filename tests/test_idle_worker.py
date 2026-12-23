"""The idle worker (Ken, 2026-12-19; wake-event build order, step 5): news and nobody has spoken.

What these pin down: who fires and how many; that the prompt is the idle framing; that lines go out as `unsolicited` frames and
nothing is sent when there is nothing to say; that SPEECH (and only speech) is gated, by who is listening and by the floor; that
the NPCs of a round hear one another; that a player's line aborts a round in flight and an idle round never starts in front of
one; and that the worker stops by itself.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from progeny.api import routes
from progeny.src import idle, round_policy
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.llm_client import GenerateResult
from progeny.src.speech_floor import SpeechFloor
from shared.schemas import SceneNpc, SceneSnapshot, ScenePlayer, TickPackage
from tests.fixtures.factories import make_info_event, prompt_payload
from tests.test_round_delivery import NOW, Frames, _patched, _state  # noqa: F401

BEAR = "A hostile Bear is in range, not known to be attacking."


class IdleLLM:
    """A stand-in for llm_client.generate that understands idle prompts (no player_input)."""

    def __init__(self, replies: dict | None = None, gate: asyncio.Event | None = None) -> None:
        self.replies = replies or {}
        self.gate = gate
        self.calls: list[str] = []
        self.prompts: dict[str, list] = {}

    async def __call__(self, messages, **kwargs):
        data = prompt_payload(messages)
        agent = data["agents"][0]["agent_id"]
        self.calls.append(agent)
        self.prompts[agent] = messages
        if self.gate is not None:
            await self.gate.wait()
        return GenerateResult(content=self.replies.get(agent, reply(agent)))


def reply(agent: str, text: str | None = None, *, actions=None, dials=None) -> str:
    entry: dict = {"agent_id": agent}
    if text:
        entry["utterance"] = text
    if actions:
        entry["actions"] = actions
    if dials:
        entry["actor_value_deltas"] = dials
    return json.dumps({"responses": [entry]})


@pytest.fixture(autouse=True)
def _fast_idle(monkeypatch):
    monkeypatch.setattr(idle, "PAUSE_SECONDS", 0.0)
    monkeypatch.setattr(idle, "COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(idle, "NPC_COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(idle, "ANSWER_PAUSE_SECONDS", 0.0)
    monkeypatch.setattr(round_policy, "ROUND_SIZE", 3)
    # These tests are about named hand-offs and who fires. With overhearing on, every unnamed line wakes the room and scripted
    # replies never run out (tests/test_overheard_speech.py covers that behaviour).
    monkeypatch.setattr(idle, "OVERHEAR", False)


def scene(active: list[str], far: tuple[str, ...] = (), *, floor_free: bool = True) -> Frames:
    """Who is present, who is far from the player, whether Falcon reports the floor free, and a sink for idle frames."""
    routes._accumulator._active_npc_ids = list(active)
    routes._accumulator._earshot_beings = {n: n in far for n in active}
    store = SpeechFloor()
    store.connected()
    store.on_floor({"free": floor_free, "since": NOW.isoformat(), "reason": "test"})
    routes._speech_floor = store
    sink = Frames()
    routes._idle_sink = sink
    return sink


def news(agent: str, text: str = BEAR, kind: str = "hostile_seen", subject: str = "Bear") -> None:
    routes._wake_board.post(agent, kind, subject, text)


async def play(llm: IdleLLM) -> bool:
    with _patched(llm):
        async with routes._round_lock:
            return await routes._play_idle_round()


def _heard(llm: IdleLLM, agent: str) -> list[dict]:
    return prompt_payload(llm.prompts[agent])["group_context"].get("shared_recent", [])


def sent(sink: Frames) -> list[tuple[str, str | None]]:
    return [(r.agent_id, r.utterance) for f in sink.frames for r in f.responses]


class TestWhoFires:
    @pytest.mark.asyncio
    async def test_an_npc_holding_news_fires_with_the_idle_prompt(self):
        sink = scene(["Lydia", "Hulda"])
        news("Lydia")
        llm = IdleLLM({"Lydia": reply("Lydia", "A bear, stay behind me.")})
        assert await play(llm) is True
        assert llm.calls == ["Lydia"]
        data = prompt_payload(llm.prompts["Lydia"])
        assert "player_input" not in data and data["agents"][0]["speaking_role"] == "idle"
        assert data["agents"][0]["wake"][0]["what"].startswith(BEAR)
        assert sent(sink) == [("Lydia", "A bear, stay behind me.")]

    @pytest.mark.asyncio
    async def test_the_news_is_answered_and_the_npc_is_marked_as_fired(self):
        scene(["Lydia"])
        news("Lydia")
        await play(IdleLLM())
        assert not routes._wake_board.has("Lydia") and routes._fire_log.since("Lydia") is not None

    @pytest.mark.asyncio
    async def test_nobody_holding_news_means_no_round_and_no_model_call(self):
        scene(["Lydia", "Hulda"])
        llm = IdleLLM()
        assert await play(llm) is False and llm.calls == []

    @pytest.mark.asyncio
    async def test_hearing_the_player_alone_is_no_reason_to_start_one(self):
        scene(["Lydia"])
        routes._wake_board.post("Lydia", "player_spoke", "Ken", "", silent=True)  # eligible for a player's round, nothing to show
        llm = IdleLLM()
        assert await play(llm) is False and llm.calls == []

    @pytest.mark.asyncio
    async def test_an_npc_that_just_fired_waits(self, monkeypatch):
        monkeypatch.setattr(idle, "NPC_COOLDOWN_SECONDS", 10.0)
        scene(["Lydia"])
        news("Lydia")
        routes._fire_log.mark("Lydia")
        llm = IdleLLM()
        assert await play(llm) is False and llm.calls == [] and routes._wake_board.has_news("Lydia")  # kept for later

    @pytest.mark.asyncio
    async def test_the_round_size_caps_how_many_start_and_the_rest_keep_their_news(self, monkeypatch):
        monkeypatch.setattr(round_policy, "ROUND_SIZE", 2)
        scene(["Lydia", "Hulda", "Mikael", "Saadia"])
        for n in ("Lydia", "Hulda", "Mikael", "Saadia"):
            news(n)
        llm = IdleLLM()
        await play(llm)
        assert len(llm.calls) == 2
        assert sum(routes._wake_board.has_news(n) for n in ("Lydia", "Hulda", "Mikael", "Saadia")) == 2

    @pytest.mark.asyncio
    async def test_a_stub_with_news_is_raised_so_it_can_see_it(self):
        scene(["Lydia"])
        news("Lydia")
        routes._scheduler.schedule = lambda *a, **k: [ScheduledAgent(agent_id="Lydia", tier=3, ticks_since_last_action=40)]
        llm = IdleLLM()
        await play(llm)
        assert prompt_payload(llm.prompts["Lydia"])["agents"][0]["tier"] == 2


class TestWhatIsSent:
    @pytest.mark.asyncio
    async def test_a_line_goes_out_as_one_unsolicited_style_frame_with_its_own_turn_id(self):
        sink = scene(["Lydia"])
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear!")}))
        assert len(sink.frames) == 1 and sink.frames[0].turn_id is not None
        assert {l.agent_id for l in routes._own_lines.pending()} == {"Lydia"}  # registered, so Falcon's settlement finds it

    @pytest.mark.asyncio
    async def test_a_round_with_nothing_to_say_sends_nothing_at_all(self):
        sink = scene(["Lydia"])
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia")}))
        assert sink.frames == [] and not routes._wake_board.has("Lydia")

    @pytest.mark.asyncio
    async def test_an_action_without_words_is_delivered(self):
        sink = scene(["Lydia"])
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", actions=[{"command": "LookAt", "target": "Bear"}])}))
        assert len(sink.frames) == 1 and sink.frames[0].responses[0].actions[0].command == "LookAt"

    @pytest.mark.asyncio
    async def test_everyone_is_cut_to_one_sentence(self):
        sink = scene(["Lydia"])
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear! Stay behind me. I will hold it.")}))
        assert sent(sink) == [("Lydia", "A bear!")]


class TestARoundIsAConversation:
    @pytest.mark.asyncio
    async def test_the_second_npc_hears_the_first(self):
        scene(["Lydia", "Hulda"])
        news("Lydia")
        news("Hulda")
        said = {"Lydia": "Everyone, get back!", "Hulda": "Mind the glasses!"}
        llm = IdleLLM({n: reply(n, t) for n, t in said.items()})
        await play(llm)
        first, second = llm.calls
        assert _heard(llm, first) == []
        assert _heard(llm, second) == [{"role": first, "content": said[first], "just_said": True}]

    @pytest.mark.asyncio
    async def test_a_line_to_a_named_listener_reaches_its_block_and_the_worker_fires_it(self):
        sink = scene(["Lydia", "Hulda"])
        news("Lydia")
        llm = IdleLLM({"Lydia": reply("Lydia", "Hulda, bar the door."), "Hulda": reply("Hulda", "Aye, barring it.")})
        with _patched(llm):
            routes._kick_idle()
            await routes._idle_task
        assert llm.calls == ["Lydia", "Hulda"]
        hulda = prompt_payload(llm.prompts["Hulda"])["agents"][0]
        assert hulda["wake"][0]["what"] == 'Lydia said to you: "Hulda, bar the door."'
        assert sent(sink) == [("Lydia", "Hulda, bar the door."), ("Hulda", "Aye, barring it.")]

    @pytest.mark.asyncio
    async def test_the_hand_offs_stop_at_the_chain_cap(self, monkeypatch):
        monkeypatch.setattr(idle, "CHAIN_MAX", 1)
        sink = scene(["Lydia", "Hulda"])
        news("Lydia")
        llm = IdleLLM({"Lydia": reply("Lydia", "Hulda, bar the door."), "Hulda": reply("Hulda", "Lydia, mind the bear.")})
        with _patched(llm):
            routes._kick_idle()
            await routes._idle_task
        assert llm.calls == ["Lydia", "Hulda"]          # one hand-off made, the answer to it is not passed on
        assert not routes._wake_board.has_news("Lydia")
        assert routes._idle_chain == 1


class TestSpeechIsGatedActionsAreNot:
    @pytest.mark.asyncio
    async def test_nobody_listening_drops_the_words_and_keeps_the_deed(self):
        sink = scene(["Lydia"], far=("Lydia",))       # far from the player and alone
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear!", actions=[{"command": "LookAt", "target": "Bear"}],
                                           dials={"Mood": 2})}))
        [resp] = [r for f in sink.frames for r in f.responses]
        assert resp.utterance is None and resp.actions[0].command == "LookAt" and resp.actor_value_deltas.Mood == 2
        assert routes._own_lines.pending() == []

    @pytest.mark.asyncio
    async def test_another_npc_in_earshot_is_a_listener_even_far_from_the_player(self):
        sink = scene(["Lydia", "Hulda"], far=("Lydia", "Hulda"))
        routes._accumulator.scene = SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0, yaw=0), npcs=[
            SceneNpc(name="Lydia", x=5000, y=0, z=0), SceneNpc(name="Hulda", x=5300, y=0, z=0)])
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "Hulda, did you hear that?")}))
        assert sent(sink) == [("Lydia", "Hulda, did you hear that?")]

    @pytest.mark.asyncio
    async def test_the_same_pair_too_far_apart_is_not(self):
        sink = scene(["Lydia", "Hulda"], far=("Lydia", "Hulda"))
        routes._accumulator.scene = SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0, yaw=0), npcs=[
            SceneNpc(name="Lydia", x=5000, y=0, z=0), SceneNpc(name="Hulda", x=9000, y=0, z=0)])
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "Is anyone there?")}))
        assert sent(sink) == []

    @pytest.mark.asyncio
    async def test_an_unlisted_world_is_not_a_reason_for_silence(self):
        sink = scene(["Lydia"])
        routes._accumulator._earshot_beings = None   # the game has never listed anyone
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear!")}))
        assert sent(sink) == [("Lydia", "A bear!")]

    @pytest.mark.asyncio
    async def test_a_busy_floor_at_the_start_drops_the_words_and_keeps_the_deed(self):
        sink = scene(["Lydia"], floor_free=False)
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear!", actions=[{"command": "LookAt", "target": "Bear"}])}))
        [resp] = [r for f in sink.frames for r in f.responses]
        assert resp.utterance is None and resp.actions[0].command == "LookAt"

    @pytest.mark.asyncio
    async def test_the_round_s_own_lines_do_not_gag_the_ones_after_them(self):
        sink = scene(["Lydia", "Hulda"])
        news("Lydia")
        news("Hulda")
        await play(IdleLLM({"Lydia": reply("Lydia", "Get back!"), "Hulda": reply("Hulda", "Mind the glasses!")}))
        assert {a for a, _ in sent(sink)} == {"Lydia", "Hulda"}


class TestThePlayerComesFirst:
    @pytest.mark.asyncio
    async def test_the_players_line_aborts_a_round_in_flight_and_nothing_is_recorded(self):
        sink = scene(["Lydia"])
        news("Lydia")
        gate = asyncio.Event()
        llm = IdleLLM({"Lydia": reply("Lydia", "A bear!")}, gate)
        with _patched(llm):
            task = asyncio.create_task(play(llm))
            for _ in range(100):
                await asyncio.sleep(0)
                if llm.calls:
                    break
            assert llm.calls == ["Lydia"] and routes._active_round is not None and routes._active_round.idle
            routes._abort_active_round()
            await task
        assert sink.frames == [] and routes._wake_board.has_news("Lydia")  # nothing said, nothing answered
        assert routes._own_lines.pending() == []

    @pytest.mark.asyncio
    async def test_it_does_not_start_in_front_of_a_waiting_player_line(self):
        scene(["Lydia"])
        news("Lydia")
        routes._players_waiting = 1
        llm = IdleLLM()
        assert await play(llm) is False and llm.calls == []


class TestTheWorker:
    @pytest.mark.asyncio
    async def test_no_sink_means_no_worker(self):
        scene(["Lydia"])
        routes._idle_sink = None
        news("Lydia")
        routes._kick_idle()
        assert routes._idle_task is None

    @pytest.mark.asyncio
    async def test_the_switch_turns_it_off(self, monkeypatch):
        monkeypatch.setattr(idle, "ENABLED", False)
        scene(["Lydia"])
        news("Lydia")
        routes._kick_idle()
        assert routes._idle_task is None

    @pytest.mark.asyncio
    async def test_it_fires_then_ends_by_itself_and_a_second_kick_starts_nothing_new(self):
        sink = scene(["Lydia"])
        news("Lydia")
        llm = IdleLLM({"Lydia": reply("Lydia", "A bear!")})
        with _patched(llm):
            routes._kick_idle()
            first = routes._idle_task
            routes._kick_idle()
            assert routes._idle_task is first
            await first
        assert sent(sink) == [("Lydia", "A bear!")] and routes._idle_task is None

    @pytest.mark.asyncio
    async def test_a_data_tick_that_posts_news_starts_it(self):
        sink = scene(["Lydia"])
        news("Lydia")
        llm = IdleLLM({"Lydia": reply("Lydia", "A bear!")})
        with _patched(llm):
            await routes.ingest_tick(TickPackage(events=[make_info_event("A cart rolls by.")], active_npc_ids=["Lydia"]))
            task = routes._idle_task
            assert task is not None
            await task
        assert sent(sink) == [("Lydia", "A bear!")]

    @pytest.mark.asyncio
    async def test_a_failing_sink_does_not_break_the_round_s_bookkeeping(self):
        sink = scene(["Lydia"])
        routes._idle_sink = Frames(fail_on=1)
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear!")}))
        assert not routes._wake_board.has("Lydia")


def _silent_for(seconds: float) -> None:
    """Make the last NPC speech `seconds` ago on the heartbeat clock."""
    routes._last_npc_speech = routes.time.monotonic() - seconds


class TestTheHeartbeat:
    @pytest.mark.asyncio
    async def test_the_first_look_starts_the_clock_and_a_session_does_not_begin_with_one(self):
        scene(["Lydia"])
        assert routes._last_npc_speech is None
        routes._kick_idle()
        assert routes._idle_task is None and routes._last_npc_speech is not None

    @pytest.mark.asyncio
    async def test_before_a_minute_of_silence_nothing_fires(self):
        scene(["Lydia"])
        _silent_for(59)
        routes._kick_idle()
        assert routes._idle_task is None

    @pytest.mark.asyncio
    async def test_after_a_minute_one_npc_gets_a_turn_with_no_news(self):
        sink = scene(["Lydia", "Hulda"])
        _silent_for(61)
        llm = IdleLLM({"Lydia": reply("Lydia", "Quiet night."), "Hulda": reply("Hulda", "Quiet night.")})
        with _patched(llm):
            routes._kick_idle()
            await routes._idle_task
        assert len(llm.calls) == 1                                     # one NPC, not a round
        data = prompt_payload(llm.prompts[llm.calls[0]])
        assert "player_input" not in data and data["agents"][0]["speaking_role"] == "idle"
        assert "wake" not in data["agents"][0]                         # nothing has happened
        assert len(sent(sink)) == 1

    @pytest.mark.asyncio
    async def test_a_silent_heartbeat_still_waits_a_full_minute_for_the_next(self):
        sink = scene(["Lydia"])
        _silent_for(61)
        llm = IdleLLM({"Lydia": reply("Lydia")})                       # says and does nothing
        with _patched(llm):
            routes._kick_idle()
            await routes._idle_task
            assert llm.calls == ["Lydia"] and routes._last_heartbeat is not None
            routes._kick_idle()
            assert routes._idle_task is None                           # not due again
        assert sink.frames == []

    @pytest.mark.asyncio
    async def test_any_npc_speech_restarts_the_silence(self):
        scene(["Lydia"])
        news("Lydia")
        _silent_for(500)
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear!")}))
        assert routes.time.monotonic() - routes._last_npc_speech < 5

    @pytest.mark.asyncio
    async def test_an_unspoken_line_does_not(self):
        scene(["Lydia"], far=("Lydia",))                               # nobody listening: the line is dropped
        news("Lydia")
        _silent_for(500)
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear!")}))
        assert routes.time.monotonic() - routes._last_npc_speech > 400

    @pytest.mark.asyncio
    async def test_the_games_own_dialogue_counts_as_speech(self):
        scene(["Lydia"])
        _silent_for(500)
        from shared.schemas import TypedEvent
        speech = TypedEvent(event_type="_speech", local_ts="t", game_ts=1.0, raw_data="Hello.",
                            parsed_data={"speaker": "Lydia", "speech": "Hello.", "listener": "Player"})
        await routes.ingest_tick(TickPackage(events=[speech], active_npc_ids=["Lydia"]))
        assert routes.time.monotonic() - routes._last_npc_speech < 5

    @pytest.mark.asyncio
    async def test_it_can_be_switched_off(self, monkeypatch):
        monkeypatch.setattr(idle, "HEARTBEAT_SECONDS", 0)
        scene(["Lydia"])
        _silent_for(5000)
        routes._kick_idle()
        assert routes._idle_task is None

    @pytest.mark.asyncio
    async def test_it_goes_to_an_npc_that_is_not_just_off_a_turn(self, monkeypatch):
        monkeypatch.setattr(idle, "NPC_COOLDOWN_SECONDS", 10.0)
        scene(["Lydia", "Hulda"])
        routes._fire_log.mark("Lydia")
        _silent_for(61)
        llm = IdleLLM()
        with _patched(llm):
            routes._kick_idle()
            await routes._idle_task
        assert llm.calls == ["Hulda"]

    @pytest.mark.asyncio
    async def test_no_link_no_heartbeat(self):
        scene(["Lydia"])
        routes._idle_sink = None
        _silent_for(500)
        routes._kick_idle()
        assert routes._idle_task is None

    @pytest.mark.asyncio
    async def test_a_new_session_starts_the_clock_again(self):
        scene(["Lydia"])
        _silent_for(500)
        routes._reset_heartbeat()
        assert routes._last_npc_speech is None and routes._last_heartbeat is None


class TestAnswerTurns:
    @pytest.mark.asyncio
    async def test_an_npc_spoken_to_answers_even_when_it_just_fired(self, monkeypatch):
        monkeypatch.setattr(idle, "NPC_COOLDOWN_SECONDS", 10.0)
        sink = scene(["Lydia", "Hulda"])
        routes._wake_board.post("Hulda", "spoken_to", "Lydia", 'Lydia said to you: "Hulda, bar the door."')
        routes._fire_log.mark("Hulda")                                    # it fired a moment ago
        llm = IdleLLM({"Hulda": reply("Hulda", "Barring it.")})
        assert await play(llm) is True and llm.calls == ["Hulda"]
        assert sent(sink) == [("Hulda", "Barring it.")]

    @pytest.mark.asyncio
    async def test_news_that_is_not_an_address_still_waits_out_the_cooldown(self, monkeypatch):
        monkeypatch.setattr(idle, "NPC_COOLDOWN_SECONDS", 10.0)
        scene(["Lydia"])
        news("Lydia")
        routes._fire_log.mark("Lydia")
        assert await play(IdleLLM()) is False

    @pytest.mark.asyncio
    async def test_the_addressed_fire_first_and_over_the_round_size(self, monkeypatch):
        monkeypatch.setattr(round_policy, "ROUND_SIZE", 2)
        scene(["Lydia", "Hulda", "Mikael", "Saadia"])
        for n in ("Lydia", "Hulda", "Mikael"):
            routes._wake_board.post(n, "spoken_to", "Saadia", f'Saadia said to you: "{n}, a word."')
        news("Saadia")
        llm = IdleLLM()
        await play(llm)
        assert sorted(llm.calls[:3]) == ["Hulda", "Lydia", "Mikael"]       # all three owed an answer, though the size is 2
        assert "Saadia" not in llm.calls                                    # no place left for the rest

    @pytest.mark.asyncio
    async def test_the_places_that_are_left_go_to_the_best_of_the_rest(self, monkeypatch):
        monkeypatch.setattr(round_policy, "ROUND_SIZE", 3)
        scene(["Lydia", "Hulda", "Mikael"])
        routes._wake_board.post("Hulda", "spoken_to", "Lydia", 'Lydia said to you: "Hulda, a word."')
        news("Lydia")
        news("Mikael")
        llm = IdleLLM()
        await play(llm)
        assert llm.calls[0] == "Hulda" and sorted(llm.calls) == ["Hulda", "Lydia", "Mikael"]

    @pytest.mark.asyncio
    async def test_the_answer_comes_after_a_short_beat_not_the_cooldown(self, monkeypatch):
        monkeypatch.setattr(idle, "PAUSE_SECONDS", 3.0)
        monkeypatch.setattr(idle, "COOLDOWN_SECONDS", 10.0)
        monkeypatch.setattr(idle, "ANSWER_PAUSE_SECONDS", 2.0)
        monkeypatch.setattr(idle, "NPC_COOLDOWN_SECONDS", 0.0)
        scene(["Lydia", "Hulda"])
        news("Lydia")
        pauses: list[float] = []

        async def fake_sleep(seconds):
            pauses.append(seconds)

        monkeypatch.setattr(routes.asyncio, "sleep", fake_sleep)
        llm = IdleLLM({"Lydia": reply("Lydia", "Hulda, bar the door."), "Hulda": reply("Hulda", "Aye.")})
        with _patched(llm):
            routes._kick_idle()
            await routes._idle_task
        assert llm.calls == ["Lydia", "Hulda"]
        assert pauses == [3.0, 2.0]        # first news: the pause; Hulda was spoken to: the beat, not the 10 s cooldown

    @pytest.mark.asyncio
    async def test_an_exchange_is_not_cut_short_by_default(self):
        assert idle.CHAIN_MAX == 0                                          # no cap unless the operator sets one
        sink = scene(["Lydia", "Hulda"])
        news("Lydia")
        turns = {"n": 0}

        class PingPong(IdleLLM):
            async def __call__(self, messages, **kwargs):
                data = prompt_payload(messages)
                agent = data["agents"][0]["agent_id"]
                other = "Hulda" if agent == "Lydia" else "Lydia"
                turns["n"] += 1
                self.calls.append(agent)
                self.prompts[agent] = messages
                text = f"{other}, your turn." if turns["n"] < 6 else "That will do."
                return GenerateResult(content=reply(agent, text))

        llm = PingPong()
        with _patched(llm):
            routes._kick_idle()
            await routes._idle_task
        assert llm.calls == ["Lydia", "Hulda", "Lydia", "Hulda", "Lydia", "Hulda"]   # six turns, each answered
        assert [a for a, _ in sent(sink)] == llm.calls


class TestOwnLinesStillPending:
    """Falcon calls the floor busy only once the GAME takes a line, so a line it has queued reads as "free". Progeny's own
    unsettled lines are what says one is still on its way."""

    def _pending(self, agent="Lydia"):
        from uuid import uuid4
        routes._own_lines.register(uuid4(), agent, "Stay close.", game_ts=1.0)

    @pytest.mark.asyncio
    async def test_news_waits_while_an_earlier_line_is_unsettled(self):
        scene(["Lydia", "Hulda"])
        self._pending("Lydia")
        news("Hulda")
        llm = IdleLLM({"Hulda": reply("Hulda", "A bear!")})
        assert await play(llm) is False and llm.calls == [] and routes._wake_board.has_news("Hulda")
        routes._own_lines.give_up("test")                       # the line settled (or was given up): the round goes ahead
        assert await play(llm) is True and llm.calls == ["Hulda"]

    @pytest.mark.asyncio
    async def test_the_heartbeat_waits_too(self):
        scene(["Lydia", "Hulda"])
        self._pending("Lydia")
        _silent_for(500)
        llm = IdleLLM()
        assert await play(llm) is False and llm.calls == []

    @pytest.mark.asyncio
    async def test_an_npc_spoken_to_still_answers_and_the_rest_wait(self):
        sink = scene(["Lydia", "Hulda", "Mikael"])
        self._pending("Lydia")
        routes._wake_board.post("Hulda", "spoken_to", "Lydia", 'Lydia said to you: "Hulda, a word."')
        news("Mikael")
        llm = IdleLLM({"Hulda": reply("Hulda", "Yes?")})
        assert await play(llm) is True
        assert llm.calls == ["Hulda"] and routes._wake_board.has_news("Mikael")      # Mikael's news keeps
        assert sent(sink) == [("Hulda", "Yes?")]

    @pytest.mark.asyncio
    async def test_a_line_that_never_settles_is_given_up_in_time_and_does_not_block_for_ever(self):
        scene(["Hulda"])
        news("Hulda")
        clock = [0.0]
        from progeny.src.line_ledger import LineLedger
        routes._own_lines = LineLedger(clock=lambda: clock[0])
        from uuid import uuid4
        routes._own_lines.register(uuid4(), "Lydia", "Stay close.", game_ts=1.0)
        llm = IdleLLM()
        assert await play(llm) is False
        clock[0] += 300.0                                       # long past its estimated end and the grace
        assert await play(llm) is True


class TestNpcsTheGameNoLongerLists:
    """Falcon's registry never removes an NPC until the session resets; the game's `infonpc` lists say who is still here."""

    @pytest.mark.asyncio
    async def test_an_absent_npc_with_news_is_not_fired(self):
        scene(["Lydia", "Hulda"])
        routes._accumulator._unlisted = {"Hulda": 3, "Lydia": 0}
        news("Hulda")
        llm = IdleLLM()
        assert await play(llm) is False and llm.calls == []

    @pytest.mark.asyncio
    async def test_it_has_a_turn_again_once_a_list_shows_it(self):
        scene(["Hulda"])
        routes._accumulator._unlisted = {"Hulda": 3}
        news("Hulda")
        assert await play(IdleLLM()) is False
        routes._accumulator._unlisted["Hulda"] = 0
        assert await play(IdleLLM()) is True

    @pytest.mark.asyncio
    async def test_the_heartbeat_does_not_go_to_an_absent_npc(self):
        scene(["Lydia", "Hulda"])
        routes._accumulator._unlisted = {"Lydia": 5, "Hulda": 0}
        _silent_for(500)
        llm = IdleLLM()
        await play(llm)
        assert llm.calls == ["Hulda"]

    @pytest.mark.asyncio
    async def test_no_heartbeat_when_everyone_registered_is_absent(self):
        scene(["Lydia"])
        routes._accumulator._unlisted = {"Lydia": 5}
        _silent_for(500)
        routes._kick_idle()
        assert routes._idle_task is None

    @pytest.mark.asyncio
    async def test_an_absent_npc_is_not_in_the_idle_prompts_scene(self):
        scene(["Lydia", "Hulda"])
        routes._accumulator._unlisted = {"Hulda": 4}
        news("Lydia")
        llm = IdleLLM()
        await play(llm)
        assert prompt_payload(llm.prompts["Lydia"])["group_context"]["present_npcs"] == ["Lydia"]

    @pytest.mark.asyncio
    async def test_a_line_naming_an_absent_npc_wakes_nobody(self):
        scene(["Lydia", "Hulda"])
        routes._accumulator._unlisted = {"Hulda": 4}
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "Hulda, bar the door.")}))
        assert not routes._wake_board.has_news("Hulda")

    @pytest.mark.asyncio
    async def test_before_any_list_nobody_is_absent(self):
        scene(["Lydia"])
        routes._accumulator._earshot_beings = None
        routes._accumulator._unlisted = {"Lydia": 9}
        assert routes._accumulator.absent_npcs() == frozenset()


class TestOverTheWebSocket:
    def test_the_link_registers_the_sink_and_idle_lines_arrive_as_unsolicited_frames(self, monkeypatch):
        from starlette.testclient import TestClient
        from progeny.api.server import app
        monkeypatch.setattr(idle, "PAUSE_SECONDS", 0.0)
        llm = IdleLLM({"Lydia": reply("Lydia", "A bear!")})
        assert routes._idle_sink is None
        with _patched(llm), TestClient(app).websocket_connect("/ws") as ws:
            assert routes._idle_sink is not None
            ws.send_json({"type": "floor", "data": {"free": True, "since": NOW.isoformat(), "reason": "connect"}})
            routes._wake_board.post("Lydia", "hostile_seen", "Bear", BEAR)
            pkg = TickPackage(events=[make_info_event("A cart rolls by.")], active_npc_ids=["Lydia"])
            ws.send_json({"type": "tick", "data": pkg.model_dump(mode="json")})
            frames = [ws.receive_json(), ws.receive_json()]
            kinds = sorted(f["type"] for f in frames)
            assert kinds == ["ack", "unsolicited"]
            unsolicited = next(f for f in frames if f["type"] == "unsolicited")["data"]
            assert unsolicited["responses"][0]["agent_id"] == "Lydia" and unsolicited["responses"][0]["utterance"] == "A bear!"
        assert routes._idle_sink is None  # the link closed: nowhere to speak
