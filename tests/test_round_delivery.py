"""A player's turn is a round of NPCs fired one at a time, each delivered as its own frame (queue Phase 2, step A).

What these pin down:
  - the NPCs fire one after another, the addressee first, and nobody is skipped;
  - each NPC's result goes to the frame sink the moment it is ready (`final` only on the last group's frame);
  - the frame contract with Falcon: no empty frame after real ones, one empty `final` frame when nobody had
    anything to deliver;
  - the pipeline lock is free while the model generates, so data ticks are handled meanwhile, and a second
    player line waits for the round in flight instead of interleaving with it;
  - a sink that fails does not stop the round (the state it changes must stay consistent);
  - the lines of a round share one turn_id (how Falcon names them in its settlements).
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from mindcore.harmonic_buffer import HarmonicState
from progeny.api import routes
from progeny.src.agent_scheduler import AgentScheduler
from progeny.src.event_accumulator import EventAccumulator
from progeny.src.game_clock import GameClock
from progeny.src.line_ledger import LineLedger
from progeny.src import prompt_formatter
from progeny.src.llm_client import GenerateResult, LLMError
from progeny.src.speech_floor import SpeechFloor
from shared.schemas import ActorValueDeltas, AckResponse, AgentResponse, TickPackage, TurnResponse
from tests.fixtures.factories import make_info_event, make_turn_package, prompt_payload

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
LINE = "Aye, my Thane."


def _reply(agent: str, text: str = LINE) -> str:
    return json.dumps({"responses": [{"agent_id": agent, "utterance": text}]})


def _silent(agent: str) -> str:
    return json.dumps({"responses": [{"agent_id": agent}]})


class Scripted:
    """A stand-in for llm_client.generate: one reply per NPC, with a record of what it was asked and when."""

    def __init__(self, replies: dict | None = None, gate: asyncio.Event | None = None) -> None:
        self.replies = replies or {}
        self.gate = gate
        self.calls: list[tuple[str, str]] = []   # (player's words, agent) in the order they were asked
        self.prompts: dict[str, list] = {}       # agent -> the messages it was given
        self.active = 0
        self.peak = 0
        self.lock_held_while_generating: list[bool] = []
        self.entered = asyncio.Event()

    async def __call__(self, messages, **kwargs):
        data = prompt_payload(messages)
        agent = data["agents"][0]["agent_id"]
        self.calls.append((data["player_input"]["text"], agent))
        self.prompts[agent] = messages
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.lock_held_while_generating.append(routes._pipeline_lock.locked())
        self.entered.set()
        try:
            if self.gate is not None:
                await self.gate.wait()
            reply = self.replies.get(agent, _reply(agent))
            if isinstance(reply, Exception):
                raise reply
            return GenerateResult(content=reply)
        finally:
            self.active -= 1


class Frames:
    """A frame sink that keeps what it is given."""

    def __init__(self, fail_on: int | None = None) -> None:
        self.frames: list[TurnResponse] = []
        self.attempts = 0
        self._fail_on = fail_on

    async def __call__(self, frame: TurnResponse) -> None:
        self.attempts += 1
        if self._fail_on is not None and self.attempts == self._fail_on:
            raise RuntimeError("socket closed")
        self.frames.append(frame)

    def agents(self) -> list[list[str]]:
        return [[r.agent_id for r in f.responses] for f in self.frames]

    def finals(self) -> list[bool]:
        return [f.final for f in self.frames]


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    monkeypatch.setattr(routes, "_accumulator", EventAccumulator())
    monkeypatch.setattr(routes, "_scheduler", AgentScheduler())
    monkeypatch.setattr(routes, "_reminding_queue", {})
    monkeypatch.setattr(routes, "_game_clock", GameClock())
    monkeypatch.setattr(routes, "_own_lines", LineLedger())
    monkeypatch.setattr(routes, "_harmonic_state", HarmonicState())
    monkeypatch.setattr(routes, "_speech_floor", SpeechFloor())  # no link: lines are remembered at once
    monkeypatch.setattr(routes, "_pipeline_lock", asyncio.Lock())  # a lock binds to the loop it first waits on
    monkeypatch.setattr(routes, "_round_lock", asyncio.Lock())
    monkeypatch.setattr(routes, "_write_utterance_memory", AsyncMock(return_value=None))
    routes._lineage.reset()


def _patched(llm: Scripted):
    """Replace llm_client.generate with the script. (patch awaits a side effect only if it is a plain
    coroutine function, which a callable instance is not, hence the wrapper.)"""
    async def generate(messages, **kwargs):
        return await llm(messages, **kwargs)
    return patch("progeny.src.llm_client.generate", side_effect=generate)


async def _play(pkg: TickPackage, llm: Scripted, sink: Frames | None = None):
    with _patched(llm):
        return await routes.ingest_tick(pkg, emit=sink)


class TestOneNpcAtATime:
    @pytest.mark.asyncio
    async def test_each_npc_is_delivered_as_its_own_frame_addressee_first(self):
        llm, sink = Scripted(), Frames()
        await _play(make_turn_package("Ysolda, what do you sell?", ["Lydia", "Belethor", "Ysolda"]), llm, sink)
        assert sink.agents() == [["Ysolda"], ["Lydia"], ["Belethor"]]
        assert sink.finals() == [False, False, True]  # only the last group's frame is final
        assert len({f.tick_id for f in sink.frames}) == 1 and len({f.turn_id for f in sink.frames}) == 1

    @pytest.mark.asyncio
    async def test_a_group_address_keeps_the_roster_order(self):
        llm, sink = Scripted(), Frames()
        await _play(make_turn_package("Hello everyone!", ["Lydia", "Belethor", "Ysolda"]), llm, sink)
        assert sink.agents() == [["Lydia"], ["Belethor"], ["Ysolda"]]

    @pytest.mark.asyncio
    async def test_they_fire_one_at_a_time_and_nobody_is_skipped(self):
        llm = Scripted()
        await _play(make_turn_package("Belethor, a word.", ["Lydia", "Belethor", "Ysolda"]), llm, Frames())
        assert llm.peak == 1
        assert [agent for _, agent in llm.calls] == ["Belethor", "Lydia", "Ysolda"]

    @pytest.mark.asyncio
    async def test_the_http_path_returns_everything_merged_with_the_addressee_first(self):
        llm = Scripted()
        merged = await _play(make_turn_package("Ysolda, what do you sell?", ["Lydia", "Belethor", "Ysolda"]), llm)
        assert isinstance(merged, TurnResponse)
        assert [r.agent_id for r in merged.responses] == ["Ysolda", "Lydia", "Belethor"]
        assert merged.model_used == "llama.cpp"

    @pytest.mark.asyncio
    async def test_a_frame_goes_out_before_the_next_npc_is_asked(self):
        """The addressee's line must not wait for the bystanders' generation."""
        seen_when_asked: dict[str, int] = {}
        sink = Frames()

        class Watching(Scripted):
            async def __call__(self, messages, **kwargs):
                agent = prompt_payload(messages)["agents"][0]["agent_id"]
                seen_when_asked[agent] = len(sink.frames)
                return await super().__call__(messages, **kwargs)

        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), Watching(), sink)
        assert seen_when_asked == {"Lydia": 0, "Belethor": 1}

    @pytest.mark.asyncio
    async def test_the_second_npc_sees_what_the_first_just_said(self, monkeypatch):
        """Prompts are built at fire time: with lines remembered at once, the next NPC's prompt has the last one's."""
        # The first emotional update from a zero buffer reads as a spike, and under crisis the prompt drops the
        # shared recent history on purpose (tactical focus). Pin the scene to calm so this tests the timing.
        monkeypatch.setattr(prompt_formatter, "_urgency", lambda deltas: 0.0)
        llm = Scripted(replies={"Lydia": _reply("Lydia", "Draw your blade, Belethor!")})
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, Frames())
        belethor_scene = json.dumps(prompt_payload(llm.prompts["Belethor"])["group_context"])
        lydia_scene = json.dumps(prompt_payload(llm.prompts["Lydia"])["group_context"])
        assert "Draw your blade, Belethor!" in belethor_scene
        assert "Draw your blade, Belethor!" not in lydia_scene


class TestTheFrameContract:
    @pytest.mark.asyncio
    async def test_nobody_speaking_sends_one_empty_final_frame(self):
        llm, sink = Scripted({"Lydia": _silent("Lydia"), "Belethor": _silent("Belethor")}), Frames()
        await _play(make_turn_package("Hello everyone!", ["Lydia", "Belethor"]), llm, sink)
        assert len(sink.frames) == 1
        assert sink.frames[0].responses == [] and sink.frames[0].final is True

    @pytest.mark.asyncio
    async def test_no_empty_frame_follows_real_ones(self):
        llm, sink = Scripted({"Belethor": _silent("Belethor")}), Frames()
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, sink)
        assert sink.agents() == [["Lydia"]]  # the silent bystander adds nothing, not even an empty frame

    @pytest.mark.asyncio
    async def test_a_silent_addressee_does_not_hold_back_a_bystander_who_speaks(self):
        llm, sink = Scripted({"Lydia": _silent("Lydia")}), Frames()
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, sink)
        assert sink.agents() == [["Belethor"]] and sink.finals() == [True]

    @pytest.mark.asyncio
    async def test_an_llm_error_for_the_addressee_does_not_stop_the_others(self):
        llm, sink = Scripted({"Lydia": LLMError("down")}), Frames()
        merged = await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, sink)
        assert sink.agents() == [["Belethor"]]
        assert merged.model_used == "llama.cpp"  # one of the two worked

    @pytest.mark.asyncio
    async def test_every_group_failing_still_ends_with_one_empty_final_frame(self):
        llm, sink = Scripted({"Lydia": LLMError("down")}), Frames()
        merged = await _play(make_turn_package("Help!", ["Lydia"]), llm, sink)
        assert len(sink.frames) == 1 and sink.frames[0].responses == [] and sink.frames[0].final is True
        assert merged.model_used == "error"

    @pytest.mark.asyncio
    async def test_no_one_to_schedule_sends_one_empty_frame(self):
        sink = Frames()
        merged = await _play(make_turn_package("Anyone there?", []), Scripted(), sink)
        assert len(sink.frames) == 1 and sink.frames[0].responses == [] and sink.frames[0].final is True
        assert merged.model_used == "none"

    @pytest.mark.asyncio
    async def test_a_dial_only_npc_has_something_to_deliver(self):
        dials = json.dumps({"responses": [{"agent_id": "Belethor", "actor_value_deltas": {"Mood": 3}}]})
        llm, sink = Scripted({"Lydia": _silent("Lydia"), "Belethor": dials}), Frames()
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, sink)
        assert sink.agents() == [["Belethor"]]

    def test_has_output(self):
        assert not routes._has_output(AgentResponse(agent_id="A"))
        assert not routes._has_output(AgentResponse(agent_id="A", actor_value_deltas=ActorValueDeltas()))
        assert routes._has_output(AgentResponse(agent_id="A", utterance="Hm."))
        assert routes._has_output(AgentResponse(agent_id="A", actor_value_deltas=ActorValueDeltas(Mood=2)))


class TestTheLockIsFreeWhileTheModelGenerates:
    @pytest.mark.asyncio
    async def test_the_pipeline_lock_is_not_held_across_a_generation(self):
        llm = Scripted()
        await _play(make_turn_package("Hello everyone!", ["Lydia", "Belethor"]), llm, Frames())
        assert llm.lock_held_while_generating == [False, False]

    @pytest.mark.asyncio
    async def test_a_data_tick_is_handled_while_an_npc_is_generating(self):
        gate = asyncio.Event()
        llm = Scripted(gate=gate)
        data_tick = TickPackage(events=[make_info_event("A cart rolls by.")], active_npc_ids=["Lydia", "Belethor"])
        with _patched(llm):
            round_task = asyncio.create_task(
                routes.ingest_tick(make_turn_package("Hello everyone!", ["Lydia", "Belethor"]), emit=Frames()))
            await asyncio.wait_for(llm.entered.wait(), 2)
            ack = await asyncio.wait_for(routes.ingest_tick(data_tick), 2)  # would hang if the round held the lock
            assert isinstance(ack, AckResponse)
            assert not round_task.done()
            gate.set()
            await asyncio.wait_for(round_task, 5)

    @pytest.mark.asyncio
    async def test_a_second_player_line_never_overlaps_the_round_it_aborts(self):
        """The second line aborts the first round, and its own round starts only once the first has wound down."""
        gate = asyncio.Event()
        llm = Scripted(gate=gate)
        with _patched(llm):
            first = asyncio.create_task(
                routes.ingest_tick(make_turn_package("Lydia, first.", ["Lydia", "Belethor"]), emit=Frames()))
            await asyncio.wait_for(llm.entered.wait(), 2)
            second = asyncio.create_task(
                routes.ingest_tick(make_turn_package("Lydia, second.", ["Lydia", "Belethor"]), emit=Frames()))
            await asyncio.sleep(0.05)
            gate.set()
            await asyncio.wait_for(asyncio.gather(first, second), 5)
        # The first round's Belethor was never asked: the player had already spoken again.
        assert llm.calls == [("Lydia, first.", "Lydia"),
                             ("Lydia, second.", "Lydia"), ("Lydia, second.", "Belethor")]
        assert llm.peak == 1


class TestAFailingSink:
    @pytest.mark.asyncio
    async def test_a_sink_that_fails_does_not_stop_the_round(self):
        llm, sink = Scripted(), Frames(fail_on=1)
        merged = await _play(make_turn_package("Hello everyone!", ["Lydia", "Belethor", "Ysolda"]), llm, sink)
        assert [agent for _, agent in llm.calls] == ["Lydia", "Belethor", "Ysolda"]  # all still ran
        assert [r.agent_id for r in merged.responses] == ["Lydia", "Belethor", "Ysolda"]
        assert sink.attempts == 1  # and the dead sink was not tried again
        # The round's bookkeeping happened: every NPC's line was remembered.
        said = [e["content"] for e in routes._accumulator._group_memory.verbatim]
        assert said == [LINE, LINE, LINE]


class TestLinesOfARound:
    @pytest.mark.asyncio
    async def test_they_share_the_rounds_turn_id_and_are_registered_when_falcon_reports(self):
        store = SpeechFloor()
        store.connected()
        store.on_floor({"free": True, "since": NOW.isoformat(), "reason": "lines finished"})
        routes._speech_floor = store
        llm, sink = Scripted(), Frames()
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, sink)
        pending = routes._own_lines.pending()
        assert [(line.agent_id, str(line.turn_id)) for line in pending] == [
            ("Lydia", str(sink.frames[0].turn_id)), ("Belethor", str(sink.frames[0].turn_id))]
        assert routes._accumulator._group_memory.verbatim == []  # intended, not yet remembered


class TestOverTheWebSocket:
    """The frames Falcon actually receives, through the /ws handler."""

    @staticmethod
    def _send_tick(ws, pkg: TickPackage) -> None:
        ws.send_json({"type": "tick", "data": pkg.model_dump(mode="json")})

    def test_a_player_turn_arrives_as_one_frame_per_npc_and_a_data_tick_gets_its_ack(self):
        from starlette.testclient import TestClient
        from progeny.api.server import app
        llm = Scripted()
        pkg = make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"])
        with _patched(llm), TestClient(app).websocket_connect("/ws") as ws:
            self._send_tick(ws, pkg)
            first, second = ws.receive_json(), ws.receive_json()
            assert [f["type"] for f in (first, second)] == ["turn_response", "turn_response"]
            assert [f["data"]["responses"][0]["agent_id"] for f in (first, second)] == ["Lydia", "Belethor"]
            assert [f["data"]["final"] for f in (first, second)] == [False, True]
            assert first["data"]["tick_id"] == second["data"]["tick_id"] == str(pkg.tick_id)
            assert first["data"]["turn_id"] == second["data"]["turn_id"]

            self._send_tick(ws, TickPackage(events=[make_info_event("A cart rolls by.")],
                                            active_npc_ids=["Lydia", "Belethor"]))
            ack = ws.receive_json()
            assert ack["type"] == "ack"

    def test_a_round_nobody_speaks_in_is_one_empty_final_frame(self):
        from starlette.testclient import TestClient
        from progeny.api.server import app
        llm = Scripted({"Lydia": _silent("Lydia"), "Belethor": _silent("Belethor")})
        with _patched(llm), TestClient(app).websocket_connect("/ws") as ws:
            self._send_tick(ws, make_turn_package("Hello everyone!", ["Lydia", "Belethor"]))
            frame = ws.receive_json()
            assert frame["type"] == "turn_response"
            assert frame["data"]["responses"] == [] and frame["data"]["final"] is True

    def test_floor_and_settlement_frames_are_taken_between_ticks(self):
        from starlette.testclient import TestClient
        from progeny.api.server import app
        llm = Scripted()
        with _patched(llm), TestClient(app).websocket_connect("/ws") as ws:
            ws.send_json({"type": "floor", "data": {"free": True, "since": NOW.isoformat(), "reason": "connect"}})
            self._send_tick(ws, make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]))
            first, second = ws.receive_json(), ws.receive_json()
            # Falcon is reporting, so the two lines are intended, not remembered yet; both are registered.
            assert {line.agent_id for line in routes._own_lines.pending()} == {"Lydia", "Belethor"}
            assert routes._speech_floor.known and routes._accumulator._group_memory.verbatim == []
            ws.send_json({"type": "settlement", "data": {
                "turn_id": first["data"]["turn_id"], "agent_id": "Lydia", "status": "played", "fraction": 1.0,
                "spoken_text": LINE, "basis": "text", "delivered_at": NOW.isoformat(), "settled_at": NOW.isoformat()}})
            ws.send_json({"type": "heartbeat"})
            assert ws.receive_json() == {"type": "heartbeat"}  # the settlement before it was handled in order
            assert [l.status for l in routes._own_lines.all()] == ["played", "pending"]
