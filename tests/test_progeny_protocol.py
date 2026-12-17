"""Falcon's WebSocket client to Progeny: frame routing, the disconnect hook, and send_frame."""
from __future__ import annotations

import json
from uuid import uuid4

import pytest

from falcon.src import progeny_protocol as pp
from shared.schemas import AgentResponse, TurnResponse


class FakeWs:
    """An async-iterable connection that yields scripted frames, then ends (a dropped link)."""

    def __init__(self, frames, fail_send: bool = False):
        self._frames = [f if isinstance(f, str) else json.dumps(f) for f in frames]
        self.sent: list[dict] = []
        self.fail_send = fail_send

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._frames:
            raise StopAsyncIteration
        return self._frames.pop(0)

    async def send(self, text):
        if self.fail_send:
            raise RuntimeError("boom")
        self.sent.append(json.loads(text))


def _turn_frame(frame_type: str, *agents: str, final: bool = True) -> dict:
    turn = TurnResponse(
        tick_id=uuid4(), final=final,
        responses=[AgentResponse(agent_id=a, utterance=f"{a} speaks.") for a in agents],
    )
    return {"type": frame_type, "data": turn.model_dump(mode="json")}


@pytest.fixture(autouse=True)
def fresh_module(monkeypatch):
    monkeypatch.setattr(pp, "_ws", None)
    monkeypatch.setattr(pp, "_closing", True)  # no reconnect task is started when the loop ends
    monkeypatch.setattr(pp, "_on_turn_response", None)
    monkeypatch.setattr(pp, "_on_unsolicited", None)
    monkeypatch.setattr(pp, "_on_disconnect", None)


class TestReceiveLoop:
    async def test_turn_response_and_unsolicited_frames_go_to_their_own_callbacks(self, monkeypatch):
        answers, unsolicited = [], []

        async def on_turn(turn):
            answers.append(turn)

        async def on_unsolicited(turn):
            unsolicited.append(turn)

        monkeypatch.setattr(pp, "_on_turn_response", on_turn)
        monkeypatch.setattr(pp, "_on_unsolicited", on_unsolicited)
        monkeypatch.setattr(pp, "_ws", FakeWs([
            _turn_frame("turn_response", "Lydia", final=False),
            _turn_frame("unsolicited", "Hulda"),
            {"type": "ack", "data": {"tick_id": str(uuid4())}},
            {"type": "heartbeat"},
        ]))
        await pp._receive_loop()
        assert [t.responses[0].agent_id for t in answers] == ["Lydia"] and answers[0].final is False
        assert [t.responses[0].agent_id for t in unsolicited] == ["Hulda"]

    async def test_an_unsolicited_frame_without_a_handler_is_harmless(self, monkeypatch):
        monkeypatch.setattr(pp, "_ws", FakeWs([_turn_frame("unsolicited", "Hulda")]))
        await pp._receive_loop()

    async def test_a_failing_callback_does_not_stop_the_loop(self, monkeypatch):
        seen = []

        async def flaky(turn):
            seen.append(turn.responses[0].agent_id)
            raise RuntimeError("boom")

        monkeypatch.setattr(pp, "_on_turn_response", flaky)
        monkeypatch.setattr(pp, "_ws", FakeWs([_turn_frame("turn_response", "A"), _turn_frame("turn_response", "B")]))
        await pp._receive_loop()
        assert seen == ["A", "B"]

    async def test_bad_json_is_skipped(self, monkeypatch):
        seen = []

        async def on_turn(turn):
            seen.append(1)

        monkeypatch.setattr(pp, "_on_turn_response", on_turn)
        monkeypatch.setattr(pp, "_ws", FakeWs(["not json", _turn_frame("turn_response", "A")]))
        await pp._receive_loop()
        assert seen == [1]

    async def test_losing_the_link_runs_the_disconnect_hook(self, monkeypatch):
        called = []

        async def on_disconnect():
            called.append(1)

        monkeypatch.setattr(pp, "_closing", False)
        monkeypatch.setattr(pp, "_on_disconnect", on_disconnect)
        monkeypatch.setattr(pp, "_schedule_reconnect", lambda: None)
        monkeypatch.setattr(pp, "_ws", FakeWs([]))
        await pp._receive_loop()
        assert called == [1] and pp._ws is None

    async def test_a_deliberate_close_does_not_run_the_disconnect_hook(self, monkeypatch):
        called = []

        async def on_disconnect():
            called.append(1)

        monkeypatch.setattr(pp, "_on_disconnect", on_disconnect)  # _closing is True from the fixture
        monkeypatch.setattr(pp, "_ws", FakeWs([]))
        await pp._receive_loop()
        assert called == []

    async def test_a_failing_disconnect_hook_still_lets_reconnect_happen(self, monkeypatch):
        scheduled = []

        async def on_disconnect():
            raise RuntimeError("boom")

        monkeypatch.setattr(pp, "_closing", False)
        monkeypatch.setattr(pp, "_on_disconnect", on_disconnect)
        monkeypatch.setattr(pp, "_schedule_reconnect", lambda: scheduled.append(1))
        monkeypatch.setattr(pp, "_ws", FakeWs([]))
        await pp._receive_loop()
        assert scheduled == [1]


class TestSendFrame:
    async def test_it_wraps_the_data_in_a_typed_frame(self, monkeypatch):
        ws = FakeWs([])
        monkeypatch.setattr(pp, "_ws", ws)
        assert await pp.send_frame("floor", {"free": True}) is True
        assert ws.sent == [{"type": "floor", "data": {"free": True}}]

    async def test_no_connection_means_dropped_and_false(self):
        assert await pp.send_frame("floor", {"free": True}) is False

    async def test_a_send_error_means_false(self, monkeypatch):
        monkeypatch.setattr(pp, "_ws", FakeWs([], fail_send=True))
        assert await pp.send_frame("floor", {}) is False
