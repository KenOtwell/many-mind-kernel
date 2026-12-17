"""How Falcon hands Progeny's turn_response frames to the game (falcon/api/routes.py).

Covers Progeny's request H (2026-12-17): the wire text is queued before TTS, several frames for one
input are handled in order, and a held stream is never lost to a reply that arrives early.
"""
from __future__ import annotations

import asyncio
import base64
import urllib.parse
from uuid import uuid4

import pytest
from starlette.requests import Request

from falcon.api import routes
from shared.schemas import AgentResponse, TurnResponse


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    """Module state in routes.py is global; give every test its own, and no Qdrant."""
    monkeypatch.setattr(routes, "_response_ready", asyncio.Event())
    monkeypatch.setattr(routes, "_tts_lock", asyncio.Lock(), raising=False)
    monkeypatch.setattr(routes, "_tick_accumulator", None)

    async def no_keys(turn):  # utterances are inline in these tests
        return None

    monkeypatch.setattr(routes, "_resolve_utterance_keys", no_keys)
    routes._response_queue.clear()
    yield
    routes._response_queue.clear()


def _turn(*agents: str) -> TurnResponse:
    return TurnResponse(
        tick_id=uuid4(),
        responses=[AgentResponse(agent_id=a, utterance=f"{a} speaks.") for a in agents],
    )


def _poll() -> str:
    return routes._dequeue_response().body.decode()


async def _finish_tts() -> None:
    tasks = list(routes._tts_tasks)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.fixture
def quiet_tts(monkeypatch):
    async def synth(responses, voicetypes=None):
        return {r["agent_id"]: "x.wav" for r in responses if r.get("utterance")}

    monkeypatch.setattr(routes.tts_service, "synthesize_responses", synth)


# ---------------------------------------------------------------------------
# H(1): the wire text does not wait for synthesis
# ---------------------------------------------------------------------------

class TestTtsIsOffTheDeliveryPath:
    async def test_the_text_is_queued_while_synthesis_is_still_running(self, monkeypatch):
        gate, started = asyncio.Event(), asyncio.Event()

        async def slow_synth(responses, voicetypes=None):
            started.set()
            await gate.wait()
            return {}

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", slow_synth)

        await asyncio.wait_for(routes._handle_turn_response(_turn("Lydia")), 1.0)

        assert len(routes._response_queue) == 1 and "Lydia" in routes._response_queue[0]
        assert routes._response_ready.is_set()
        await asyncio.wait_for(started.wait(), 1.0)  # synthesis really is running, in the background
        assert not all(t.done() for t in routes._tts_tasks)
        gate.set()
        await _finish_tts()

    async def test_a_synthesis_failure_cannot_cost_the_line(self, monkeypatch):
        async def boom(responses, voicetypes=None):
            raise RuntimeError("xVASynth is down")

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", boom)
        await routes._handle_turn_response(_turn("Lydia"))
        await _finish_tts()
        assert "Lydia" in _poll()

    async def test_turns_synthesize_one_at_a_time(self, monkeypatch):
        running = peak = 0

        async def synth(responses, voicetypes=None):
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.02)
            running -= 1
            return {}

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", synth)
        await routes._handle_turn_response(_turn("Lydia"))
        await routes._handle_turn_response(_turn("Belethor"))
        await _finish_tts()
        assert peak == 1

    async def test_a_turn_with_no_utterance_starts_no_synthesis(self, monkeypatch):
        called = []

        async def synth(responses, voicetypes=None):
            called.append(1)
            return {}

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", synth)
        silent = TurnResponse(tick_id=uuid4(), responses=[AgentResponse(agent_id="Lydia")])
        await routes._handle_turn_response(silent)
        await _finish_tts()
        assert called == [] and not routes._tts_tasks

    async def test_shutdown_cancels_running_synthesis(self, monkeypatch):
        started = asyncio.Event()

        async def hang(responses, voicetypes=None):
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", hang)
        await routes._handle_turn_response(_turn("Lydia"))
        await asyncio.wait_for(started.wait(), 1.0)
        await asyncio.wait_for(routes.shutdown(), 1.0)
        assert not routes._tts_tasks


# ---------------------------------------------------------------------------
# H(2): several frames for one input
# ---------------------------------------------------------------------------

class TestSeveralFramesPerInput:
    async def test_frames_queue_in_arrival_order_and_leave_one_per_poll(self, quiet_tts):
        for name in ("Lydia", "Belethor", "Ysolda"):
            await routes._handle_turn_response(_turn(name))
        assert "Lydia" in _poll()
        assert "Belethor" in _poll()
        assert "Ysolda" in _poll()
        assert _poll() == ""

    async def test_one_frame_bundles_all_its_npcs_in_order(self, quiet_tts):
        await routes._handle_turn_response(_turn("Lydia", "Belethor"))
        text = _poll()
        assert text.index("Lydia") < text.index("Belethor")
        assert _poll() == ""

    async def test_an_empty_frame_releases_a_held_stream(self, quiet_tts):
        await routes._handle_turn_response(TurnResponse(tick_id=uuid4()))
        assert routes._response_ready.is_set() and _poll() == ""


# ---------------------------------------------------------------------------
# The held stream: a reply that beats the handler to the wait is not lost
# ---------------------------------------------------------------------------

class FakeAccumulator:
    """Just enough of TickAccumulator for the stream handler; `reply_during` says when Progeny answers."""

    def __init__(self, reply_during: str, frames):
        self._reply_during = reply_during
        self._frames = frames
        self.pushed = []

    async def _reply(self):
        for turn in self._frames:
            await routes._handle_turn_response(turn)

    async def push(self, event):
        self.pushed.append(event)
        if self._reply_during == "push":
            await self._reply()

    async def wait_for_player_speech(self, text, timeout=0.25):
        if self._reply_during == "settle":
            await self._reply()  # the timer tick shipped the input while it waited for the `_speech`
        return False

    async def force_tick(self):
        if self._reply_during == "force_tick":
            await self._reply()

    def get_voicetype(self, name):
        return None


def _wire_request(line: str, path: str = "/streamv2.php") -> Request:
    data = urllib.parse.quote(base64.b64encode(line.encode()).decode(), safe="")
    scope = {
        "type": "http", "method": "GET", "path": path, "raw_path": path.encode(),
        "query_string": f"DATA={data}".encode(), "headers": [], "scheme": "http",
        "server": ("falcon", 8000), "client": ("127.0.0.1", 1),
    }
    return Request(scope)


def _stream_request(line: str = "ginputtext|1|2|Hello there") -> Request:
    return _wire_request(line)


class TestHeldStream:
    @pytest.mark.parametrize("when", ["push", "settle", "force_tick"])
    async def test_an_instant_empty_reply_releases_the_stream(self, monkeypatch, quiet_tts, when):
        """A turn with nobody to answer comes back in milliseconds; it must not be wiped by a late clear()."""
        monkeypatch.setattr(routes, "_tick_accumulator", FakeAccumulator(when, [TurnResponse(tick_id=uuid4())]))
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_stream_request()), 1.0)
        assert response.body == b""

    @pytest.mark.parametrize("when", ["push", "settle", "force_tick"])
    async def test_an_instant_reply_with_a_line_is_returned_on_the_stream(self, monkeypatch, quiet_tts, when):
        monkeypatch.setattr(routes, "_tick_accumulator", FakeAccumulator(when, [_turn("Lydia")]))
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_stream_request()), 1.0)
        assert b"Lydia" in response.body

    async def test_the_first_frame_rides_the_stream_and_later_frames_wait_for_polls(self, monkeypatch, quiet_tts):
        frames = [_turn("Lydia"), _turn("Belethor"), _turn("Ysolda")]
        monkeypatch.setattr(routes, "_tick_accumulator", FakeAccumulator("force_tick", frames))
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_stream_request()), 1.0)
        assert b"Lydia" in response.body and b"Belethor" not in response.body
        assert "Belethor" in _poll() and "Ysolda" in _poll() and _poll() == ""

    async def test_just_say_injects_a_wire_line_for_the_next_poll(self):
        """The in-game command probe (papyrus/MMKSetBehavior.psc header): no Progeny needed."""
        sent = await routes.comm_endpoint(_wire_request("just_say|0|0|Lydia|command|FreeRoam\r\n", "/comm.php"))
        assert sent.body == b""
        polled = await routes.comm_endpoint(_wire_request("request|0|0|", "/comm.php"))
        assert polled.body == b"Lydia|command|FreeRoam\r\n"
        again = await routes.comm_endpoint(_wire_request("request|0|0|", "/comm.php"))
        assert again.body == b""

    async def test_a_reply_that_arrives_later_still_releases_the_stream(self, monkeypatch, quiet_tts):
        monkeypatch.setattr(routes, "_tick_accumulator", FakeAccumulator("never", []))
        waiter = asyncio.create_task(routes.comm_endpoint_catchall(_stream_request()))
        await asyncio.sleep(0.05)
        assert not waiter.done()  # held
        await routes._handle_turn_response(_turn("Lydia"))
        response = await asyncio.wait_for(waiter, 1.0)
        assert b"Lydia" in response.body
