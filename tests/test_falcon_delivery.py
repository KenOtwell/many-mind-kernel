"""How Falcon hands Progeny's frames to the game (falcon/api/routes.py).

Covers Progeny's requests C and H: the wire text is queued before TTS, several frames for one input
are handled in order, a held input stream is released by the answer to ITS tick (and only then),
unsolicited lines never release one, and the speech ledger is fed from what the game actually takes.
"""
from __future__ import annotations

import asyncio
import base64
import urllib.parse
import wave
from uuid import uuid4

import pytest
from starlette.requests import Request

from falcon.api import routes
from falcon.src import progeny_protocol
from falcon.src.speech_ledger import LineInfo, SpeechLedger
from falcon.src.tick_accumulator import TickAccumulator
from shared.schemas import AgentResponse, TurnResponse


class Link:
    """Stands in for the Progeny WebSocket: records what Falcon sends, and can answer ticks."""

    def __init__(self) -> None:
        self.ticks = []
        self.frames: list[tuple[str, dict]] = []
        self.connected = True
        self.on_tick = None  # async callable(package) run inside send_tick, i.e. an instant reply

    async def send_tick(self, package):
        if not self.connected:
            return False
        self.ticks.append(package)
        if self.on_tick is not None:
            await self.on_tick(package)
        return True

    async def send_frame(self, frame_type, data):
        if not self.connected:
            return False
        self.frames.append((frame_type, data))
        return True


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    """Module state in routes.py is global; give every test its own, and no Qdrant, no real link."""
    link = Link()
    monkeypatch.setattr(routes, "_tts_lock", asyncio.Lock(), raising=False)
    monkeypatch.setattr(routes, "_tick_accumulator", None)
    monkeypatch.setattr(routes, "_waiters", [])
    monkeypatch.setattr(routes, "_ledger", SpeechLedger())
    monkeypatch.setattr(routes, "_unsent_settlements", [])
    monkeypatch.setattr(routes, "_floor_resend", False)
    monkeypatch.setattr(routes, "_SPEECH_SETTLE_SECONDS", 0.0)
    monkeypatch.setattr(progeny_protocol, "send_tick", link.send_tick)
    monkeypatch.setattr(progeny_protocol, "send_frame", link.send_frame)

    async def no_keys(turn):  # utterances are inline in these tests
        return None

    monkeypatch.setattr(routes, "_resolve_utterance_keys", no_keys)
    routes._response_queue.clear()
    yield link
    routes._response_queue.clear()


@pytest.fixture
def link(fresh_state) -> Link:
    return fresh_state


@pytest.fixture
def accumulator(monkeypatch):
    """The real TickAccumulator wired to routes._process_tick, as in production."""
    acc = TickAccumulator(interval_seconds=60.0, on_package=routes._process_tick)
    monkeypatch.setattr(routes, "_tick_accumulator", acc)
    return acc


def _turn(*agents: str, tick_id=None, final=True) -> TurnResponse:
    return TurnResponse(
        tick_id=tick_id or uuid4(),
        final=final,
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
    async def synth(responses, voicetypes=None, on_line=None):
        return {r["agent_id"]: "x.wav" for r in responses if r.get("utterance")}

    monkeypatch.setattr(routes.tts_service, "synthesize_responses", synth)


def _wire_request(line: str, path: str = "/streamv2.php") -> Request:
    data = urllib.parse.quote(base64.b64encode(line.encode()).decode(), safe="")
    scope = {
        "type": "http", "method": "GET", "path": path, "raw_path": path.encode(),
        "query_string": f"DATA={data}".encode(), "headers": [], "scheme": "http",
        "server": ("falcon", 8000), "client": ("127.0.0.1", 1),
    }
    return Request(scope)


def _stream_request(text: str = "Hello there") -> Request:
    return _wire_request(f"ginputtext|1|2|{text}")


async def _held(link, accumulator, text="Hello there"):
    """Start a player-input stream and wait until its tick has gone out; returns (task, tick)."""
    task = asyncio.create_task(routes.comm_endpoint_catchall(_stream_request(text)))
    for _ in range(100):
        if link.ticks:
            break
        await asyncio.sleep(0.01)
    assert link.ticks, "the input's tick never left"
    return task, link.ticks[-1]


# ---------------------------------------------------------------------------
# H(1): the wire text does not wait for synthesis
# ---------------------------------------------------------------------------

class TestTtsIsOffTheDeliveryPath:
    async def test_the_text_is_queued_while_synthesis_is_still_running(self, monkeypatch):
        gate, started = asyncio.Event(), asyncio.Event()

        async def slow_synth(responses, voicetypes=None, on_line=None):
            started.set()
            await gate.wait()
            return {}

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", slow_synth)

        await asyncio.wait_for(routes._handle_turn_response(_turn("Lydia")), 1.0)

        assert len(routes._response_queue) == 1 and "Lydia" in routes._response_queue[0]
        await asyncio.wait_for(started.wait(), 1.0)  # synthesis really is running, in the background
        assert not all(t.done() for t in routes._tts_tasks)
        gate.set()
        await _finish_tts()

    async def test_a_synthesis_failure_cannot_cost_the_line(self, monkeypatch):
        async def boom(responses, voicetypes=None, on_line=None):
            raise RuntimeError("xVASynth is down")

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", boom)
        await routes._handle_turn_response(_turn("Lydia"))
        await _finish_tts()
        assert "Lydia" in _poll()

    async def test_turns_synthesize_one_at_a_time(self, monkeypatch):
        running = peak = 0

        async def synth(responses, voicetypes=None, on_line=None):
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

        async def synth(responses, voicetypes=None, on_line=None):
            called.append(1)
            return {}

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", synth)
        silent = TurnResponse(tick_id=uuid4(), responses=[AgentResponse(agent_id="Lydia")])
        await routes._handle_turn_response(silent)
        await _finish_tts()
        assert called == [] and not routes._tts_tasks

    async def test_shutdown_cancels_running_synthesis(self, monkeypatch):
        started = asyncio.Event()

        async def hang(responses, voicetypes=None, on_line=None):
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", hang)
        await routes._handle_turn_response(_turn("Lydia"))
        await asyncio.wait_for(started.wait(), 1.0)
        await asyncio.wait_for(routes.shutdown(), 1.0)
        assert not routes._tts_tasks


# ---------------------------------------------------------------------------
# Several frames for one input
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


# ---------------------------------------------------------------------------
# The held stream: released by the answer to its own tick
# ---------------------------------------------------------------------------

class TestHeldStream:
    async def test_the_tick_carrying_the_input_is_bound_to_its_waiter(self, link, accumulator, quiet_tts):
        task, tick = await _held(link, accumulator)
        assert [w.tick_id for w in routes._waiters] == [tick.tick_id]  # identity survives pydantic
        await routes._handle_turn_response(_turn("Lydia", tick_id=tick.tick_id))
        assert b"Lydia" in (await asyncio.wait_for(task, 1.0)).body

    async def test_an_instant_empty_reply_releases_the_stream(self, link, accumulator, quiet_tts):
        """A turn with nobody to answer comes back in milliseconds, before the handler waits."""
        async def reply(package):
            await routes._handle_turn_response(TurnResponse(tick_id=package.tick_id))

        link.on_tick = reply
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_stream_request()), 1.0)
        assert response.body == b""

    async def test_an_instant_reply_with_a_line_is_returned_on_the_stream(self, link, accumulator, quiet_tts):
        async def reply(package):
            await routes._handle_turn_response(_turn("Lydia", tick_id=package.tick_id))

        link.on_tick = reply
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_stream_request()), 1.0)
        assert b"Lydia" in response.body

    async def test_the_timer_may_ship_the_input_during_the_speech_settle_wait(
            self, link, accumulator, quiet_tts, monkeypatch):
        async def reply(package):
            await routes._handle_turn_response(_turn("Lydia", tick_id=package.tick_id))

        link.on_tick = reply

        async def timer_fires_first(text, timeout=0.25):
            await accumulator.force_tick()  # what the timer loop would do
            return False

        monkeypatch.setattr(accumulator, "wait_for_player_speech", timer_fires_first)
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_stream_request()), 1.0)
        assert b"Lydia" in response.body and len(link.ticks) == 1

    async def test_the_first_frame_with_a_line_rides_the_stream_and_the_rest_wait_for_polls(
            self, link, accumulator, quiet_tts):
        task, tick = await _held(link, accumulator)
        for name in ("Lydia", "Belethor", "Ysolda"):
            await routes._handle_turn_response(_turn(name, tick_id=tick.tick_id, final=name == "Ysolda"))
        response = await asyncio.wait_for(task, 1.0)
        assert b"Lydia" in response.body and b"Belethor" not in response.body
        assert "Belethor" in _poll() and "Ysolda" in _poll() and _poll() == ""

    async def test_an_empty_frame_that_says_more_is_coming_does_not_release(self, link, accumulator, quiet_tts):
        task, tick = await _held(link, accumulator)
        await routes._handle_turn_response(TurnResponse(tick_id=tick.tick_id, final=False))
        await asyncio.sleep(0.05)
        assert not task.done()
        await routes._handle_turn_response(_turn("Lydia", tick_id=tick.tick_id))
        assert b"Lydia" in (await asyncio.wait_for(task, 1.0)).body

    async def test_a_trailing_final_frame_after_the_lines_disturbs_nothing(self, link, accumulator, quiet_tts):
        task, tick = await _held(link, accumulator)
        await routes._handle_turn_response(_turn("Lydia", tick_id=tick.tick_id, final=False))
        # the line already released it; a trailing final frame must not disturb the queue
        assert b"Lydia" in (await asyncio.wait_for(task, 1.0)).body
        await routes._handle_turn_response(TurnResponse(tick_id=tick.tick_id))
        assert _poll() == ""

    async def test_a_frame_for_another_tick_does_not_release_it(self, link, accumulator, quiet_tts):
        task, tick = await _held(link, accumulator)
        await routes._handle_turn_response(_turn("Belethor", tick_id=uuid4()))
        await asyncio.sleep(0.05)
        assert not task.done()
        await routes._handle_turn_response(_turn("Lydia", tick_id=tick.tick_id))
        response = await asyncio.wait_for(task, 1.0)
        assert b"Lydia" in response.body  # its own answer, although the other frame was queued first

    async def test_two_held_inputs_are_released_by_their_own_ticks(self, link, accumulator, quiet_tts):
        first, tick1 = await _held(link, accumulator, "one")
        second_task = asyncio.create_task(routes.comm_endpoint_catchall(_stream_request("two")))
        for _ in range(100):
            if len(link.ticks) == 2:
                break
            await asyncio.sleep(0.01)
        tick2 = link.ticks[1]
        await routes._handle_turn_response(_turn("Belethor", tick_id=tick2.tick_id))
        assert b"Belethor" in (await asyncio.wait_for(second_task, 1.0)).body
        assert not first.done()
        await routes._handle_turn_response(_turn("Lydia", tick_id=tick1.tick_id))
        assert b"Lydia" in (await asyncio.wait_for(first, 1.0)).body

    async def test_a_tick_that_could_not_be_sent_does_not_hold_the_stream(self, link, accumulator):
        link.connected = False
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_stream_request()), 1.0)
        assert response.body == b""

    async def test_losing_the_link_releases_held_streams(self, link, accumulator):
        task, _ = await _held(link, accumulator)
        await routes._handle_disconnect()
        assert (await asyncio.wait_for(task, 1.0)).body == b""
        assert routes._waiters == []


# ---------------------------------------------------------------------------
# Unsolicited lines
# ---------------------------------------------------------------------------

class TestUnsolicited:
    async def test_an_unsolicited_line_is_queued_but_releases_nothing(self, link, accumulator, quiet_tts):
        task, tick = await _held(link, accumulator)
        await routes._handle_unsolicited(_turn("Hulda", tick_id=uuid4()))
        await asyncio.sleep(0.05)
        assert not task.done() and len(routes._response_queue) == 1

    async def test_even_one_that_carries_the_held_tick_id_releases_nothing(self, link, accumulator, quiet_tts):
        task, tick = await _held(link, accumulator)
        await routes._handle_unsolicited(_turn("Hulda", tick_id=tick.tick_id))
        await asyncio.sleep(0.05)
        assert not task.done()

    async def test_the_answer_is_returned_before_an_older_unsolicited_line(self, link, accumulator, quiet_tts):
        task, tick = await _held(link, accumulator)
        await routes._handle_unsolicited(_turn("Hulda"))
        await routes._handle_turn_response(_turn("Lydia", tick_id=tick.tick_id))
        assert b"Lydia" in (await asyncio.wait_for(task, 1.0)).body
        assert "Hulda" in _poll()  # still there for the next poll

    async def test_with_no_held_stream_it_waits_for_the_games_poll(self, quiet_tts):
        await routes._handle_unsolicited(_turn("Hulda"))
        assert "Hulda" in _poll() and _poll() == ""


# ---------------------------------------------------------------------------
# The speech ledger and its frames
# ---------------------------------------------------------------------------

class TestLedgerHandOff:
    async def test_lines_enter_the_ledger_only_when_the_game_takes_them(self, quiet_tts):
        await routes._handle_turn_response(_turn("Lydia"))
        assert routes._ledger.floor_free  # queued, not yet delivered
        _poll()
        assert not routes._ledger.floor_free and routes._ledger.pending_count == 1

    async def test_just_say_lines_are_not_tracked(self):
        await routes.comm_endpoint(_wire_request("just_say|0|0|Lydia|command|FreeRoam", "/comm.php"))
        _poll()
        assert routes._ledger.floor_free

    async def test_a_player_input_cuts_off_the_line_that_is_playing(self, link, accumulator, quiet_tts, monkeypatch):
        now = [100.0]
        monkeypatch.setattr(routes, "_ledger", SpeechLedger(clock=lambda: now[0], chars_per_second=10.0))
        await routes._handle_turn_response(_turn("Lydia"))  # "Lydia speaks.": 13 characters, 1.3 s
        _poll()
        assert not routes._ledger.floor_free
        now[0] += 0.65  # half way through

        async def reply(package):
            await routes._handle_turn_response(TurnResponse(tick_id=package.tick_id))

        link.on_tick = reply
        await asyncio.wait_for(routes.comm_endpoint_catchall(_stream_request()), 1.0)
        settlements, floor = routes._ledger.poll()
        assert [s.status for s in settlements] == ["cut_off"] and floor[-1].free

    async def test_a_wav_duration_reaches_the_ledger(self, monkeypatch, tmp_path):
        path = tmp_path / "line.wav"
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(b"\x00\x00" * 8000 * 3)  # 3 seconds
        delivered = asyncio.Event()

        async def synth(responses, voicetypes=None, on_line=None):
            await delivered.wait()  # in production the game polls while xVASynth is still working
            return {"Lydia": str(path)}

        monkeypatch.setattr(routes.tts_service, "synthesize_responses", synth)
        await routes._handle_turn_response(_turn("Lydia"))
        _poll()
        delivered.set()
        await _finish_tts()
        assert routes._ledger._pending[0].basis == "wav"

    def test_wav_seconds_reads_the_header_and_survives_a_bad_file(self, tmp_path):
        bad = tmp_path / "bad.wav"
        bad.write_bytes(b"not a wav")
        assert routes._wav_seconds(str(bad)) is None
        assert routes._wav_seconds(str(tmp_path / "missing.wav")) is None


class TestLedgerFrames:
    async def test_floor_and_settlement_frames_go_to_progeny(self, link, monkeypatch, quiet_tts):
        monkeypatch.setattr(progeny_protocol, "_ws", object())
        monkeypatch.setattr(progeny_protocol, "connect_count", 0)
        monkeypatch.setattr(routes, "_announced_connection", 0)
        await routes._handle_turn_response(_turn("Lydia"))
        _poll()
        await routes._pump_ledger()
        assert [(t, d["free"]) for t, d in link.frames] == [("floor", False)]
        routes._ledger.player_spoke()
        await routes._pump_ledger()
        kinds = [t for t, _ in link.frames]
        assert kinds == ["floor", "settlement", "floor"]
        assert link.frames[1][1]["status"] == "cut_off" and link.frames[1][1]["agent_id"] == "Lydia"
        assert link.frames[2][1]["free"] is True

    async def test_the_floor_is_announced_again_after_a_reconnect(self, link, monkeypatch):
        monkeypatch.setattr(progeny_protocol, "_ws", object())
        monkeypatch.setattr(progeny_protocol, "connect_count", 3)
        monkeypatch.setattr(routes, "_announced_connection", 2)
        await routes._pump_ledger()
        assert [(t, d["free"], d["reason"]) for t, d in link.frames] == [("floor", True, "current")]
        await routes._pump_ledger()
        assert len(link.frames) == 1  # once per connection

    async def test_a_session_reset_forgets_pending_lines_and_says_so(self, quiet_tts):
        await routes._handle_turn_response(_turn("Lydia"))
        _poll()
        await routes.comm_endpoint(_wire_request("init|0|0|1.0", "/comm.php"))
        assert routes._ledger.floor_free and routes._ledger.pending_count == 0
        settlements, floor = routes._ledger.poll()
        assert [s.agent_id for s in settlements] == ["Lydia"] and floor[-1].free  # told, not silently dropped


class TestStaleSpeech:
    """What NPCs were about to say is stale once the player speaks: it never reaches the game."""

    @staticmethod
    def _acting_turn(agent: str, command: str):
        from shared.schemas import Act
        return TurnResponse(tick_id=uuid4(), responses=[AgentResponse(
            agent_id=agent, utterance=f"{agent} speaks.",
            acts=[Act(name=command, category="effector", arguments={"target": "Lute"})])])

    async def _player_input(self, link, accumulator):
        async def reply(package):
            await routes._handle_turn_response(TurnResponse(tick_id=package.tick_id))

        link.on_tick = reply
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_stream_request()), 1.0)
        return response.body.decode()  # what the released stream itself delivered (the queue head, if any)

    async def test_a_queued_unsolicited_line_is_dropped_when_the_player_speaks(self, link, accumulator, quiet_tts):
        await routes._handle_unsolicited(_turn("Hulda"))
        delivered = await self._player_input(link, accumulator)
        assert delivered == "" and _poll() == ""

    async def test_so_is_an_older_answer_the_game_has_not_taken(self, link, accumulator, quiet_tts):
        await routes._handle_turn_response(_turn("Lydia"))
        await routes._handle_turn_response(_turn("Belethor"))
        delivered = await self._player_input(link, accumulator)
        assert delivered == "" and _poll() == ""

    async def test_each_dropped_line_is_reported_never_spoken(self, link, accumulator, quiet_tts):
        turn = _turn("Hulda", "Lydia")
        await routes._handle_unsolicited(turn)
        await self._player_input(link, accumulator)
        settlements, floor = routes._ledger.poll()
        assert sorted((s.agent_id, s.status) for s in settlements) == [
            ("Hulda", "never_spoken"), ("Lydia", "never_spoken")]
        assert all(s.turn_id == turn.turn_id for s in settlements) and floor == []  # the floor was never taken

    async def test_commands_in_a_dropped_bundle_still_reach_the_game(self, link, accumulator, quiet_tts):
        await routes._handle_unsolicited(self._acting_turn("Mikael", "PlaySong"))
        left = await self._player_input(link, accumulator) + _poll()
        assert "Mikael|command|PlaySong@Lute" in left and "|dialogue|" not in left

    async def test_a_line_with_a_line_break_in_it_goes_whole(self, link, accumulator, quiet_tts):
        turn = TurnResponse(tick_id=uuid4(), responses=[AgentResponse(agent_id="Hulda", utterance="First.\r\nSecond.")])
        await routes._handle_unsolicited(turn)
        delivered = await self._player_input(link, accumulator)
        assert delivered == "" and _poll() == ""

    async def test_just_say_probes_are_not_speech(self, link, accumulator, quiet_tts):
        await routes.comm_endpoint(_wire_request("just_say|0|0|Lydia|command|FreeRoam", "/comm.php"))
        await routes._handle_unsolicited(_turn("Hulda"))
        delivered = await self._player_input(link, accumulator)
        assert delivered + _poll() == "Lydia|command|FreeRoam\r\n" and _poll() == ""

    async def test_the_answer_to_the_new_input_is_not_touched(self, link, accumulator, quiet_tts):
        await routes._handle_unsolicited(_turn("Hulda"))
        task, tick = await _held(link, accumulator)  # the purge ran as the input arrived
        await routes._handle_turn_response(_turn("Lydia", tick_id=tick.tick_id))
        assert b"Lydia" in (await asyncio.wait_for(task, 1.0)).body
        assert _poll() == ""

    async def test_lines_the_game_already_took_are_not_dropped(self, link, accumulator, quiet_tts):
        await routes._handle_unsolicited(_turn("Hulda"))
        assert "Hulda" in _poll()  # taken by the game
        await routes._handle_unsolicited(_turn("Lydia"))
        await self._player_input(link, accumulator)
        settlements, _ = routes._ledger.poll()
        assert {(s.agent_id, s.status) for s in settlements} >= {("Lydia", "never_spoken")}
        assert _poll() == ""

    async def test_a_session_reset_drops_queued_speech(self, quiet_tts):
        await routes._handle_unsolicited(_turn("Hulda"))
        await routes.comm_endpoint(_wire_request("init|0|0|1.0", "/comm.php"))
        assert _poll() == ""
        settlements, _ = routes._ledger.poll()
        assert [(s.agent_id, s.status) for s in settlements] == [("Hulda", "never_spoken")]

    def test_without_dialogue_helper(self):
        wire = routes.WireText("A|dialogue|Hi.\r\nA|command|Follow@Player\r\nB|dialogue|Yo.\r\nB|SetBehavior|x\r\n")
        wire.answers = uuid4()
        rest = routes._without_dialogue(wire)
        assert str(rest) == "A|command|Follow@Player\r\nB|SetBehavior|x\r\n" and rest.answers == wire.answers
        assert routes._without_dialogue(routes.WireText("A|dialogue|Hi.\r\n")) is None


class TestSettlementsSurviveADroppedLink:
    async def test_unsent_settlements_go_out_after_the_link_returns(self, link, monkeypatch):
        monkeypatch.setattr(progeny_protocol, "_ws", object())
        monkeypatch.setattr(progeny_protocol, "connect_count", 1)
        monkeypatch.setattr(routes, "_announced_connection", 1)
        routes._ledger.discard([LineInfo(uuid4(), "Lydia", "Hello there.")])
        link.connected = False
        await routes._pump_ledger()
        assert link.frames == [] and len(routes._unsent_settlements) == 1
        link.connected = True
        await routes._pump_ledger()
        assert [(t, d["agent_id"]) for t, d in link.frames] == [("settlement", "Lydia")]
        assert routes._unsent_settlements == []

    async def test_the_backlog_is_bounded(self, link, monkeypatch):
        monkeypatch.setattr(progeny_protocol, "_ws", object())
        monkeypatch.setattr(progeny_protocol, "connect_count", 1)
        monkeypatch.setattr(routes, "_announced_connection", 1)
        link.connected = False
        for _ in range(100):
            routes._ledger.discard([LineInfo(uuid4(), "Lydia", "Hello there.")])
            await routes._pump_ledger()
        assert len(routes._unsent_settlements) == 64

    async def test_a_floor_change_that_failed_is_re_announced_as_the_current_state(self, link, monkeypatch):
        monkeypatch.setattr(progeny_protocol, "_ws", object())
        monkeypatch.setattr(progeny_protocol, "connect_count", 1)
        monkeypatch.setattr(routes, "_announced_connection", 1)
        routes._ledger.deliver([LineInfo(uuid4(), "Lydia", "Hello there.")])
        link.connected = False
        await routes._pump_ledger()
        assert routes._floor_resend is True
        link.connected = True
        await routes._pump_ledger()
        assert [(t, d["free"], d["reason"]) for t, d in link.frames] == [("floor", False, "current")]
        await routes._pump_ledger()
        assert len(link.frames) == 1


# ---------------------------------------------------------------------------
# The in-game command probe
# ---------------------------------------------------------------------------

class TestJustSay:
    async def test_just_say_injects_a_wire_line_for_the_next_poll(self):
        """The in-game command probe (papyrus/MMKSetBehavior.psc header): no Progeny needed."""
        sent = await routes.comm_endpoint(_wire_request("just_say|0|0|Lydia|command|FreeRoam\r\n", "/comm.php"))
        assert sent.body == b""
        polled = await routes.comm_endpoint(_wire_request("request|0|0|", "/comm.php"))
        assert polled.body == b"Lydia|command|FreeRoam\r\n"
        again = await routes.comm_endpoint(_wire_request("request|0|0|", "/comm.php"))
        assert again.body == b""
