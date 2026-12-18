"""An NPC's line is remembered only as far as Falcon says it was spoken (2026-12-18), end to end.

Ken's rule: risk repeating, not silence. When Falcon is reporting, a generated line is only INTENDED until a
`settlement` frame says played, cut_off or never_spoken. Cut-off lines are remembered up to what was spoken, and
never-spoken or unknown lines are not remembered at all, so the NPC may say them again.
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient

from mindcore.harmonic_buffer import HarmonicState
from progeny.api import routes
from progeny.api.server import app
from progeny.src.agent_scheduler import AgentScheduler
from progeny.src.event_accumulator import EventAccumulator
from progeny.src.game_clock import GameClock
from progeny.src.line_ledger import LineLedger
from progeny.src.llm_client import GenerateResult
from progeny.src.speech_floor import SpeechFloor
from shared.schemas import LineSettlement, TickPackage, TypedEvent
from tests.fixtures.factories import make_info_event, make_turn_package

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
FREE = {"free": True, "since": NOW.isoformat(), "reason": "lines finished"}
LINE = "I am sworn to carry your burdens, my Thane."


def _llm_reply(agents: list[str]) -> str:
    return json.dumps({"responses": [{"agent_id": a, "utterance": LINE} for a in agents]})


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    """Fresh pipeline state, Falcon connected and reporting a free floor, memory writes counted."""
    monkeypatch.setattr(routes, "_accumulator", EventAccumulator())
    monkeypatch.setattr(routes, "_scheduler", AgentScheduler())
    monkeypatch.setattr(routes, "_reminding_queue", {})
    monkeypatch.setattr(routes, "_game_clock", GameClock())
    monkeypatch.setattr(routes, "_own_lines", LineLedger())
    # The emotional state is process-wide: a scene left tense by an earlier test raises the prompt's urgency,
    # which trims the dialogue history from the front (crisis means tactical focus).
    monkeypatch.setattr(routes, "_harmonic_state", HarmonicState())
    monkeypatch.setattr(routes, "SETTLE_WAIT_SECONDS", 0.05)
    store = SpeechFloor()
    store.connected()
    store.on_floor(FREE)
    monkeypatch.setattr(routes, "_speech_floor", store)
    writes = AsyncMock(return_value="key-1")
    monkeypatch.setattr(routes, "_write_utterance_memory", writes)
    routes._lineage.reset()
    return store


def _writes():
    return routes._write_utterance_memory


async def _post(pkg: TickPackage, prompts: list | None = None, agents=("Lydia",)) -> dict:
    async def generate(messages, **kwargs):
        if prompts is not None:
            prompts.append(json.dumps(messages))
        ids = [a["agent_id"] for a in json.loads(messages[-1]["content"].split("\n\n")[0])["agents"]]
        return GenerateResult(content=_llm_reply(ids))

    with patch("progeny.src.llm_client.generate", side_effect=generate):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/ingest", content=pkg.model_dump_json(),
                                     headers={"Content-Type": "application/json"})
    assert resp.status_code == 200
    return resp.json()


def _settle(turn_id: str, agent: str, status: str, spoken: str = "") -> LineSettlement:
    return LineSettlement(turn_id=UUID(turn_id), agent_id=agent, status=status,
                          fraction=1.0 if status == "played" else 0.4, spoken_text=spoken,
                          delivered_at=NOW, settled_at=NOW)


def _data_tick() -> TickPackage:
    return TickPackage(events=[make_info_event("A cart rolls by.")], active_npc_ids=["Lydia"])


def _history(agent: str = "Lydia") -> list[dict]:
    return routes._accumulator._agent_buffers[agent].dialogue_history


def _said(agent: str = "Lydia") -> list[str]:
    return [e["content"] for e in _history(agent) if e["role"] == "assistant"]


class TestAnIntendedLineIsNotYetMemory:
    @pytest.mark.asyncio
    async def test_a_generated_line_is_registered_but_not_remembered(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        assert data["responses"][0]["utterance"] == LINE  # it is still sent to Falcon, inline
        assert data["responses"][0]["utterance_key"] is None
        assert _said() == [] and routes._accumulator._group_memory.verbatim == []
        _writes().assert_not_awaited()
        [line] = routes._own_lines.pending()
        assert line.agent_id == "Lydia" and line.text == LINE and str(line.turn_id) == data["turn_id"]

    @pytest.mark.asyncio
    async def test_the_turn_id_is_the_one_in_the_response(self):
        data = await _post(make_turn_package("Hello", ["Lydia", "Belethor"]))
        assert {str(line.turn_id) for line in routes._own_lines.pending()} == {data["turn_id"]}
        assert len(routes._own_lines.pending()) == 2


class TestSettledLinesAreRemembered:
    @pytest.mark.asyncio
    async def test_a_played_line_is_remembered_whole_at_the_next_tick(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "played", LINE))
        await _post(_data_tick())
        assert _said() == [LINE]
        assert [m["content"] for m in routes._accumulator._group_memory.verbatim] == [LINE]
        _writes().assert_awaited_once()
        assert _writes().await_args.args[:2] == ("Lydia", LINE)

    @pytest.mark.asyncio
    async def test_a_cut_off_line_is_remembered_only_as_far_as_it_was_spoken(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "cut_off", "I am sworn to carry"))
        await _post(_data_tick())
        assert _said() == ["I am sworn to carry\u2014"]  # everyone heard it stop
        assert _writes().await_args.args[:2] == ("Lydia", "I am sworn to carry")  # the memory has the plain words

    @pytest.mark.asyncio
    async def test_a_line_never_spoken_leaves_no_memory_at_all(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "never_spoken"))
        await _post(_data_tick())
        assert _said() == [] and routes._accumulator._group_memory.verbatim == []
        _writes().assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_felt_state_is_the_one_from_when_the_line_was_spoken(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        [line] = routes._own_lines.pending()
        line.felt = [0.25] * 15
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "played"))
        await _post(_data_tick())
        [entry] = [e for e in _history() if e["role"] == "assistant"]
        assert entry["felt_at_speaking"] == [0.25] * 15

    @pytest.mark.asyncio
    async def test_a_pending_line_waits_and_is_not_given_up_between_turns(self):
        """A data tick does not decide a line's fate: only a turn (or long silence) does."""
        await _post(make_turn_package("Hello", ["Lydia"]))
        await _post(_data_tick())
        assert len(routes._own_lines.pending()) == 1 and _said() == []


class TestTheNextTurn:
    @pytest.mark.asyncio
    async def test_a_line_still_unsettled_at_the_next_turn_is_unknown_and_not_in_the_prompt(self):
        await _post(make_turn_package("Hello", ["Lydia"]))
        prompts: list[str] = []
        await _post(make_turn_package("And then?", ["Lydia"]), prompts)
        assert LINE not in prompts[0]
        first, second = routes._own_lines.all()
        assert first.status == "unknown" and second.status == "pending"  # the new turn's own line waits
        assert _said() == []

    @pytest.mark.asyncio
    async def test_a_played_line_is_in_the_next_prompt(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "played", LINE))
        prompts: list[str] = []
        await _post(make_turn_package("And then?", ["Lydia"]), prompts)
        assert LINE in prompts[0]

    @pytest.mark.asyncio
    async def test_a_cut_off_line_is_in_the_next_prompt_only_as_far_as_it_was_spoken(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "cut_off", "I am sworn to carry"))
        prompts: list[str] = []
        await _post(make_turn_package("Wait", ["Lydia"]), prompts)
        payload = json.loads(json.loads(prompts[0])[-1]["content"].split("\n\n")[0])
        scene = json.dumps(payload["group_context"], ensure_ascii=False)
        assert "burdens" not in scene  # the room heard only what was spoken
        assert "I am sworn to carry\u2014" in scene

    @pytest.mark.asyncio
    async def test_the_history_keeps_the_order_things_were_said(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "played", LINE))
        await _post(make_turn_package("And then?", ["Lydia"]))
        assert [e["role"] for e in _history()] == ["user", "assistant", "user"]

    @pytest.mark.asyncio
    async def test_a_settlement_that_trails_the_tick_is_waited_for(self):
        """Falcon cuts the line off when the player speaks, and reports it on its next 0.2 s poll."""
        routes.SETTLE_WAIT_SECONDS = 2.0
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        asyncio.get_running_loop().call_later(
            0.05, routes._own_lines.on_settlement, _settle(data["turn_id"], "Lydia", "cut_off", "I am sworn"))
        prompts: list[str] = []
        started = time.monotonic()
        await _post(make_turn_package("Stop", ["Lydia"]), prompts)
        assert time.monotonic() - started < 1.5  # it did not sit out the whole wait
        assert _said() == ["I am sworn\u2014"]  # the settlement that trailed the tick was in time

    @pytest.mark.asyncio
    async def test_with_the_link_down_it_does_not_wait_at_all(self, _state):
        routes.SETTLE_WAIT_SECONDS = 30.0
        await _post(make_turn_package("Hello", ["Lydia"]))
        _state.disconnected()
        started = time.monotonic()
        await _post(make_turn_package("And then?", ["Lydia"]))
        assert time.monotonic() - started < 5.0
        first = routes._own_lines.all()[0]
        assert first.status == "unknown"
        # Only the second turn's own line is in the history, remembered at once because no link can settle it.
        assert _said() == [LINE]


class TestSessionReset:
    @pytest.mark.asyncio
    async def test_a_new_session_does_not_inherit_the_old_ones_lines(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "played", LINE))  # settled, not committed
        init = TypedEvent(event_type="init", local_ts="t", game_ts=1.0, raw_data="1.0.0")
        await _post(TickPackage(events=[init], active_npc_ids=["Lydia"]))
        await _post(_data_tick())
        assert "Lydia" not in routes._accumulator._agent_buffers or _said() == []
        _writes().assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_pending_line_at_a_reset_is_given_up(self):
        await _post(make_turn_package("Hello", ["Lydia"]))
        init = TypedEvent(event_type="init", local_ts="t", game_ts=1.0, raw_data="1.0.0")
        await _post(TickPackage(events=[init], active_npc_ids=["Lydia"]))
        assert routes._own_lines.pending() == []


class TestWithoutASettlementSource:
    @pytest.mark.asyncio
    async def test_no_link_means_the_line_is_remembered_at_once_as_before(self, _state):
        _state.disconnected()
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        assert _said() == [LINE]
        assert data["responses"][0]["utterance_key"] == "key-1"
        assert routes._own_lines.pending() == []

    @pytest.mark.asyncio
    async def test_a_link_whose_floor_is_not_announced_yet_is_the_same(self, monkeypatch):
        store = SpeechFloor()
        store.connected()  # an old Falcon that never announces the floor
        monkeypatch.setattr(routes, "_speech_floor", store)
        await _post(make_turn_package("Hello", ["Lydia"]))
        assert _said() == [LINE] and routes._own_lines.pending() == []


class FakeWebSocket:
    def __init__(self, frames):
        self._frames = [json.dumps(f) for f in frames]

    async def accept(self):
        return None

    async def receive_text(self):
        if self._frames:
            return self._frames.pop(0)
        from fastapi import WebSocketDisconnect
        raise WebSocketDisconnect()

    async def send_text(self, text):
        return None


class TestSettlementFramesReachTheLedger:
    @pytest.mark.asyncio
    async def test_a_settlement_frame_settles_the_pending_line(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        settlement = _settle(data["turn_id"], "Lydia", "cut_off", "I am sworn").model_dump(mode="json")
        await routes.ws_channel(FakeWebSocket([{"type": "settlement", "data": settlement}]))
        [line] = routes._own_lines.all()
        assert line.status == "cut_off" and line.committed_text == "I am sworn"

    @pytest.mark.asyncio
    async def test_a_malformed_settlement_frame_settles_nothing(self):
        await _post(make_turn_package("Hello", ["Lydia"]))
        await routes.ws_channel(FakeWebSocket([{"type": "settlement", "data": {"turn_id": "x"}}]))
        assert len(routes._own_lines.pending()) == 1


def _agent_block(prompt_json: str, agent: str) -> dict:
    messages = json.loads(prompt_json)
    payload = json.loads(messages[-1]["content"].split("\n\n")[0])
    return next(a for a in payload["agents"] if a["agent_id"] == agent)


class TestThePrivateNoteOfWhatWasLeftUnsaid:
    """A cut-off line leaves its speaker a private note of the rest; what the NPC does about it is its own choice."""

    @pytest.mark.asyncio
    async def test_a_cut_off_line_leaves_the_speaker_a_private_note(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "cut_off", "I am sworn to carry"))
        await _post(_data_tick())
        [entry] = [e for e in _history() if e["role"] == "assistant"]
        assert entry["content"] == "I am sworn to carry\u2014"
        assert entry["interrupted"] is True
        assert entry["unsaid"] == "your burdens, my Thane."

    @pytest.mark.asyncio
    async def test_nobody_else_sees_the_note_and_it_is_not_in_the_shared_timeline(self):
        data = await _post(make_turn_package("Hello", ["Lydia", "Belethor"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "cut_off", "I am sworn to carry"))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Belethor", "played", LINE))
        prompts: list[str] = []
        await _post(make_turn_package("Wait", ["Lydia", "Belethor"]), prompts)
        lydia_prompt = next(p for p in prompts if _only(p, "Lydia"))
        belethor_prompt = next(p for p in prompts if _only(p, "Belethor"))
        [noted] = [e for e in _agent_block(lydia_prompt, "Lydia")["dialogue_history"] if e.get("interrupted")]
        assert noted["unsaid"] == "your burdens, my Thane."
        # (the system prompt explains the word; what matters is that no data of Belethor's carries the key)
        assert '"unsaid"' not in "".join(m["content"] for m in json.loads(belethor_prompt)[1:])
        assert '"unsaid"' in "".join(m["content"] for m in json.loads(lydia_prompt)[1:])
        assert all("unsaid" not in m["content"] for m in routes._accumulator._group_memory.verbatim)
        assert any(m["content"] == "I am sworn to carry\u2014" for m in routes._accumulator._group_memory.verbatim)

    @pytest.mark.asyncio
    async def test_a_played_line_leaves_no_note(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "played", LINE))
        await _post(_data_tick())
        [entry] = [e for e in _history() if e["role"] == "assistant"]
        assert "unsaid" not in entry and "interrupted" not in entry

    @pytest.mark.asyncio
    async def test_a_line_never_spoken_leaves_no_note_the_npc_just_moves_on(self):
        data = await _post(make_turn_package("Hello", ["Lydia"]))
        routes._own_lines.on_settlement(_settle(data["turn_id"], "Lydia", "never_spoken"))
        await _post(_data_tick())
        assert [e for e in _history() if e["role"] == "assistant"] == []

    @pytest.mark.asyncio
    async def test_a_line_whose_fate_is_unknown_leaves_no_note(self):
        await _post(make_turn_package("Hello", ["Lydia"]))
        await _post(make_turn_package("And then?", ["Lydia"]))  # nothing settled the first line
        assert not any("unsaid" in e for e in _history())

    @pytest.mark.asyncio
    async def test_the_system_prompt_explains_the_note(self):
        prompts: list[str] = []
        await _post(make_turn_package("Hello", ["Lydia"]), prompts)
        system = json.loads(prompts[0])[0]["content"]
        assert "interrupted" in system and "unsaid" in system


def _only(prompt_json: str, agent: str) -> bool:
    """True if this prompt is the one built for `agent` alone (each tier-0 NPC is its own dispatch group)."""
    messages = json.loads(prompt_json)
    payload = json.loads(messages[-1]["content"].split("\n\n")[0])
    return [a["agent_id"] for a in payload["agents"]] == [agent]
