"""Progeny's passive stores for Falcon's `floor` and `settlement` frames and the tick's `scene`."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

from progeny.api import routes as progeny_routes
from progeny.src.event_accumulator import EventAccumulator
from progeny.src.speech_floor import SpeechFloor
from shared.schemas import (
    LineSettlement, SceneNpc, ScenePlayer, SceneSnapshot, TickPackage, TypedEvent,
)

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)


def _settlement(turn, agent="Lydia", status="played") -> dict:
    return LineSettlement(
        turn_id=turn, agent_id=agent, status=status, fraction=1.0, spoken_text="Aye.",
        delivered_at=NOW, settled_at=NOW,
    ).model_dump(mode="json")


class TestSpeechFloor:
    def test_it_starts_free(self):
        assert SpeechFloor().free

    def test_floor_frames_set_the_state(self):
        floor = SpeechFloor()
        floor.on_floor({"free": False, "since": NOW.isoformat(), "reason": "line delivered"})
        assert not floor.free and floor.state.reason == "line delivered"
        floor.on_floor({"free": True, "since": NOW.isoformat(), "reason": "lines finished"})
        assert floor.free

    def test_a_malformed_floor_frame_changes_nothing(self):
        floor = SpeechFloor()
        floor.on_floor({"free": False, "since": NOW.isoformat()})
        assert floor.on_floor({"nonsense": 1}) is None
        assert not floor.free

    def test_settlements_are_found_by_turn_and_agent(self):
        floor = SpeechFloor()
        turn = uuid4()
        floor.on_settlement(_settlement(turn, "Lydia", "cut_off"))
        floor.on_settlement(_settlement(turn, "Belethor", "never_spoken"))
        assert floor.settlement_for(turn, "Lydia").status == "cut_off"
        assert floor.settlement_for(turn, "Belethor").status == "never_spoken"
        assert floor.settlement_for(turn, "Ysolda") is None and floor.settlement_for(uuid4(), "Lydia") is None

    def test_a_malformed_settlement_is_ignored(self):
        floor = SpeechFloor()
        assert floor.on_settlement({"turn_id": "x"}) is None and floor.recent() == []

    def test_only_a_bounded_history_is_kept(self):
        floor = SpeechFloor()
        for _ in range(300):
            floor.on_settlement(_settlement(uuid4()))
        assert len(floor.recent()) == 128

    def test_reset_frees_the_floor_and_forgets(self):
        floor = SpeechFloor()
        floor.on_floor({"free": False, "since": NOW.isoformat()})
        floor.on_settlement(_settlement(uuid4()))
        floor.reset()
        assert floor.free and floor.recent() == []


class FakeWebSocket:
    """Just enough of a WebSocket for ws_channel: a script of frames, then a disconnect."""

    def __init__(self, frames):
        self._frames = [json.dumps(f) for f in frames]
        self.sent: list[str] = []

    async def accept(self):
        return None

    async def receive_text(self):
        if self._frames:
            return self._frames.pop(0)
        from fastapi import WebSocketDisconnect
        raise WebSocketDisconnect()

    async def send_text(self, text):
        self.sent.append(text)


class TestWebSocketFrames:
    async def test_floor_and_settlement_frames_reach_the_store_and_are_not_unknown(self, monkeypatch, caplog):
        store = SpeechFloor()
        monkeypatch.setattr(progeny_routes, "_speech_floor", store)
        turn = uuid4()
        ws = FakeWebSocket([
            {"type": "floor", "data": {"free": False, "since": NOW.isoformat(), "reason": "line delivered"}},
            {"type": "settlement", "data": _settlement(turn, "Lydia", "cut_off")},
        ])
        with caplog.at_level("WARNING", logger="progeny.api.routes"):
            await progeny_routes.ws_channel(ws)
        assert not store.free and store.settlement_for(turn, "Lydia").status == "cut_off"
        assert not any("Unknown WS frame" in r.message for r in caplog.records)


class TestScene:
    @staticmethod
    def _scene() -> SceneSnapshot:
        return SceneSnapshot(
            radius=3000, age_ms=120, player=ScenePlayer(x=1, y=2, z=3, yaw=90),
            npcs=[SceneNpc(name="Lydia", x=1, y=2, z=3, heading=4, distance=140, drawn=True)],
        )

    def test_the_latest_scene_is_kept_and_replaced_every_tick(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(scene=self._scene()))
        assert acc.scene.npcs[0].name == "Lydia" and acc.scene.age_ms == 120
        acc.ingest(TickPackage())
        assert acc.scene is None  # no fresh poll: nothing stale is kept

    def test_the_scene_never_becomes_an_event_or_prompt_text(self):
        acc = EventAccumulator()
        ctx = acc.ingest(TickPackage(
            scene=self._scene(),
            events=[TypedEvent(event_type="inputtext", local_ts="t", game_ts=1.0, raw_data="Hello")],
        ))
        assert ctx is not None and ctx.world_events == [] and ctx.session_events == []

    def test_a_session_reset_clears_it(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(scene=self._scene()))
        acc._handle_reset()
        assert acc.scene is None
