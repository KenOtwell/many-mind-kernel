"""The in-game scene poll (`mmk_scene`): parsed, kept as the latest snapshot, stamped on ticks, never an event."""
from __future__ import annotations

import asyncio
import base64
import urllib.parse

import pytest
from starlette.requests import Request

from falcon.api import routes
from falcon.src import tick_accumulator as ta_module
from falcon.src.event_parsers import parse_mmk_scene, parse_typed_data
from falcon.src.tick_accumulator import TickAccumulator
from shared.schemas import SceneSnapshot, TickPackage, TypedEvent

# What papyrus/MMKSetBehavior.psc sends: whole units and degrees, `;` between records, `~` between fields.
PAYLOAD = (
    "S~1~3000;"
    "P~-23818~-3562~5321~87~Lydia;"
    "N~Lydia~-23700~-3500~5321~262~3~-5~140~DF~Steel Sword~;"
    "N~Hulda~-23400~-3700~5300~10~120~95~410~~~"
)


class TestParse:
    def test_the_full_payload(self):
        snap = parse_mmk_scene(PAYLOAD)
        assert snap["version"] == 1 and snap["radius"] == 3000
        assert snap["player"] == {"x": -23818, "y": -3562, "z": 5321, "yaw": 87, "crosshair": "Lydia", "sex": None}
        lydia, hulda = snap["npcs"]
        assert lydia == {
            "name": "Lydia", "x": -23700, "y": -3500, "z": 5321, "yaw": 262, "heading": 3,
            "player_heading": -5, "distance": 140, "drawn": True, "in_combat": False,
            "in_scene": False, "follower": True, "right_hand": "Steel Sword", "left_hand": "",
        }
        assert hulda["name"] == "Hulda" and hulda["heading"] == 120 and hulda["drawn"] is False
        assert hulda["right_hand"] == "" and hulda["follower"] is False

    def test_it_validates_as_the_shared_model(self):
        model = SceneSnapshot.model_validate(parse_mmk_scene(PAYLOAD))
        assert model.player.crosshair == "Lydia" and [n.name for n in model.npcs] == ["Lydia", "Hulda"]

    def test_every_flag_letter(self):
        snap = parse_mmk_scene("S~1~1;P~0~0~0~0~;N~A~0~0~0~0~0~0~0~DCSF~~")
        npc = snap["npcs"][0]
        assert (npc["drawn"], npc["in_combat"], npc["in_scene"], npc["follower"]) == (True, True, True, True)

    def test_flags_are_case_insensitive_and_empty_means_none(self):
        npc = parse_mmk_scene("P~0~0~0~0~;N~A~0~0~0~0~0~0~0~d~~")["npcs"][0]
        assert npc["drawn"] is True and npc["in_combat"] is False

    def test_no_crosshair_is_none(self):
        assert parse_mmk_scene("P~1~2~3~4~")["player"]["crosshair"] is None

    def test_a_name_with_commas_and_spaces(self):
        snap = parse_mmk_scene("P~0~0~0~0~;N~Aela, the Huntress~1~2~3~4~5~6~7~~~")
        assert snap["npcs"][0]["name"] == "Aela, the Huntress"

    def test_missing_trailing_fields_default(self):
        npc = parse_mmk_scene("P~0~0~0~0~;N~Lydia~1~2~3~4")["npcs"][0]
        assert npc["heading"] is None and npc["player_heading"] is None and npc["distance"] == 0
        assert npc["right_hand"] == "" and npc["drawn"] is False

    def test_a_record_without_a_name_or_position_is_skipped(self):
        snap = parse_mmk_scene("P~0~0~0~0~;N~~1~2~3~4;N~Lydia;N~Hulda~1~2~3~4")
        assert [n["name"] for n in snap["npcs"]] == ["Hulda"]

    def test_non_numbers_become_defaults(self):
        npc = parse_mmk_scene("P~0~0~0~0~;N~Lydia~x~y~z~w~h~i~j~~~")["npcs"][0]
        assert npc["x"] == 0 and npc["heading"] is None and npc["distance"] == 0

    def test_nobody_near_is_an_empty_list_not_a_failure(self):
        assert parse_mmk_scene("S~1~3000;P~1~2~3~4~")["npcs"] == []

    @pytest.mark.parametrize("payload", ["", "garbage", "S~1~3000", "N~Lydia~1~2~3~4", "P~1~2"])
    def test_no_player_record_means_none(self, payload):
        assert parse_mmk_scene(payload) is None

    def test_a_newer_version_is_still_read(self):
        assert parse_mmk_scene("S~7~100;P~1~2~3~4~")["version"] == 7

    def test_the_dispatcher_routes_it(self):
        assert parse_typed_data("mmk_scene", PAYLOAD)["npcs"][0]["name"] == "Lydia"


def _accumulator():
    sent: list[TickPackage] = []

    async def collect(package: TickPackage) -> None:
        sent.append(package)

    return TickAccumulator(interval_seconds=60.0, on_package=collect), sent


def _event(kind="location", raw="Whiterun") -> TypedEvent:
    return TypedEvent(event_type=kind, local_ts="t", game_ts=1.0, raw_data=raw)


class TestAccumulator:
    async def test_the_latest_snapshot_rides_the_tick_with_its_age(self):
        acc, sent = _accumulator()
        assert acc.update_scene(parse_mmk_scene(PAYLOAD))
        await asyncio.sleep(0.02)
        await acc.push(_event())
        await acc.force_tick()
        scene = sent[0].scene
        assert scene is not None and scene.npcs[0].name == "Lydia" and scene.age_ms >= 20

    async def test_it_is_not_an_event(self):
        acc, sent = _accumulator()
        acc.update_scene(parse_mmk_scene(PAYLOAD))
        await acc.push(_event())
        await acc.force_tick()
        assert [e.event_type for e in sent[0].events] == ["location"]

    async def test_a_newer_snapshot_replaces_the_older(self):
        acc, sent = _accumulator()
        acc.update_scene(parse_mmk_scene(PAYLOAD))
        acc.update_scene(parse_mmk_scene("S~1~3000;P~1~2~3~4~;N~Mikael~1~2~3~4~5~6~7~~~"))
        await acc.push(_event())
        await acc.force_tick()
        assert [n.name for n in sent[0].scene.npcs] == ["Mikael"]

    async def test_no_scene_before_the_first_poll(self):
        acc, sent = _accumulator()
        await acc.push(_event())
        await acc.force_tick()
        assert sent[0].scene is None and acc.get_scene_age() is None

    async def test_a_stale_snapshot_is_not_stamped(self, monkeypatch):
        acc, sent = _accumulator()
        acc.update_scene(parse_mmk_scene(PAYLOAD))
        monkeypatch.setattr(ta_module, "SCENE_MAX_AGE_SECONDS", 0.0)
        await asyncio.sleep(0.01)
        await acc.push(_event())
        await acc.force_tick()
        assert sent[0].scene is None

    async def test_a_session_reset_drops_it(self):
        acc, sent = _accumulator()
        acc.update_scene(parse_mmk_scene(PAYLOAD))
        await acc.clear_npcs()
        await acc.push(_event())
        await acc.force_tick()
        assert sent[0].scene is None

    def test_an_invalid_snapshot_is_rejected(self):
        acc, _ = _accumulator()
        assert acc.update_scene({"player": None, "npcs": []}) is False
        assert acc.get_scene_age() is None


def _request(line: str, path: str = "/comm.php") -> Request:
    data = urllib.parse.quote(base64.b64encode(line.encode()).decode(), safe="")
    scope = {
        "type": "http", "method": "GET", "path": path, "raw_path": path.encode(),
        "query_string": f"DATA={data}".encode(), "headers": [], "scheme": "http",
        "server": ("falcon", 8000), "client": ("127.0.0.1", 1),
    }
    return Request(scope)


class TestRoute:
    @pytest.fixture(autouse=True)
    def accumulator(self, monkeypatch):
        acc, self.sent = _accumulator()
        monkeypatch.setattr(routes, "_tick_accumulator", acc)
        self.acc = acc

    async def test_a_setconf_report_is_unwrapped_and_kept(self):
        response = await routes.comm_endpoint(_request(f"setconf|0|0|mmk_scene@{PAYLOAD}"))
        assert response.body == b""
        await self.acc.push(_event())
        await self.acc.force_tick()
        assert self.sent[0].scene.player.crosshair == "Lydia"
        assert [e.event_type for e in self.sent[0].events] == ["location"]  # no setconf event

    async def test_a_bare_mmk_scene_event_works_too(self):
        await routes.comm_endpoint(_request(f"mmk_scene|0|0|{PAYLOAD}"))
        assert self.acc.get_scene_age() is not None

    async def test_other_setconf_events_still_flow_as_events(self):
        await routes.comm_endpoint(_request("setconf|0|0|player_naked@1"))
        await self.acc.force_tick()
        assert [e.event_type for e in self.sent[0].events] == ["setconf"]
        assert self.acc.get_scene_age() is None

    async def test_a_scene_report_does_not_fire_a_tick_by_itself(self):
        await routes.comm_endpoint(_request(f"setconf|0|0|mmk_scene@{PAYLOAD}"))
        await self.acc.force_tick()
        assert self.sent == []  # nothing to ship: the scene waits for the next tick that has something

    async def test_a_malformed_report_is_dropped_quietly(self):
        response = await routes.comm_endpoint(_request("setconf|0|0|mmk_scene@garbage"))
        assert response.body == b"" and self.acc.get_scene_age() is None
