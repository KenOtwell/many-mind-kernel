"""Structured actor state the plugin POSTs to /gamedata.php now reaches Progeny on the tick (it used to be dropped)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from falcon.api import routes
from falcon.src.event_parsers import MAX_INVENTORY_ENTRIES, parse_gamedata
from falcon.src.tick_accumulator import TickAccumulator
from progeny.src.event_accumulator import EventAccumulator
from shared.schemas import TickPackage, TypedEvent

EQUIPMENT = {"actor_name": "Bryst", "actor_type": "npc", "gamets": 4736365,
             "equipment": {"amulet": {"baseid": "", "name": ""}, "armor": {"baseid": "00012E49", "name": "Iron Armor"}}}
STATS = {"actor_name": "Bryst", "actor_type": "npc", "gamets": 4736365, "stats": {"health": 108.0, "health_max": 108.0}}
ITEMS = {"actor_name": "Deem-Ja", "actor_type": "npc", "gamets": 4783711,
         "items": [{"baseid": "0003AD52", "count": 1, "name": "Gold"}]}
SPELLS = {"actor_name": "Deem-Ja", "actor_type": "npc", "gamets": 4783711, "spells": [{"baseid": "FE174803"}]}
FURNITURE = {"actor_name": "Deem-Ja", "actor_type": "npc", "furniture": "Invisible Chair Marker", "gamets": 5727653}
PLAYER = {"actor_name": "Ken", "actor_type": "player", "gamets": 4098011, "items": [{"baseid": "6700E09D", "count": 1}]}


class TestParse:
    def test_each_kind_becomes_one_update_with_the_plugins_data_unchanged(self):
        (eq,) = parse_gamedata(json.dumps(EQUIPMENT))
        assert (eq["actor_name"], eq["actor_type"], eq["kind"], eq["game_ts"]) == ("Bryst", "npc", "equipment", 4736365.0)
        assert eq["data"]["armor"]["name"] == "Iron Armor"
        assert parse_gamedata(json.dumps(STATS))[0]["kind"] == "stats"
        assert parse_gamedata(json.dumps(SPELLS))[0]["kind"] == "spells"
        (furn,) = parse_gamedata(json.dumps(FURNITURE))
        assert (furn["kind"], furn["data"]) == ("furniture", "Invisible Chair Marker")

    def test_items_are_called_inventory(self):
        (inv,) = parse_gamedata(json.dumps(ITEMS))
        assert inv["kind"] == "inventory" and inv["data"][0]["name"] == "Gold"

    def test_the_player_is_marked_as_the_player(self):
        assert parse_gamedata(json.dumps(PLAYER))[0]["actor_type"] == "player"

    def test_a_kind_the_plugin_adds_later_passes_through_under_its_own_name(self):
        (update,) = parse_gamedata(json.dumps({"actor_name": "Bryst", "gamets": 1, "factions": [1, 2]}))
        assert (update["kind"], update["data"]) == ("factions", [1, 2])

    def test_a_long_inventory_is_cut(self):
        body = json.dumps({"actor_name": "Bryst", "items": [{"n": i} for i in range(MAX_INVENTORY_ENTRIES + 50)]})
        assert len(parse_gamedata(body)[0]["data"]) == MAX_INVENTORY_ENTRIES

    @pytest.mark.parametrize("body", [
        pytest.param("", id="empty"),
        pytest.param("not json", id="not-json"),
        pytest.param("[1, 2]", id="a-list"),
        pytest.param("{}", id="no-name"),
        pytest.param('{"actor_name": ""}', id="blank-name"),
        pytest.param("[" * 100000, id="nested-too-deep"),
    ])
    def test_unusable_bodies_give_nothing_and_never_raise(self, body):
        assert parse_gamedata(body) == []


async def _sink(package):
    return None


class TestAccumulator:
    async def test_updates_ride_the_next_tick_once(self):
        packages = []

        async def collect(package):
            packages.append(package)

        acc = TickAccumulator(interval_seconds=60.0, on_package=collect)
        acc.update_actor_data(parse_gamedata(json.dumps(EQUIPMENT)) + parse_gamedata(json.dumps(ITEMS)))
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="x"))
        await acc.force_tick()
        assert {(u.actor_name, u.kind) for u in packages[0].actor_data} == {("Bryst", "equipment"), ("Deem-Ja", "inventory")}
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=2.0, raw_data="y"))
        await acc.force_tick()
        assert packages[1].actor_data == []  # nothing new: not sent again

    async def test_only_the_latest_of_each_actor_and_kind_is_sent(self):
        packages = []

        async def collect(package):
            packages.append(package)

        acc = TickAccumulator(interval_seconds=60.0, on_package=collect)
        first = dict(STATS, stats={"health": 100.0, "health_max": 108.0})
        acc.update_actor_data(parse_gamedata(json.dumps(first)))
        acc.update_actor_data(parse_gamedata(json.dumps(STATS)))
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="x"))
        await acc.force_tick()
        (update,) = packages[0].actor_data
        assert update.data["health"] == 108.0

    async def test_everything_is_sent_again_after_a_reconnect(self):
        packages = []

        async def collect(package):
            packages.append(package)

        acc = TickAccumulator(interval_seconds=60.0, on_package=collect)
        acc.update_actor_data(parse_gamedata(json.dumps(EQUIPMENT)))
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="x"))
        await acc.force_tick()
        acc.mark_actor_data_dirty()
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=2.0, raw_data="y"))
        await acc.force_tick()
        assert len(packages[1].actor_data) == 1

    async def test_it_survives_a_session_reset(self):
        acc = TickAccumulator(interval_seconds=60.0, on_package=_sink)
        acc.update_actor_data(parse_gamedata(json.dumps(EQUIPMENT)))
        await acc.clear_npcs()
        assert ("Bryst", "equipment") in acc._actor_data

    def test_a_bad_update_is_skipped_not_fatal(self):
        acc = TickAccumulator(interval_seconds=60.0, on_package=_sink)
        assert acc.update_actor_data([{"kind": "stats"}, parse_gamedata(json.dumps(STATS))[0]]) == 1


class FakeRequest:
    def __init__(self, body: dict | str, path: str = "//gamedata.php") -> None:
        self._body = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
        self.method = "POST"
        self.query_params = {}
        self.url = SimpleNamespace(path=path, query="")
        self.headers = {"content-length": str(len(self._body))}

    async def body(self) -> bytes:
        return self._body


class TestRoute:
    async def test_a_post_is_kept_for_progeny_and_not_logged_as_malformed(self, monkeypatch, caplog):
        acc = TickAccumulator(interval_seconds=60.0, on_package=_sink)
        monkeypatch.setattr(routes, "_tick_accumulator", acc)
        with caplog.at_level("WARNING"):
            response = await routes.comm_endpoint_catchall(FakeRequest(EQUIPMENT))
        assert response.status_code == 200 and response.body == b""
        assert ("Bryst", "equipment") in acc._actor_data
        assert not [r for r in caplog.records if "Malformed" in r.message]

    async def test_an_unusable_post_is_answered_and_warned_about(self, monkeypatch, caplog):
        monkeypatch.setattr(routes, "_tick_accumulator", TickAccumulator(interval_seconds=60.0, on_package=_sink))
        with caplog.at_level("WARNING"):
            response = await routes.comm_endpoint_catchall(FakeRequest("not json"))
        assert response.status_code == 200
        assert any("gamedata.php: unusable body" in r.message for r in caplog.records)


class TestProgenyStore:
    def test_the_latest_of_each_kind_is_kept_per_actor(self):
        updates = parse_gamedata(json.dumps(EQUIPMENT)) + parse_gamedata(json.dumps(ITEMS)) + parse_gamedata(json.dumps(PLAYER))
        newer = dict(STATS, stats={"health": 50.0, "health_max": 108.0})
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[], actor_data=updates + parse_gamedata(json.dumps(STATS))))
        acc.ingest(TickPackage(events=[], actor_data=parse_gamedata(json.dumps(newer))))
        assert set(acc.actor_data["Bryst"]) == {"equipment", "stats"}
        assert acc.actor_data["Bryst"]["stats"].data["health"] == 50.0
        assert acc.actor_data["Deem-Ja"]["inventory"].data[0]["name"] == "Gold"
        assert acc.actor_data["Ken"]["inventory"].actor_type == "player"

    def test_an_older_falcon_without_the_field_still_works(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage.model_validate({"events": []}))
        assert acc.actor_data == {}
