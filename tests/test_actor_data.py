"""Structured actor state the plugin POSTs to /gamedata.php now reaches Progeny on the tick (it used to be dropped)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from falcon.api import routes
from falcon.src.event_parsers import MAX_INVENTORY_ENTRIES, parse_gamedata
from falcon.src.gamedata_dump import MAX_LOG_LINES, GamedataDump, hands_of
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


@pytest.fixture(autouse=True)
def _dump_to_tmp(monkeypatch, tmp_path):
    """The route writes a debug dump; never into the repo."""
    monkeypatch.setattr(routes, "_gamedata_dump", GamedataDump(tmp_path / "dump", enabled=True))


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


HANDS_BODY = {"actor_name": "Farengar", "actor_type": "npc", "gamets": 1,
              "equipment": {"left_hand": {"baseid": "0001CB2B", "name": "Flames"},
                            "right_hand": {"baseid": "0001CB2C", "name": "Staff of Magelight"},
                            "armor": {"baseid": "00012E49", "name": "Mage Robes"}}}


class TestDump:
    def test_the_latest_full_body_is_kept_per_actor_and_kind(self, tmp_path):
        dump = GamedataDump(tmp_path, enabled=True)
        body = json.dumps(HANDS_BODY)
        dump.record(body, parse_gamedata(body))
        written = json.loads((tmp_path / "Farengar__equipment.json").read_text(encoding="utf-8"))
        assert written == HANDS_BODY
        assert (tmp_path / "bodies.jsonl").read_text(encoding="utf-8").count("\n") == 1

    def test_one_file_per_kind_of_a_body_and_unsafe_names_are_made_safe(self, tmp_path):
        dump = GamedataDump(tmp_path, enabled=True)
        body = json.dumps({"actor_name": "../Evil: Name", "stats": {"health": 1}, "items": [1]})
        dump.record(body, parse_gamedata(body))
        names = sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".json")
        assert names == ["Evil_Name__inventory.json", "Evil_Name__stats.json"]
        assert all(p.parent == tmp_path for p in tmp_path.iterdir())

    def test_hands_are_logged_when_they_change_and_only_then(self, tmp_path, caplog):
        dump = GamedataDump(tmp_path, enabled=True)
        body = json.dumps(HANDS_BODY)
        with caplog.at_level("INFO", logger="falcon.src.gamedata_dump"):
            dump.record(body, parse_gamedata(body))
            dump.record(body, parse_gamedata(body))
            changed = json.dumps(dict(HANDS_BODY, equipment={"left_hand": {"name": ""}, "right_hand": {"name": "Iron Dagger"}}))
            dump.record(changed, parse_gamedata(changed))
        lines = [r.message for r in caplog.records if "Equipment hands" in r.message]
        assert len(lines) == 2
        assert "left_hand=Flames" in lines[0] and "right_hand=Staff of Magelight" in lines[0]
        assert "left_hand=-" in lines[1] and "right_hand=Iron Dagger" in lines[1]

    def test_the_jsonl_is_capped(self, tmp_path):
        dump = GamedataDump(tmp_path, enabled=True)
        body = json.dumps(HANDS_BODY)
        for _ in range(MAX_LOG_LINES + 25):
            dump.record(body, parse_gamedata(body))
        assert (tmp_path / "bodies.jsonl").read_text(encoding="utf-8").count("\n") == MAX_LOG_LINES

    def test_off_means_nothing_is_written(self, tmp_path):
        dump = GamedataDump(tmp_path / "off", enabled=False)
        body = json.dumps(HANDS_BODY)
        dump.record(body, parse_gamedata(body))
        assert not (tmp_path / "off").exists()

    def test_a_disk_error_never_escapes(self, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("x")
        GamedataDump(blocker / "sub", enabled=True).record(json.dumps(HANDS_BODY), parse_gamedata(json.dumps(HANDS_BODY)))

    def test_hands_of_reads_objects_strings_and_nothing(self):
        assert hands_of({"left_hand": {"name": "Flames"}, "armor": {"name": "x"}, "rightHand": "Sword"}) == {
            "left_hand": "Flames", "rightHand": "Sword"}
        assert hands_of(None) == {} and hands_of([1]) == {}


class TestRouteWritesTheDump:
    async def test_a_post_leaves_its_full_body_on_disk(self, monkeypatch, tmp_path):
        monkeypatch.setattr(routes, "_gamedata_dump", GamedataDump(tmp_path / "d", enabled=True))
        monkeypatch.setattr(routes, "_tick_accumulator", TickAccumulator(interval_seconds=60.0, on_package=_sink))
        await routes.comm_endpoint_catchall(FakeRequest(HANDS_BODY))
        assert json.loads((tmp_path / "d" / "Farengar__equipment.json").read_text(encoding="utf-8")) == HANDS_BODY


# Bodies exactly as the plugin sent them on 2026-12-25 (gamedata_dump/), shortened.
REAL_EQUIPMENT = {
    "actor_name": "Faendal", "actor_type": "npc",
    "equipment": {"amulet": {"baseid": "", "name": ""}, "armor": {"baseid": "0006C1D9", "name": "Clothes"},
                  "backpack": {"baseid": "", "name": ""}, "boots": {"baseid": "000209A5", "name": "Boots"},
                  "cape": {"baseid": "", "name": ""}, "gloves": {"baseid": "", "name": ""},
                  "helmet": {"baseid": "", "name": ""}, "left_hand": {"baseid": "", "name": ""},
                  "right_hand": {"baseid": "00013985", "name": "Hunting Bow"}, "ring": {"baseid": "", "name": ""}},
    "gamets": 6395334, "timestamp": "19378416145400", "type": "equipment"}
REAL_ITEMS = {"actor_name": "Ken", "actor_type": "player", "gamets": 1, "timestamp": "1", "type": "inventory",
              "items": [{"baseid": "00034C5E", "count": 1, "name": "Ale"}]}
REAL_FURNITURE = {"actor_name": "Faendal", "actor_type": "npc", "furniture": "", "gamets": 6259663,
                  "timestamp": "19319573718700", "type": "furniture"}
REAL_SPELLS = {"actor_name": "Alvor", "actor_type": "npc", "gamets": 7666158, "timestamp": "1", "type": "spells",
               "spells": [{"baseid": "FE174803", "casting_type": 0, "delivery": 0, "name": "Attack Speed Controller NPC Ability"}]}
REAL_STATS = {"actor_name": "Alvor", "actor_type": "npc", "gamets": 7818279, "timestamp": "2", "type": "stats",
              "stats": {"health": 50.89, "health_max": 131.0, "level": 10, "magicka": 68.0, "magicka_max": 68.0,
                        "scale": 1.01, "stamina": 25.3, "stamina_max": 86.0}}


class TestRealBodies:
    @pytest.mark.parametrize("body, kind", [
        (REAL_EQUIPMENT, "equipment"), (REAL_ITEMS, "inventory"), (REAL_FURNITURE, "furniture"),
        (REAL_SPELLS, "spells"), (REAL_STATS, "stats")])
    def test_a_real_body_is_exactly_one_update_of_its_kind(self, body, kind):
        updates = parse_gamedata(json.dumps(body))
        assert [u["kind"] for u in updates] == [kind]  # the body's own `type` key is not a second update

    def test_an_empty_furniture_name_means_not_using_any_and_passes_through(self):
        (update,) = parse_gamedata(json.dumps(REAL_FURNITURE))
        assert update["data"] == ""

    def test_the_hands_of_a_real_equipment_body(self):
        (update,) = parse_gamedata(json.dumps(REAL_EQUIPMENT))
        assert hands_of(update["data"]) == {"left_hand": "", "right_hand": "Hunting Bow"}


class TestConcurrentWrites:
    def test_bodies_written_from_many_threads_never_interleave(self, tmp_path):
        import threading

        dump = GamedataDump(tmp_path, enabled=True)
        big = {"actor_name": "Ken", "actor_type": "player", "type": "spells",
               "spells": [{"baseid": f"FE{n:06X}", "casting_type": 0, "delivery": 0, "name": "Bedroll Spell NPCs"} for n in range(400)]}
        small = {"actor_name": "Faendal", "actor_type": "npc", "type": "stats", "stats": {"health": 1.0}}
        bodies = [json.dumps(big), json.dumps(small)] * 12

        def work(body):
            dump.record(body, parse_gamedata(body))

        threads = [threading.Thread(target=work, args=(b,)) for b in bodies]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        lines = (tmp_path / "bodies.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(bodies)
        assert all(json.loads(line) for line in lines)  # every line is one whole body
        assert json.loads((tmp_path / "Ken__spells.json").read_text(encoding="utf-8"))["spells"][399]["baseid"] == "FE00018F"


class TestRepeatsAreNotNews:
    async def test_an_identical_repeat_is_not_sent_again(self):
        packages = []

        async def collect(package):
            packages.append(package)

        acc = TickAccumulator(interval_seconds=60.0, on_package=collect)
        assert acc.update_actor_data(parse_gamedata(json.dumps(REAL_FURNITURE))) == 1
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="x"))
        await acc.force_tick()
        assert len(packages[0].actor_data) == 1
        later = dict(REAL_FURNITURE, gamets=9999999, timestamp="2")  # same state, newer clock
        assert acc.update_actor_data(parse_gamedata(json.dumps(later))) == 0
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=2.0, raw_data="y"))
        await acc.force_tick()
        assert packages[1].actor_data == []

    async def test_a_real_change_is_sent(self):
        packages = []

        async def collect(package):
            packages.append(package)

        acc = TickAccumulator(interval_seconds=60.0, on_package=collect)
        acc.update_actor_data(parse_gamedata(json.dumps(REAL_FURNITURE)))
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="x"))
        await acc.force_tick()
        sitting = dict(REAL_FURNITURE, furniture="Tavern Chair")
        assert acc.update_actor_data(parse_gamedata(json.dumps(sitting))) == 1
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=2.0, raw_data="y"))
        await acc.force_tick()
        assert packages[1].actor_data[0].data == "Tavern Chair"

    async def test_a_repeat_does_not_cancel_something_still_waiting_for_the_tick(self):
        packages = []

        async def collect(package):
            packages.append(package)

        acc = TickAccumulator(interval_seconds=60.0, on_package=collect)
        acc.update_actor_data(parse_gamedata(json.dumps(REAL_STATS)))
        acc.update_actor_data(parse_gamedata(json.dumps(REAL_STATS)))  # the same body again before any tick
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="x"))
        await acc.force_tick()
        assert len(packages[0].actor_data) == 1

    async def test_a_reconnect_still_sends_everything_even_if_unchanged(self):
        packages = []

        async def collect(package):
            packages.append(package)

        acc = TickAccumulator(interval_seconds=60.0, on_package=collect)
        acc.update_actor_data(parse_gamedata(json.dumps(REAL_STATS)))
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="x"))
        await acc.force_tick()
        acc.mark_actor_data_dirty()
        await acc.push(TypedEvent(event_type="infonpc", local_ts="t", game_ts=2.0, raw_data="y"))
        await acc.force_tick()
        assert len(packages[1].actor_data) == 1

    def test_the_same_data_for_a_different_kind_or_actor_is_its_own_entry(self):
        acc = TickAccumulator(interval_seconds=60.0, on_package=_sink)
        a = dict(REAL_FURNITURE)
        b = dict(REAL_FURNITURE, actor_name="Sven")
        assert acc.update_actor_data(parse_gamedata(json.dumps(a)) + parse_gamedata(json.dumps(b))) == 2
