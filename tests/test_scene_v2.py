"""Scene poll version 2: the player's sex and the hostile creatures (papyrus/MMKSetBehavior.psc)."""
from __future__ import annotations

import pytest

from falcon.src.event_parsers import parse_mmk_scene
from falcon.src.tick_accumulator import TickAccumulator

V2 = (
    "S~2~3000;P~100~200~300~90~Bryst~1;"
    "N~Bryst~110~210~300~45~10~-5~14~DC~Iron Sword~;"
    "H~Bear~900~950~300~1203~CLP~Bryst;"
    "H~Wolf~-400~120~310~2400~~"
)


class TestParse:
    def test_the_player_sex_code_becomes_a_word(self):
        scene = parse_mmk_scene(V2)
        assert scene["player"]["sex"] == "female"
        assert parse_mmk_scene("S~2~3000;P~1~2~3~0~~0")["player"]["sex"] == "male"

    @pytest.mark.parametrize("payload", ["S~1~3000;P~1~2~3~0~", "S~2~3000;P~1~2~3~0~~", "S~2~3000;P~1~2~3~0~~x"])
    def test_no_or_unknown_sex_is_none(self, payload):
        assert parse_mmk_scene(payload)["player"]["sex"] is None

    def test_hostiles_carry_position_distance_and_flags(self):
        bear, wolf = parse_mmk_scene(V2)["hostiles"]
        assert (bear["name"], bear["x"], bear["distance"]) == ("Bear", 900.0, 1203.0)
        assert (bear["in_combat"], bear["player_sees"], bear["targets_player"], bear["target"]) == (True, True, True, "Bryst")
        assert (wolf["in_combat"], wolf["player_sees"], wolf["targets_player"], wolf["target"]) == (False, False, False, "")

    def test_agents_are_still_read_as_before(self):
        (npc,) = parse_mmk_scene(V2)["npcs"]
        assert (npc["name"], npc["drawn"], npc["in_combat"], npc["right_hand"]) == ("Bryst", True, True, "Iron Sword")

    def test_version_one_has_no_hostiles(self):
        assert parse_mmk_scene("S~1~3000;P~1~2~3~0~;N~Bryst~1~2~3~0~0~0~5~~~")["hostiles"] == []

    def test_a_malformed_hostile_record_is_skipped(self):
        assert parse_mmk_scene("S~2~3000;P~1~2~3~0~~1;H~;H~Bear~1~2")["hostiles"] == []

    def test_an_actor_whose_name_holds_the_record_separator_costs_only_that_actor(self):
        # `;` ends a record, so a display name with one is split in two; neither half is a valid record.
        scene = parse_mmk_scene("S~2~3000;P~1~2~3~0~~0;N~Dar;the Brave~1~2~3~0~0~0~5~~~;"
                                "N~Bryst~110~210~300~45~10~-5~14~DC~Iron Sword~;H~Bear~900~950~300~1203~CLP~Bryst")
        assert [n["name"] for n in scene["npcs"]] == ["Bryst"]
        assert [h["name"] for h in scene["hostiles"]] == ["Bear"]


async def sink(package):
    return None


class TestAccumulator:
    def test_the_snapshot_keeps_hostiles_and_sex(self):
        acc = TickAccumulator(interval_seconds=60.0, on_package=sink)
        assert acc.update_scene(parse_mmk_scene(V2))
        scene = acc._scene
        assert scene.player.sex == "female" and [h.name for h in scene.hostiles] == ["Bear", "Wolf"]
        assert scene.hostiles[0].targets_player

    def test_a_hostile_is_logged_when_seen_and_when_its_combat_state_changes_not_every_poll(self, caplog):
        acc = TickAccumulator(interval_seconds=60.0, on_package=sink)
        with caplog.at_level("INFO", logger="falcon.src.tick_accumulator"):
            for _ in range(3):
                acc.update_scene(parse_mmk_scene(V2))
            assert sum("Hostile in scene: Bear" in r.message for r in caplog.records) == 1
            acc.update_scene(parse_mmk_scene(V2.replace("CLP", "L")))  # the bear stops fighting
        bear_lines = [r.message for r in caplog.records if "Hostile in scene: Bear" in r.message]
        assert len(bear_lines) == 2 and "in_combat=False" in bear_lines[1]

    async def test_the_sex_is_announced_once_as_a_playerinfo_event_progeny_already_reads(self):
        packages = []

        async def collect(package):
            packages.append(package)

        acc = TickAccumulator(interval_seconds=60.0, on_package=collect)
        acc._player_name = "Ken"
        assert await acc.note_player_sex("female")
        assert not await acc.note_player_sex("female")  # the poller repeats it every two seconds
        await acc.force_tick()
        events = [e for p in packages for e in p.events if e.event_type == "playerinfo"]
        assert len(events) == 1
        assert events[0].parsed_data == {"sex": "female", "name": "Ken"}
        assert acc.get_player_sex() == "female"

    async def test_a_change_is_announced_again_and_junk_is_ignored(self):
        acc = TickAccumulator(interval_seconds=60.0, on_package=sink)
        assert await acc.note_player_sex("male")
        assert not await acc.note_player_sex(None)
        assert not await acc.note_player_sex("unknown")
        assert await acc.note_player_sex("female")
