"""Falcon reads the player's name from the game's `playerinfo` event and stamps it on every tick.

The wire sample is the real one from the 2026-06-09 session (it arrives once per load, just before
`init`): playerinfo|31536682882300|4609179|level:1,name:"Ken",race:"Nord"
"""
from __future__ import annotations

import base64

import pytest

from falcon.src.event_parsers import parse_playerinfo, parse_typed_data
from falcon.src.tick_accumulator import TickAccumulator
from falcon.src.wire_protocol import parse_event
from shared.schemas import TickPackage, TypedEvent

REAL_PAYLOAD = 'level:1,name:"Ken",race:"Nord"'


def _event(event_type: str, raw: str = "", parsed: dict | None = None, ts: float = 1.0) -> TypedEvent:
    return TypedEvent(event_type=event_type, local_ts="t", game_ts=ts, raw_data=raw, parsed_data=parsed)


def _playerinfo(payload: str = REAL_PAYLOAD) -> TypedEvent:
    return _event("playerinfo", payload, parse_typed_data("playerinfo", payload))


class TestParsePlayerinfo:
    def test_the_real_wire_sample(self):
        assert parse_playerinfo(REAL_PAYLOAD) == {"level": 1, "name": "Ken", "race": "Nord"}

    def test_the_real_base64_line_decodes_and_parses(self):
        line = base64.b64decode(
            "cGxheWVyaW5mb3wzMTUzNjY4Mjg4MjMwMHw0NjA5MTc5fGxldmVsOjEsbmFtZToiS2VuIixyYWNlOiJOb3JkIg=="
        ).decode()
        parsed = parse_event(line)
        assert parsed is not None and parsed.event_type == "playerinfo"
        assert parse_typed_data(parsed.event_type, parsed.data)["name"] == "Ken"

    def test_a_comma_inside_a_quoted_name_stays_in_the_name(self):
        assert parse_playerinfo('level:3,name:"Ken, Jr.",race:"Nord"')["name"] == "Ken, Jr."

    def test_an_escaped_quote_inside_the_name(self):
        assert parse_playerinfo(r'level:3,name:"Ken \"Dragon\" O",race:"Nord"')["name"] == 'Ken "Dragon" O'

    def test_a_non_numeric_level_is_kept_as_text(self):
        assert parse_playerinfo('level:?,name:"Ken"')["level"] == "?"

    def test_keys_are_case_folded_and_order_does_not_matter(self):
        assert parse_playerinfo('race:"Nord",NAME:"Ken"') == {"race": "Nord", "name": "Ken"}

    @pytest.mark.parametrize("payload", ["", "level:1,race:\"Nord\"", 'name:""', 'name:"   "', "garbage"])
    def test_no_name_means_none(self, payload):
        assert parse_playerinfo(payload) is None

    def test_the_dispatcher_routes_it(self):
        assert parse_typed_data("playerinfo", REAL_PAYLOAD)["race"] == "Nord"


class TestPlayerNameOnTicks:
    @staticmethod
    def _accumulator():
        sent: list[TickPackage] = []

        async def collect(package: TickPackage) -> None:
            sent.append(package)

        return TickAccumulator(interval_seconds=60.0, on_package=collect), sent

    async def test_a_tick_carries_the_name_once_playerinfo_arrived(self):
        acc, sent = self._accumulator()
        await acc.push(_playerinfo())
        await acc.force_tick()
        assert sent[0].player_name == "Ken"
        assert acc.get_player_name() == "Ken"

    async def test_there_is_no_name_before_playerinfo(self):
        acc, sent = self._accumulator()
        await acc.push(_event("location", "Whiterun"))
        await acc.force_tick()
        assert sent[0].player_name is None and acc.get_player_name() is None

    async def test_every_later_tick_carries_it_too(self):
        acc, sent = self._accumulator()
        await acc.push(_playerinfo())
        await acc.force_tick()
        await acc.push(_event("location", "Whiterun"))
        await acc.force_tick()
        assert [p.player_name for p in sent] == ["Ken", "Ken"]

    async def test_init_does_not_forget_it(self):
        """playerinfo precedes init, and init clears the NPC registry; the name must survive that."""
        acc, sent = self._accumulator()
        await acc.push(_playerinfo())
        await acc.clear_npcs()  # what routes.py does on `init`
        await acc.push(_event("init", "dll"))
        await acc.force_tick()
        assert sent[0].player_name == "Ken"

    async def test_a_new_game_replaces_the_name(self):
        acc, sent = self._accumulator()
        await acc.push(_playerinfo())
        await acc.force_tick()
        await acc.push(_playerinfo('level:5,name:"Aela",race:"Nord"'))
        await acc.force_tick()
        assert [p.player_name for p in sent] == ["Ken", "Aela"]

    async def test_an_unparseable_playerinfo_keeps_the_old_name(self):
        acc, sent = self._accumulator()
        await acc.push(_playerinfo())
        await acc.push(_playerinfo("garbage"))
        await acc.force_tick()
        assert sent[0].player_name == "Ken"

    async def test_the_playerinfo_event_itself_still_rides_the_tick_with_parsed_data(self):
        acc, sent = self._accumulator()
        await acc.push(_playerinfo())
        await acc.force_tick()
        event = sent[0].events[0]
        assert event.event_type == "playerinfo" and event.parsed_data["name"] == "Ken"
