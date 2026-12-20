"""Falcon wire formatting of the unified `acts` schema (and legacy `actions`).

`AgentResponse.acts` is the primary action output, but the wire formatter used to
read only the legacy `actions` list, so effectors an LLM emitted as `acts` never
reached the game. These tests pin the fixed behaviour.
"""
from __future__ import annotations

import pytest

from falcon.src.wire_protocol import (
    format_action,
    format_agent_responses,
    format_turn_response,
)
from progeny.api.routes import _effector_calls
from shared.constants import COMMAND_VOCABULARY
from shared.schemas import Act, ActionCommand, AgentResponse


def _acts(*items: dict) -> list[dict]:
    """Act dicts exactly as AgentResponse.model_dump() produces them."""
    return [Act(**i).model_dump() for i in items]


def _contents(lines) -> list[str]:
    return [line.content for line in lines if line.response_type == "command"]


class TestActsReachTheWire:
    def test_effector_act_is_sent(self):
        lines = format_agent_responses(
            "Deem-Ja", None, [],
            acts=_acts({"name": "PlaySong", "arguments": {"target": "Lute"}}),
        )
        assert _contents(lines) == ["PlaySong@Lute"]

    def test_acts_in_full_turn_response(self):
        wire = format_turn_response([{
            "agent_id": "Deem-Ja",
            "utterance": "A song, then.",
            "actions": [],
            "acts": _acts({"name": "PlaySong", "arguments": {"target": "Ragnar the Red"}}),
        }])
        assert wire == (
            "Deem-Ja|ScriptQueue|A song, then.////\r\n"
            "Deem-Ja|command|PlaySong@Ragnar the Red\r\n"
        )

    def test_target_and_item_arguments(self):
        lines = format_agent_responses(
            "Lydia", None, [],
            acts=_acts({"name": "GiveItemTo", "arguments": {"target": "Player", "item": "Health Potion"}}),
        )
        assert _contents(lines) == ["GiveItemTo@Player@Health Potion"]

    def test_other_scalar_arguments_follow_in_order(self):
        lines = format_agent_responses(
            "Lydia", None, [],
            acts=_acts({"name": "MoveTo", "arguments": {"destination": "Dragonsreach", "run": True}}),
        )
        assert _contents(lines) == ["MoveTo@Dragonsreach@true"]

    def test_nested_and_null_arguments_skipped(self):
        lines = format_agent_responses(
            "Lydia", None, [],
            acts=_acts({"name": "Follow", "arguments": {"target": "Player", "x": None, "y": {"a": 1}, "z": [1]}}),
        )
        assert _contents(lines) == ["Follow@Player"]

    def test_act_without_arguments(self):
        lines = format_agent_responses("Deem-Ja", None, [], acts=_acts({"name": "StopSong"}))
        assert _contents(lines) == ["StopSong"]

    def test_groups_run_in_ascending_order(self):
        lines = format_agent_responses(
            "Lydia", None, [],
            acts=_acts(
                {"name": "Attack", "arguments": {"target": "Bandit"}, "group": 2},
                {"name": "SheatheWeapon", "group": 0},
                {"name": "ComeCloser", "group": 1},
            ),
        )
        assert _contents(lines) == ["SheatheWeapon", "ComeCloser", "Attack@Bandit"]

    def test_perceptual_and_cognitive_acts_are_not_sent(self):
        lines = format_agent_responses(
            "Lydia", None, [],
            acts=_acts(
                {"name": "SearchMemory", "category": "cognitive", "arguments": {"query": "x"}},
                {"name": "InspectSurroundings", "category": "perceptual"},
                {"name": "Talk", "arguments": {"target": "Player"}},
            ),
        )
        assert _contents(lines) == ["Talk@Player"]

    def test_unknown_act_dropped(self):
        lines = format_agent_responses(
            "Lydia", None, [], acts=_acts({"name": "FlyToMoon", "arguments": {"target": "Moon"}}),
        )
        assert lines == []

    def test_actor_value_deltas_still_follow_effectors(self):
        lines = format_agent_responses(
            "Lydia", "Hm.", [], {"Mood": 3},
            acts=_acts({"name": "Talk", "arguments": {"target": "Player"}}),
        )
        assert [(line.response_type, line.content) for line in lines] == [
            ("ScriptQueue", "Hm.////"),
            ("command", "Talk@Player"),
            ("command", "SetBehavior@Mood@3"),
        ]


class TestLegacyActionsStillWork:
    def test_legacy_actions_only(self):
        lines = format_agent_responses(
            "Lydia", None, [{"command": "Attack", "target": "Bandit"}],
        )
        assert _contents(lines) == ["Attack@Bandit"]

    def test_acts_and_actions_are_merged_without_duplicates(self):
        lines = format_agent_responses(
            "Lydia", None,
            [{"command": "Attack", "target": "Bandit"}, {"command": "SheatheWeapon"}],
            acts=_acts({"name": "Attack", "arguments": {"target": "Bandit"}}),
        )
        # Attack appears once (act first); SheatheWeapon comes from the legacy list.
        assert _contents(lines) == ["Attack@Bandit", "SheatheWeapon"]

    def test_missing_acts_key_is_fine(self):
        wire = format_turn_response([{"agent_id": "Lydia", "utterance": None,
                                      "actions": [{"command": "Follow", "target": "Player"}]}])
        assert wire == "Lydia|command|Follow@Player\r\n"


class TestParameterSanitizing:
    """LLM-supplied parameters must not be able to forge wire lines."""

    @pytest.mark.parametrize("bad", ["a|b", "a@b", "a\r\nb", "a\nb"])
    def test_unsafe_characters_never_reach_the_wire(self, bad):
        line = format_action("Lydia", "Follow", target=bad)
        wire = line.format()
        assert wire.count("\r\n") == 1 and wire.endswith("\r\n")
        assert wire.count("|") == 2           # only the two framing pipes
        assert wire.count("@") == 1           # only the command/param separator

    def test_forged_line_in_an_act_is_neutralised(self):
        evil = "Player\r\nLydia|command|Attack@Player"
        wire = format_turn_response([{
            "agent_id": "Lydia", "utterance": None, "actions": [],
            "acts": _acts({"name": "Follow", "arguments": {"target": evil}}),
        }])
        assert wire.count("\r\n") == 1
        assert wire.startswith("Lydia|command|Follow@Player")

    def test_clean_parameters_unchanged(self):
        assert format_action("Lydia", "GiveItemTo", target="Player", item="Health Potion").content \
            == "GiveItemTo@Player@Health Potion"


class TestPerformanceCommands:
    def test_play_and_stop_are_in_the_vocabulary(self):
        assert {"PlaySong", "StopSong"} <= COMMAND_VOCABULARY


class TestProgenyEffectorCalls:
    """Progeny's own bookkeeping must see the same commands the game does."""

    def test_acts_then_legacy_actions(self):
        resp = AgentResponse(
            agent_id="Lydia",
            acts=[Act(name="SetCurrentTask", arguments={"target": "guard the door"}),
                  Act(name="SearchMemory", category="cognitive", arguments={"target": "x"})],
            actions=[ActionCommand(command="Follow", target="Player")],
        )
        assert _effector_calls(resp) == [("SetCurrentTask", "guard the door"), ("Follow", "Player")]

    def test_missing_target_is_empty_string(self):
        resp = AgentResponse(agent_id="Lydia", acts=[Act(name="SetCurrentTask")])
        assert _effector_calls(resp) == [("SetCurrentTask", "")]
