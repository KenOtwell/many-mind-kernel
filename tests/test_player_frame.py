"""The player frame (Ken, 2026-12-19): the NPCs are told who the player is, in the stable scene layer.

Name comes from Falcon (`TickPackage.player_name`, read from the game's `playerinfo`). Sex comes from the game if its
`playerinfo` carries one; the only real sample (2026-06-09) has level, name and race, so it is "male" unless
MMK_PLAYER_SEX says otherwise. "Dragonborn" is deliberately not part of it (measured 2026-12-19: the title spread into
every NPC's speech).
"""
from __future__ import annotations

import json

import pytest

from falcon.src.event_parsers import parse_playerinfo
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import (
    DEFAULT_PLAYER_SEX, AgentBuffer, EventAccumulator, TurnContext, normalize_sex,
)
from progeny.src.prompt_formatter import SYSTEM_PROMPT, build_prompt, build_shared_prefix
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_inputtext_event, prompt_payload

REAL_PAYLOAD = 'level:1,name:"Ken",race:"Nord"'   # the 2026-06-09 session


def _playerinfo(payload: str = REAL_PAYLOAD) -> TypedEvent:
    return TypedEvent(event_type="playerinfo", local_ts="t", game_ts=1.0, raw_data=payload,
                      parsed_data=parse_playerinfo(payload))


def _turn(acc: EventAccumulator, *, name: str | None = None, events: list[TypedEvent] | None = None) -> TurnContext:
    package = TickPackage(events=[*(events or []), make_inputtext_event("Hello")], active_npc_ids=["Lydia"],
                          tick_interval_ms=2000, player_name=name)
    ctx = acc.ingest(package)
    assert ctx is not None
    return ctx


@pytest.fixture(autouse=True)
def _no_env_sex(monkeypatch):
    monkeypatch.delenv("MMK_PLAYER_SEX", raising=False)


class TestWhatTheFrameHolds:
    def test_before_the_game_has_said_anything_it_is_the_default_sex_and_no_name(self):
        assert EventAccumulator().player_frame() == {"sex": DEFAULT_PLAYER_SEX} == {"sex": "male"}

    def test_the_name_is_the_one_falcon_stamps_on_the_tick(self):
        assert _turn(EventAccumulator(), name="Ken").player == {"name": "Ken", "sex": "male"}

    def test_the_real_playerinfo_sample_gives_the_name_and_no_sex(self):
        acc = EventAccumulator()
        ctx = _turn(acc, events=[_playerinfo()])
        assert ctx.player == {"name": "Ken", "sex": "male"} and acc.player_sex is None

    def test_a_sex_in_playerinfo_wins_over_the_default(self):
        acc = EventAccumulator()
        ctx = _turn(acc, events=[_playerinfo('level:1,name:"Aela",race:"Nord",sex:"female"')])
        assert ctx.player == {"name": "Aela", "sex": "female"}

    @pytest.mark.parametrize("key, value, expected", [("sex", "Female", "female"), ("gender", "male", "male"),
                                                       ("sex", "F", "female"), ("sex", " M ", "male")])
    def test_sex_or_gender_in_any_common_spelling(self, key, value, expected):
        acc = EventAccumulator()
        _turn(acc, events=[_playerinfo(f'name:"X",{key}:"{value}"')])
        assert acc.player_frame()["sex"] == expected

    def test_a_value_that_is_not_a_sex_is_ignored_and_the_default_stands(self, caplog):
        acc = EventAccumulator()
        with caplog.at_level("WARNING"):
            _turn(acc, events=[_playerinfo('name:"X",sex:"2"')])
        assert acc.player_frame()["sex"] == "male" and "not male or female" in caplog.text

    def test_the_operator_can_set_it_when_the_game_does_not_say(self, monkeypatch):
        monkeypatch.setenv("MMK_PLAYER_SEX", "female")
        assert EventAccumulator().player_frame()["sex"] == "female"

    def test_the_games_word_beats_the_operators(self, monkeypatch):
        monkeypatch.setenv("MMK_PLAYER_SEX", "female")
        acc = EventAccumulator()
        _turn(acc, events=[_playerinfo('name:"X",sex:"male"')])
        assert acc.player_frame()["sex"] == "male"

    def test_a_junk_environment_value_falls_back_to_the_default(self, monkeypatch):
        monkeypatch.setenv("MMK_PLAYER_SEX", "banana")
        assert EventAccumulator().player_frame()["sex"] == "male"

    def test_it_survives_init_like_the_name_does(self):
        acc = EventAccumulator()
        _turn(acc, events=[_playerinfo('name:"Aela",sex:"female"')])
        acc._handle_reset()
        assert acc.player_frame() == {"name": "Aela", "sex": "female"}

    def test_there_is_no_dragonborn_datum(self):
        assert "dragon" not in json.dumps(_turn(EventAccumulator(), name="Ken").player).lower()

    def test_normalize_sex(self):
        assert [normalize_sex(v) for v in ("male", "FEMALE", "m", "f", "", None, "x", 1)] == [
            "male", "female", "male", "female", None, None, None, None]


def _ctx(player: dict | None) -> TurnContext:
    return TurnContext(player_input="hi", agent_buffers={"Lydia": AgentBuffer(agent_id="Lydia")},
                       active_npc_ids=["Lydia"], world_events=[], session_events=[],
                       player=player if player is not None else {})


ROSTER = [ScheduledAgent(agent_id="Lydia", tier=0, ticks_since_last_action=0)]


class TestInThePrompt:
    def test_it_is_in_the_per_call_layer_not_the_stable_one(self):
        """What an NPC is told the player is called depends on whether it has been introduced (progeny/src/player_name.py), so the
        entry must not be in the layer every NPC shares: the shared prefix stays the same bytes whoever knows the name."""
        messages = build_prompt(_ctx({"name": "Ken", "sex": "male"}), ROSTER, split_stable=True)
        stable = json.loads(messages[1]["content"])["group_context_stable"]
        assert "player" not in stable
        rest = json.loads(messages[2]["content"].split("\n\n")[0])
        assert rest["group_context"]["player"] == {"name": "Ken", "sex": "male"}

    def test_the_merged_layout_carries_it_too(self):
        data = prompt_payload(build_prompt(_ctx({"name": "Ken", "sex": "male"}), ROSTER, split_stable=False))
        assert data["group_context"]["player"] == {"name": "Ken", "sex": "male"}

    def test_a_caller_that_gives_none_gets_no_player_key(self):
        data = prompt_payload(build_prompt(_ctx(None), ROSTER))
        assert "player" not in data["group_context"]

    def test_the_stable_message_stays_byte_identical_while_the_frame_does(self):
        a, b = _ctx({"name": "Ken", "sex": "male"}), _ctx({"name": "Ken", "sex": "male"})
        b.player_input = "Something else entirely"
        assert build_shared_prefix(a, ["Lydia"]) == build_shared_prefix(b, ["Lydia"])

    def test_the_system_prompt_says_what_the_block_is(self):
        assert "player: who the player is" in SYSTEM_PROMPT and "name" in SYSTEM_PROMPT and "sex" in SYSTEM_PROMPT

    def test_the_flushed_turn_context_feeds_the_prompt(self):
        ctx = _turn(EventAccumulator(), name="Ken")
        data = prompt_payload(build_prompt(ctx, ROSTER))
        assert data["group_context"]["player"] == {"name": "Ken", "sex": "male"}
