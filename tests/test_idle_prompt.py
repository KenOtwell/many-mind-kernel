"""Idle-prompt framing and the location fallback (Ken, 2026-12-19; measured in the Living Doc entry of that date).

An idle turn is one nobody spoke in: an NPC prompted by a wake. It has no `player_input`, every agent's speaking_role is
"idle", and the role is defined next to the other three in the system prompt. The scene's location no longer reads
"Unknown" just because this tick carried no `location` event.
"""
from __future__ import annotations

import json

from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import AgentBuffer, EventAccumulator, TurnContext
from progeny.src.prompt_formatter import SYSTEM_PROMPT, build_prompt
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_inputtext_event, prompt_payload

IDS = ["Lydia", "Hulda"]
ROSTER = [ScheduledAgent(agent_id=n, tier=0, ticks_since_last_action=0) for n in IDS]
WAKES = {"Hulda": [{"what": "The player has left The Bannered Mare.", "seconds_ago": 5}]}


def _ctx(location: str = "", world_events: list[TypedEvent] | None = None) -> TurnContext:
    return TurnContext(player_input="", agent_buffers={n: AgentBuffer(agent_id=n) for n in IDS}, active_npc_ids=IDS,
                       world_events=world_events or [], session_events=[], location=location)


def _location_event(name: str) -> TypedEvent:
    return TypedEvent(event_type="location", local_ts="t", game_ts=1.0, raw_data=name)


class TestIdleTurn:
    def test_no_player_input_and_every_agent_is_idle(self):
        for split in (True, False):
            data = prompt_payload(build_prompt(_ctx(), ROSTER, all_active_npc_ids=IDS, wakes=WAKES,
                                               split_stable=split, idle=True))
            assert "player_input" not in data
            assert [a["speaking_role"] for a in data["agents"]] == ["idle", "idle"]

    def test_the_wake_reaches_the_agent_block(self):
        data = prompt_payload(build_prompt(_ctx(), ROSTER, all_active_npc_ids=IDS, wakes=WAKES, idle=True))
        hulda = next(a for a in data["agents"] if a["agent_id"] == "Hulda")
        assert hulda["wake"] == WAKES["Hulda"]

    def test_a_normal_turn_is_unchanged(self):
        ctx = _ctx()
        ctx.player_input = "Lydia, watch my back"
        data = prompt_payload(build_prompt(ctx, ROSTER, all_active_npc_ids=IDS, addressee_id="Lydia"))
        assert data["player_input"]["text"] == "Lydia, watch my back"
        assert [a["speaking_role"] for a in data["agents"]] == ["addressee", "bystander"]

    def test_idle_ignores_the_addressee_machinery(self):
        ctx = _ctx()
        ctx.player_input = "Lydia, watch my back"  # leftover text must not make anyone an addressee
        data = prompt_payload(build_prompt(ctx, ROSTER, all_active_npc_ids=IDS, addressee_id="Lydia", idle=True))
        assert {a["speaking_role"] for a in data["agents"]} == {"idle"}

    def test_the_stable_message_is_the_same_idle_or_not(self):
        a = build_prompt(_ctx(), ROSTER, all_active_npc_ids=IDS, split_stable=True)
        b = build_prompt(_ctx(), ROSTER, all_active_npc_ids=IDS, split_stable=True, idle=True)
        assert a[0] == b[0] and a[1] == b[1]


class TestTheRoleIsDefinedWithTheOthers:
    def test_the_role_list_names_idle_and_a_bullet_defines_it(self):
        roles = SYSTEM_PROMPT.split("SPEAKING ROLES:")[1].split("RESPONSE FORMAT:")[0]
        assert '"addressee", "bystander", "group_addressed" or "idle"' in roles
        assert "- idle:" in roles and "Silence is the default" in roles and "ONE short sentence" in roles

    def test_there_is_no_phantom_goals_field_in_the_idle_text(self):
        idle = SYSTEM_PROMPT.split("- idle:")[1].split("RESPONSE FORMAT:")[0]
        assert "goals" not in idle

    def test_idle_may_leave_out_unchanged_harmonics_and_memories(self):
        idle = SYSTEM_PROMPT.split("- idle:")[1].split("RESPONSE FORMAT:")[0]
        assert "Leave out updated_harmonics" in idle and "new_memories" in idle


class TestLocationFallback:
    def test_this_turns_own_location_event_wins(self):
        ctx = _ctx(location="Whiterun", world_events=[_location_event("The Bannered Mare")])
        stable = json.loads(build_prompt(ctx, ROSTER, all_active_npc_ids=IDS)[1]["content"])["group_context_stable"]
        assert stable["location"] == "The Bannered Mare"

    def test_without_one_the_accumulators_location_is_used(self):
        stable = json.loads(build_prompt(_ctx(location="Whiterun"), ROSTER, all_active_npc_ids=IDS)[1]["content"])
        assert stable["group_context_stable"]["location"] == "Whiterun"

    def test_with_neither_it_is_unknown(self):
        stable = json.loads(build_prompt(_ctx(), ROSTER, all_active_npc_ids=IDS)[1]["content"])
        assert stable["group_context_stable"]["location"] == "Unknown"

    def test_a_later_turn_with_no_location_event_still_knows_where_it_is(self):
        acc = EventAccumulator()
        first = acc.ingest(TickPackage(events=[_location_event("The Bannered Mare"), make_inputtext_event("Hi")],
                                       active_npc_ids=["Lydia"], tick_interval_ms=2000))
        second = acc.ingest(TickPackage(events=[make_inputtext_event("Hello again")],
                                        active_npc_ids=["Lydia"], tick_interval_ms=2000))
        assert first is not None and second is not None
        assert not any(e.event_type == "location" for e in second.world_events)  # the event was flushed with turn one
        roster = [ScheduledAgent(agent_id="Lydia", tier=0, ticks_since_last_action=0)]
        assert prompt_payload(build_prompt(second, roster))["group_context"]["location"] == "The Bannered Mare"
