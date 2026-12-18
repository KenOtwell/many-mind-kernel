"""`infonpc` status: the dead leave the active agent list; combat and hostile reach the prompt (2026-12-18).

Status annotations are the DLL's own (busy, dead, far away, hostile, in combat, LOOKING AT). Falcon sends them
as `beings[].status`; the raw wire string is the fallback.
"""
from __future__ import annotations

import json

from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.conversation_partner import Being, parse_being_list
from progeny.src.event_accumulator import AgentBuffer, EventAccumulator, TurnContext
from progeny.src.fact_pool import FactPool
from progeny.src.prompt_formatter import build_prompt, build_shared_prefix
from shared.schemas import SceneNpc, ScenePlayer, SceneSnapshot, TickPackage, TypedEvent
from tests.fixtures.factories import make_info_event, make_inputtext_event, prompt_payload

IDS = ["Hulda", "Mikael", "Saadia"]


def _infonpc(raw: str, parsed: dict | None = None) -> TypedEvent:
    return TypedEvent(event_type="infonpc", local_ts="2026-12-18T12:00:00", game_ts=700.0,
                      raw_data=raw, parsed_data=parsed)


def _beings(*entries: tuple) -> dict:
    """Falcon's parsed form: ("Bear", False, ["hostile"]) -> one being."""
    out = []
    for name, far, status in entries:
        being = {"name": name, "far_away": far}
        if status:
            being["status"] = list(status)
        out.append(being)
    return {"beings": out}


def _tick(*events: TypedEvent, active=IDS, scene=None) -> TickPackage:
    return TickPackage(events=list(events), active_npc_ids=list(active), scene=scene)


class TestParseBeingList:
    def test_the_raw_form_keeps_status_and_far_away_apart(self):
        raw = "(beings in range:Deem-Ja,Bear (hostile) (far away),Rabbit (far away),Bryst (dead),)"
        assert parse_being_list(raw) == [
            Being("Deem-Ja", False, frozenset()),
            Being("Bear", True, frozenset({"hostile"})),
            Being("Rabbit", True, frozenset()),
            Being("Bryst", False, frozenset({"dead"})),
        ]

    def test_falcons_parsed_form(self):
        parsed = _beings(("Bear", False, ["hostile"]), ("Hulda", False, ["in combat"]))
        assert parse_being_list("", parsed) == [
            Being("Bear", False, frozenset({"hostile"})),
            Being("Hulda", False, frozenset({"in combat"})),
        ]

    def test_two_of_a_name_stay_two_entries(self):
        raw = "(beings in range:Bear (hostile),Bear (hostile),)"
        assert [b.name for b in parse_being_list(raw)] == ["Bear", "Bear"]

    def test_unreadable_is_none(self):
        assert parse_being_list("garbled") is None


class TestTheDeadLeaveTheActiveList:
    def test_a_dead_npc_is_not_an_active_agent(self):
        acc = EventAccumulator()
        ctx = acc.ingest(_tick(_infonpc("(beings in range:Hulda,Mikael (dead),Saadia,)"),
                               make_inputtext_event("hello")))
        assert ctx.active_npc_ids == ["Hulda", "Saadia"]

    def test_it_stays_gone_when_a_tick_carries_no_infonpc(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Hulda,Mikael (dead),Saadia,)")))
        ctx = acc.ingest(_tick(make_inputtext_event("hello")))
        assert "Mikael" not in ctx.active_npc_ids

    def test_it_stays_gone_when_the_body_drops_out_of_range(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Hulda,Mikael (dead),Saadia,)")))
        acc.ingest(_tick(_infonpc("(beings in range:Hulda,Saadia,)")))
        ctx = acc.ingest(_tick(make_inputtext_event("hello")))
        assert "Mikael" not in ctx.active_npc_ids

    def test_a_later_list_without_the_mark_brings_them_back(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Hulda,Mikael (dead),Saadia,)")))
        acc.ingest(_tick(_infonpc("(beings in range:Hulda,Mikael,Saadia,)")))
        ctx = acc.ingest(_tick(make_inputtext_event("hello")))
        assert ctx.active_npc_ids == IDS

    def test_falcons_parsed_form_works_too(self):
        acc = EventAccumulator()
        parsed = _beings(("Hulda", False, []), ("Mikael", False, ["dead"]))
        ctx = acc.ingest(_tick(_infonpc("", parsed), make_inputtext_event("hello")))
        assert ctx.active_npc_ids == ["Hulda", "Saadia"]

    def test_a_session_reset_forgets_the_dead(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Mikael (dead),)")))
        init = TypedEvent(event_type="init", local_ts="t", game_ts=0.0, raw_data="1.0.0", parsed_data=None)
        acc.ingest(_tick(init))
        ctx = acc.ingest(_tick(make_inputtext_event("hello")))
        assert "Mikael" in ctx.active_npc_ids

    def test_two_of_a_name_are_dead_only_if_both_are(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Bandit (dead),Bandit,)"), active=["Bandit"]))
        assert "Bandit" in acc._active_npc_ids
        acc.ingest(_tick(_infonpc("(beings in range:Bandit (dead),Bandit (dead),)"), active=["Bandit"]))
        assert "Bandit" not in acc._active_npc_ids

    def test_a_dead_partner_is_released(self):
        acc = EventAccumulator()
        acc.partner.set("Mikael")
        acc.ingest(_tick(_infonpc("(beings in range:Hulda,Mikael (dead),)")))
        assert acc.partner.partner is None

    def test_the_dead_are_not_in_earshot(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Hulda,Mikael (dead),)")))
        assert acc.earshot_ids() == frozenset({"Hulda"})

    def test_a_dead_npc_does_not_learn_what_happens_after_it_died(self):
        pool = FactPool()
        acc = EventAccumulator(fact_pool=pool)
        acc.ingest(_tick(_infonpc("(beings in range:Mikael (dead),Hulda,)"), active=["Mikael", "Hulda"]))
        acc.ingest(_tick(make_info_event("The Jarl's courier arrives."), active=["Mikael", "Hulda"]))
        [fact] = pool.query("Hulda", category="event")
        assert pool.knowers_of(fact.fact_id) == ["Player", "Hulda"]

    def test_infonpc_is_data_not_a_shared_event_or_a_fact(self):
        pool = FactPool()
        acc = EventAccumulator(fact_pool=pool)
        ctx = acc.ingest(_tick(_infonpc("(beings in range:Hulda,Bear (hostile),)"),
                               make_inputtext_event("hello")))
        assert ctx.world_events == []
        assert pool.count == 0


class TestSituation:
    def test_nothing_going_on_is_an_empty_situation(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Hulda,Mikael,)")))
        assert acc.situation() == {}

    def test_hostile_beings_are_flagged_with_a_count(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Hulda,Bear (hostile),Bear (hostile),Wolf (hostile),)")))
        assert acc.situation() == {"hostile": ["Bear x2", "Wolf"]}

    def test_in_combat_comes_from_infonpc(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Hulda (in combat),Bandit (in combat) (hostile),Mikael,)")))
        assert acc.situation() == {"in_combat": ["Hulda", "Bandit"], "hostile": ["Bandit"]}

    def test_in_combat_also_comes_from_the_scene_poll(self):
        acc = EventAccumulator()
        scene = SceneSnapshot(radius=3000, age_ms=100, player=ScenePlayer(x=0, y=0, z=0, yaw=0),
                              npcs=[SceneNpc(name="Mikael", x=1, y=1, z=0, in_combat=True),
                                    SceneNpc(name="Hulda", x=2, y=2, z=0)])
        acc.ingest(_tick(_infonpc("(beings in range:Hulda (in combat),Mikael,)"), scene=scene))
        assert acc.situation()["in_combat"] == ["Hulda", "Mikael"]  # both sources, no repeats

    def test_the_dead_are_not_listed(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Bear (hostile) (dead),Hulda (in combat),)")))
        assert acc.situation() == {"in_combat": ["Hulda"]}

    def test_a_far_away_hostile_is_still_hostile(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Bear (hostile) (far away),)")))
        assert acc.situation() == {"hostile": ["Bear"]}

    def test_the_turn_context_carries_it(self):
        acc = EventAccumulator()
        ctx = acc.ingest(_tick(_infonpc("(beings in range:Hulda (in combat),Bear (hostile),)"),
                               make_inputtext_event("watch out")))
        assert ctx.situation == {"in_combat": ["Hulda"], "hostile": ["Bear"]}

    def test_a_session_reset_clears_it(self):
        acc = EventAccumulator()
        acc.ingest(_tick(_infonpc("(beings in range:Bear (hostile),)")))
        acc._handle_reset()
        assert acc.situation() == {}


def _ctx(situation: dict | None = None, ids=("Hulda", "Mikael")) -> TurnContext:
    return TurnContext(
        player_input="what is that noise", agent_buffers={i: AgentBuffer(agent_id=i) for i in ids},
        active_npc_ids=list(ids), world_events=[], session_events=[], situation=situation or {})


def _roster(*ids: str) -> list[ScheduledAgent]:
    return [ScheduledAgent(agent_id=i, tier=0, ticks_since_last_action=0) for i in ids]


class TestPrompt:
    SITUATION = {"in_combat": ["Hulda"], "hostile": ["Bear x2"]}

    def test_combat_and_hostile_are_in_the_shared_scene(self):
        for split in (True, False):
            data = prompt_payload(build_prompt(_ctx(self.SITUATION), _roster("Mikael"),
                                               all_active_npc_ids=["Hulda", "Mikael"], split_stable=split))
            assert data["group_context"]["combat"] == self.SITUATION

    def test_every_npc_sees_it_not_just_the_fighters(self):
        """Mikael is not fighting, and his prompt still says who is."""
        data = prompt_payload(build_prompt(_ctx(self.SITUATION), _roster("Mikael"),
                                           all_active_npc_ids=["Hulda", "Mikael"]))
        assert data["group_context"]["combat"]["in_combat"] == ["Hulda"]

    def test_a_calm_scene_has_no_combat_key(self):
        data = prompt_payload(build_prompt(_ctx(), _roster("Mikael"), all_active_npc_ids=["Hulda", "Mikael"]))
        assert "combat" not in data["group_context"]

    def test_it_is_in_the_per_tick_message_so_the_stable_prefix_still_matches(self):
        """The stable layer must stay byte-identical for prefix reuse, fight or no fight."""
        ids = ["Hulda", "Mikael"]
        calm = build_shared_prefix(_ctx(), ids)
        fight = build_shared_prefix(_ctx(self.SITUATION), ids)
        assert calm == fight and "combat" not in fight
        messages = build_prompt(_ctx(self.SITUATION), _roster("Mikael"), all_active_npc_ids=ids, split_stable=True)
        assert "combat" in json.loads(messages[2]["content"].split("\n\n")[0])["group_context"]

    def test_the_system_prompt_explains_the_field(self):
        from progeny.src.prompt_formatter import SYSTEM_PROMPT
        assert "in_combat" in SYSTEM_PROMPT and "hostile" in SYSTEM_PROMPT
