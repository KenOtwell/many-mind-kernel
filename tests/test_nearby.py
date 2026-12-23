"""NPCs always know who is nearby (Ken, 2026-12-23; the bear test of 2026-12-22).

Bryst charged bears that were out of sight and not attacking, alone, and nothing in his prompt named anyone near him. Pins down:
`EventAccumulator.nearby()` (the game's own list, in range and not far away, the dead and the player left out, agents first, the
game's marks only), the `nearby` field of the tick-fresh layer (never the stable one), the closing line on a danger wake (who is
nearby, last; the NPC's own health when the game has just reported it), and that live prompts, idle and a player's turn, carry it.
"""
from __future__ import annotations

import pytest

from progeny.api import routes
from progeny.src import closing_line as cl
from progeny.src import event_accumulator as ea
from progeny.src import prompt_formatter as pf
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import AgentBuffer, EventAccumulator, TieredMemory, TurnContext
from shared.schemas import SceneNpc, ScenePlayer, SceneSnapshot, TickPackage, TypedEvent
from tests.fixtures.factories import prompt_payload
from tests.test_closing_line import note, tail
from tests.test_idle_worker import IdleLLM, _fast_idle, news, play, scene  # noqa: F401
from tests.test_round_delivery import Frames, _state  # noqa: F401
from tests.test_wakes import _beings, _block, _tick, _turn, seeded  # noqa: F401
from tests.test_round_abort import Watched, _patched


def listing(*entries) -> TypedEvent:
    """The game's `infonpc` list: (name, far_away, [status marks]) per being."""
    return _beings(*entries)


def acc_with(*entries, active=("Bryst", "Deem-Ja")) -> EventAccumulator:
    acc = EventAccumulator()
    acc.ingest(TickPackage(events=[listing(*entries)], active_npc_ids=list(active)))
    return acc


def stats(name: str, health: float, maximum: float = 100.0) -> TypedEvent:
    return TypedEvent(event_type="updatestats", local_ts="t", game_ts=1.0, raw_data=f"{name}@1@{health}@{maximum}",
                      parsed_data={"npc_name": name, "level": 1, "health": health, "health_max": maximum})


class TestTheList:
    def test_nothing_before_the_game_has_listed_anyone(self):
        assert EventAccumulator().nearby() == []

    def test_agents_first_then_the_hostile_then_the_rest_with_the_games_marks_only(self):
        acc = acc_with(("Rabbit", False, ()), ("Bear", False, ("hostile",)), ("Deem-Ja", False, ()), ("Bryst", False, ("in combat", "busy")))
        assert acc.nearby() == [
            {"name": "Deem-Ja", "npc": True},
            {"name": "Bryst", "npc": True, "status": ["in combat"]},      # `busy` is not shown: only hostile and in combat
            {"name": "Bear", "status": ["hostile"]},
            {"name": "Rabbit"},
        ]

    def test_the_far_away_the_dead_the_player_and_the_unlisted_are_left_out(self):
        acc = acc_with(("Deem-Ja", True, ()), ("Wolf", False, ("dead", "hostile")), ("Ken", False, ()), ("Bryst", False, ()), active=("Bryst", "Deem-Ja"))
        acc.player_name = "Ken"
        assert acc.nearby() == [{"name": "Bryst", "npc": True}]

    def test_several_of_a_name_are_one_entry_with_a_count_and_the_far_ones_do_not_count(self):
        acc = acc_with(("Bear", False, ("hostile",)), ("Bear", False, ("hostile",)), ("Bear", True, ("hostile",)))
        assert acc.nearby() == [{"name": "Bear", "count": 2, "status": ["hostile"]}]

    def test_one_dead_of_two_is_left_out_but_the_other_stays(self):
        acc = acc_with(("Bear", False, ("hostile", "dead")), ("Bear", False, ("hostile",)))
        assert acc.nearby() == [{"name": "Bear", "status": ["hostile"]}]

    def test_a_distance_only_when_a_scene_poll_has_the_name(self):
        acc = acc_with(("Deem-Ja", False, ()), ("Bryst", False, ()), ("Bear", False, ("hostile",)))
        acc.scene = SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0), npcs=[SceneNpc(name="Deem-Ja", x=300, y=0, z=0, distance=300.4)])
        got = {e["name"]: e for e in acc.nearby()}
        assert got["Deem-Ja"]["distance_from_player"] == 300
        assert "distance_from_player" not in got["Bryst"] and "distance_from_player" not in got["Bear"]

    def test_a_scene_poll_that_says_an_npc_is_in_combat_shows_it(self):
        acc = acc_with(("Deem-Ja", False, ()))
        acc.scene = SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0), npcs=[SceneNpc(name="Deem-Ja", x=1, y=0, z=0, distance=1, in_combat=True)])
        assert acc.nearby() == [{"name": "Deem-Ja", "npc": True, "status": ["in combat"], "distance_from_player": 1}]

    def test_it_is_capped_and_the_cap_keeps_agents_and_danger(self):
        crowd = [(f"Rabbit{n}", False, ()) for n in range(30)]
        acc = acc_with(*crowd, ("Bear", False, ("hostile",)), ("Bryst", False, ()))
        got = acc.nearby()
        assert len(got) == ea.NEARBY_MAX and [e["name"] for e in got[:2]] == ["Bryst", "Bear"]

    def test_a_new_session_forgets_it(self):
        acc = acc_with(("Bear", False, ("hostile",)))
        acc.ingest(TickPackage(events=[TypedEvent(event_type="init", local_ts="t", game_ts=2.0, raw_data="1")], active_npc_ids=[]))
        assert acc.nearby() == []


class TestOwnHealth:
    def test_a_fresh_report_is_a_fraction_of_the_maximum(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[stats("Bryst", 40.0)], active_npc_ids=["Bryst"]))
        assert acc.recent_health("Bryst") == pytest.approx(0.4) and acc.recent_health("Deem-Ja") is None

    def test_an_old_report_says_nothing(self, monkeypatch):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[stats("Bryst", 40.0)], active_npc_ids=["Bryst"]))
        real = ea.time.monotonic()
        monkeypatch.setattr(ea.time, "monotonic", lambda: real + ea.HEALTH_FRESH_SECONDS + 1)
        assert acc.recent_health("Bryst") is None

    def test_a_report_with_no_maximum_says_nothing(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[stats("Bryst", 40.0, 0.0)], active_npc_ids=["Bryst"]))
        assert acc.recent_health("Bryst") is None

    def test_it_is_state_never_an_event_the_npc_is_shown(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[stats("Bryst", 40.0)], active_npc_ids=["Bryst"]))
        assert acc.unseen_events("Bryst")[0] == []

    def test_it_cannot_exceed_full(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[stats("Bryst", 130.0)], active_npc_ids=["Bryst"]))
        assert acc.recent_health("Bryst") == 1.0


class TestTheLine:
    DANGER = [("hostile_seen", "A hostile Bear is in range, not known to be attacking.")]

    def test_the_sentence(self):
        assert cl.nearby_sentence(["Deem-Ja"]) == "Deem-Ja is nearby."
        assert cl.nearby_sentence(["Deem-Ja", "Bryst"]) == "Deem-Ja and Bryst are nearby."
        assert cl.nearby_sentence(["A", "B", "C"]) == "A, B and C are nearby."
        assert cl.nearby_sentence([]) == ""

    def test_on_a_danger_wake_it_names_who_is_nearby_last(self):
        line = cl.closing_line([note(agent_id="Bryst", wakes=self.DANGER, nearby_allies=["Deem-Ja"])])
        assert line == "Right now: A hostile Bear is in range, not known to be attacking. Deem-Ja is nearby."

    @pytest.mark.parametrize("kind", ["combat_started", "hostile_seen", "hostile_near"])
    def test_every_danger_kind_does(self, kind):
        assert cl.closing_line([note(wakes=[(kind, "x.")], nearby_allies=["Deem-Ja"])]).endswith("Deem-Ja is nearby.")

    @pytest.mark.parametrize("kind", ["hostile_gone", "combat_ended", "arrived", "spoken_to", "player_left"])
    def test_other_news_does_not(self, kind):
        assert "nearby" not in cl.closing_line([note(wakes=[(kind, "x.")], nearby_allies=["Deem-Ja"])])

    def test_no_news_no_allies_line(self):
        assert "nearby" not in cl.closing_line([note(nearby_allies=["Deem-Ja"])])

    def test_nobody_nearby_adds_nothing(self):
        assert cl.closing_line([note(wakes=self.DANGER)]) == "Right now: A hostile Bear is in range, not known to be attacking."

    def test_the_own_health_comes_before_the_allies_and_is_a_percent(self):
        line = cl.closing_line([note(wakes=self.DANGER, nearby_allies=["Deem-Ja"], health=0.4)])
        assert line.endswith("Your health is 40%. Deem-Ja is nearby.")

    def test_health_shows_without_news_too(self):
        assert cl.closing_line([note(health=0.25)]).endswith("Your health is 25%.")

    def test_the_line_says_nothing_about_how_strong_the_enemy_is(self):
        line = cl.closing_line([note(wakes=self.DANGER, nearby_allies=["Deem-Ja"], health=0.4)]).lower()
        assert not any(word in line for word in ("stronger", "weaker", "overpowered", "outmatched", "dangerous", "deadly"))


class TestThePrompt:
    def _ctx(self, **kw):
        return TurnContext(player_input="", agent_buffers={"Hulda": AgentBuffer(agent_id="Hulda")}, active_npc_ids=["Hulda"],
                           world_events=[], session_events=[], group_memory=TieredMemory(), **kw)

    def _build(self, ctx):
        return pf.build_prompt(ctx, [ScheduledAgent(agent_id="Hulda", tier=0, ticks_since_last_action=1)], all_active_npc_ids=["Hulda"], idle=True)

    def test_it_is_in_the_fresh_layer_and_never_in_the_stable_one(self):
        near = [{"name": "Bear", "status": ["hostile"]}]
        a, b = self._build(self._ctx(nearby=near)), self._build(self._ctx())
        assert prompt_payload(a)["group_context"]["nearby"] == near
        assert "nearby" not in prompt_payload(b)["group_context"]
        assert a[1]["content"] == b[1]["content"]               # the stable message is byte-identical: prefix reuse is untouched

    def test_the_system_prompt_says_what_it_is_and_what_it_is_not(self):
        assert "nearby (only when someone is)" in pf.SYSTEM_PROMPT
        assert "does not say whether it can see you, or is attacking" in pf.SYSTEM_PROMPT


class TestInAnIdleRound:
    @staticmethod
    def _bear_scene(*, far_ally: bool = False):
        scene(["Bryst", "Deem-Ja"])
        routes._accumulator.ingest(TickPackage(events=[listing(("Bryst", False, ()), ("Deem-Ja", far_ally, ()), ("Bear", False, ("hostile",)))],
                                               active_npc_ids=["Bryst", "Deem-Ja"]))

    @pytest.mark.asyncio
    async def test_the_prompt_lists_who_is_nearby_and_the_line_names_the_ally(self):
        self._bear_scene()
        news("Bryst")
        llm = IdleLLM()
        await play(llm)
        nearby = prompt_payload(llm.prompts["Bryst"])["group_context"]["nearby"]
        assert nearby == [{"name": "Bryst", "npc": True}, {"name": "Deem-Ja", "npc": True}, {"name": "Bear", "status": ["hostile"]}]
        assert tail(llm, "Bryst").endswith("Deem-Ja is nearby. Return only valid JSON matching the response format.")
        assert "Bryst is nearby" not in tail(llm, "Bryst")      # never itself

    @pytest.mark.asyncio
    async def test_an_ally_who_is_far_away_is_not_named(self):
        self._bear_scene(far_ally=True)
        news("Bryst")
        llm = IdleLLM()
        await play(llm)
        assert "nearby." not in tail(llm, "Bryst") and "Deem-Ja" not in [e["name"] for e in prompt_payload(llm.prompts["Bryst"])["group_context"]["nearby"]]

    @pytest.mark.asyncio
    async def test_a_recent_health_report_is_in_the_line(self):
        self._bear_scene()
        routes._accumulator.ingest(TickPackage(events=[stats("Bryst", 40.0)], active_npc_ids=["Bryst", "Deem-Ja"]))
        news("Bryst")
        llm = IdleLLM()
        await play(llm)
        assert "Your health is 40%. Deem-Ja is nearby." in tail(llm, "Bryst")

    @pytest.mark.asyncio
    async def test_news_that_is_not_danger_names_nobody(self):
        self._bear_scene()
        news("Bryst", "Belethor has come near.", "arrived", "Belethor")
        llm = IdleLLM()
        await play(llm)
        assert "nearby." not in tail(llm, "Bryst")
        assert "nearby" in prompt_payload(llm.prompts["Bryst"])["group_context"]       # the list itself is always there

    @pytest.mark.asyncio
    async def test_the_stable_message_does_not_move_with_the_list(self):
        self._bear_scene()
        news("Bryst")
        first = IdleLLM()
        await play(first)
        routes._accumulator.ingest(TickPackage(events=[listing(("Bryst", False, ()), ("Deem-Ja", False, ()))], active_npc_ids=["Bryst", "Deem-Ja"]))
        news("Bryst")
        second = IdleLLM()
        await play(second)
        assert first.prompts["Bryst"][1]["content"] == second.prompts["Bryst"][1]["content"]


class TestOnAPlayersTurn:
    @pytest.mark.asyncio
    async def test_the_prompt_carries_it_too(self, seeded):
        llm = Watched()
        ids = ["Lydia", "Belethor"]
        with _patched(llm):
            await routes.ingest_tick(_tick([_beings(("Lydia", False, ()), ("Belethor", False, ()), ("Bear", False, ("hostile",)))], ids=ids))
            await routes.ingest_tick(_turn("Hello everyone!", ids), emit=Frames())
        from tests.fixtures.factories import prompt_payload as payload
        prompt = [m for _, a, m in llm.history if a == "Lydia"][-1]
        assert payload(prompt)["group_context"]["nearby"] == [
            {"name": "Lydia", "npc": True}, {"name": "Belethor", "npc": True}, {"name": "Bear", "status": ["hostile"]}]
