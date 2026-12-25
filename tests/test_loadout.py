"""What everyone has in hand and can cast (Ken, 2026-12-25): one frame per actor, the most recently known.

Bodies are the shapes seen in the 2026-12-25 session log: `equipment` by slot with {baseid, name} (the player's right hand a Woodcutter's
Axe while a Hunting Bow sat in his inventory), `spells` with casting_type (0 is a constant effect: abilities), `stats`, `inventory`; and the
scene poll's right_hand / left_hand / drawn per agent (lower-case names for some).
"""
from __future__ import annotations

import pytest

from progeny.api import routes
from progeny.src import event_accumulator as ea
from progeny.src import loadout as lo
from progeny.src import prompt_formatter as pf
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import AgentBuffer, EventAccumulator, TieredMemory, TurnContext
from shared.schemas import ActorDataUpdate, SceneNpc, ScenePlayer, SceneSnapshot, TickPackage
from tests.fixtures.factories import prompt_payload
from tests.test_idle_worker import IdleLLM, _fast_idle, news, play, scene  # noqa: F401
from tests.test_round_delivery import _state  # noqa: F401
from tests.test_wakes import _beings


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def slot(name="", baseid=""):
    return {"baseid": baseid, "name": name}


def equipment(right="", left="", **worn):
    body = {s: slot() for s in lo.HANDS + lo.WORN}
    body["right_hand"], body["left_hand"] = slot(right, "0002F2F4"), slot(left)
    for s, n in worn.items():
        body[s] = slot(n, "0010594F")
    return body


def update(actor, kind, data, actor_type="npc"):
    return ActorDataUpdate(actor_name=actor, actor_type=actor_type, kind=kind, game_ts=1.0, data=data)


def hands(name, right="", left="", drawn=False, **kw):
    return SceneNpc(name=name, x=1, y=0, z=0, distance=1, right_hand=right, left_hand=left, drawn=drawn, **kw)


def snapshot(*npcs):
    return SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0), npcs=list(npcs))


class TestWhatAnItemIs:
    @pytest.mark.parametrize("item, kind", [
        ("Hunting Bow", "bow"), ("Elven Bow", "bow"), ("Crossbow", "crossbow"), ("Iron Dagger", "melee"), ("Iron War Axe", "melee"),
        ("Woodcutter's Axe", "melee"), ("Steel Greatsword", "melee"), ("Staff of Flames", "staff"), ("Iron Shield", "shield"),
        ("Strange Thing", "other"), ("", ""),
    ])
    def test_by_its_name(self, item, kind):
        assert lo.kind_of(item) == kind

    def test_a_spell_the_actor_knows_in_a_hand_is_a_spell(self):
        assert lo.kind_of("Flames", ["Flames"]) == "spell" and lo.kind_of("Flames") == "other"

    def test_how_it_fights(self):
        assert lo.style_of("Hunting Bow", "") == "ranged"
        assert lo.style_of("Iron Dagger", "") == "melee"
        assert lo.style_of("Iron Sword", "Iron Shield") == "melee"
        assert lo.style_of("Staff of Flames", "") == "magic"
        assert lo.style_of("Flames", "Healing", ["Flames", "Healing"]) == "magic"
        assert lo.style_of("", "Iron Shield") == "" and lo.style_of("", "") == ""
        assert lo.style_of("Iron Dagger", "Hunting Bow") == "ranged"      # a bow beats a spare dagger


class TestTheBoard:
    def _board(self):
        clock = Clock()
        return lo.LoadoutBoard(clock=clock), clock

    def test_the_scene_poll_is_live_and_names_match_without_case(self):
        board, _ = self._board()
        board.observe_scene(snapshot(hands("delphine", "Elven Dagger", drawn=True)))
        assert board.public("Delphine") == {"equipped": "Elven Dagger", "style": "melee", "drawn": True}

    def test_a_scene_reading_gone_stale_is_last_known(self):
        board, clock = self._board()
        board.observe_scene(snapshot(hands("Faendal", "Hunting Bow")))
        clock.now += lo.LIVE_SECONDS + 1
        assert board.public("Faendal") == {"equipped": "Hunting Bow", "style": "ranged", "last_known": True}

    def test_an_equipment_report_is_last_known_and_both_hands_show(self):
        board, _ = self._board()
        board.observe_actor_data(update("Lydia", "equipment", equipment("Iron Sword", "Iron Shield", armor="Steel Armor")))
        assert board.public("Lydia") == {"equipped": "Iron Sword and Iron Shield", "style": "melee", "last_known": True}

    def test_a_live_reading_is_not_undone_by_an_older_report_but_a_late_one_wins(self):
        board, clock = self._board()
        board.observe_scene(snapshot(hands("Lydia", "Hunting Bow")))
        clock.now += 5
        board.observe_actor_data(update("Lydia", "equipment", equipment("Iron Sword")))      # younger than FRESH_SECONDS: ignored
        assert board.get("Lydia").right == "Hunting Bow"
        clock.now += lo.FRESH_SECONDS + 1
        board.observe_actor_data(update("Lydia", "equipment", equipment("Iron Sword")))      # the scene has not said anything since
        assert board.get("Lydia").right == "Iron Sword"

    def test_the_registration_is_only_the_first_guess(self):
        board, _ = self._board()
        board.observe_registration("Hod", {"equipment": {"right_hand": "Iron War Axe", "left_hand": "", "armor": "Fur Armor"}})
        assert board.public("Hod")["equipped"] == "Iron War Axe"
        board.observe_actor_data(update("Hod", "equipment", equipment("Steel War Axe")))
        board.observe_registration("Hod", {"equipment": {"right_hand": "Iron War Axe"}})
        assert board.get("Hod").right == "Steel War Axe"

    def test_the_last_known_survives_the_actor_leaving_the_scene(self):
        board, clock = self._board()
        board.observe_scene(snapshot(hands("Hod", "Iron War Axe", drawn=True)))
        board.observe_scene(snapshot())
        clock.now += 600
        assert board.public("Hod")["equipped"] == "Iron War Axe" and board.public("Hod")["last_known"] is True

    def test_only_castable_spells_count(self):
        board, _ = self._board()
        board.observe_actor_data(update("Ken", "spells", [
            {"baseid": "1", "casting_type": 0, "delivery": 0, "name": "Aetherius Controller Ability"},
            {"baseid": "2", "casting_type": 1, "delivery": 0, "name": "Flames"},
            {"baseid": "3", "casting_type": 2, "delivery": 0, "name": "Sparks"}]))
        assert board.get("Ken").spells == ["Flames", "Sparks"]

    def test_a_mods_powers_and_identifiers_are_not_spells_as_seen_in_the_real_lists(self):
        """2026-12-25: every NPC had Bloodstains and RealNamesSP..., the player a row of VRIK and hand-swap powers, all casting_type 1."""
        board, _ = self._board()
        junk = ["Bloodstains", "RealNamesSPNordM", "Drop or Equip Left", "Swap Hands", "VRIK Calibration Power", "Wash and Rinse",
                "Equip Held Right", "ANDR_RiverwoodTraderMessSpell", "Adamant Controller Ability"]
        real = ["Flames", "Healing", "Frostbite", "Mage's Armor", "Ahzidal's Genius"]
        board.observe_actor_data(update("Alvor", "spells", [{"baseid": str(n), "casting_type": 1, "delivery": 0, "name": s}
                                                            for n, s in enumerate(junk + real)]))
        assert board.get("Alvor").spells == real
        assert all(not lo.is_real_spell(s) for s in junk) and all(lo.is_real_spell(s) for s in real)

    def test_the_others_see_a_few_spells_the_actor_sees_its_own(self):
        board, _ = self._board()
        names = ["Flames", "Frostbite", "Sparks", "Healing", "Fireball", "Ice Spike", "Lightning Bolt", "Fast Healing", "Oakflesh",
                 "Stoneflesh", "Candlelight", "Muffle"]
        board.observe_actor_data(update("Mikael", "spells", [{"baseid": str(n), "casting_type": 1, "name": s} for n, s in enumerate(names)]))
        assert board.public("Mikael") == {"casts": names[:3], "last_known": True}
        assert board.own("Mikael")["spells"] == names[:10]

    def test_magicka_stamina_and_arrows_are_the_actors_own(self):
        board, _ = self._board()
        board.observe_actor_data(update("Faendal", "equipment", equipment("Hunting Bow")))
        board.observe_actor_data(update("Faendal", "stats", {"health": 50, "health_max": 50, "magicka": 25, "magicka_max": 50,
                                                             "stamina": 40, "stamina_max": 50}))
        board.observe_actor_data(update("Faendal", "inventory", [{"baseid": "1", "count": 24, "name": "Iron Arrow"},
                                                                 {"baseid": "2", "count": 3, "name": "Steel Bolts"},
                                                                 {"baseid": "3", "count": 1, "name": "Hunting Bow"}]))
        own = board.own("Faendal")
        assert own["right_hand"] == "Hunting Bow" and own["style"] == "ranged"
        assert (own["magicka"], own["stamina"], own["arrows_and_bolts"]) == ("50%", "80%", 27)
        assert "magicka" not in board.public("Faendal") and "arrows_and_bolts" not in board.public("Faendal")

    def test_an_updatestats_event_moves_magicka(self):
        board, _ = self._board()
        board.observe_stats("Lydia", {"magicka": 10, "magicka_max": 100, "stamina": 100, "stamina_max": 100})
        assert board.own("Lydia")["magicka"] == "10%"

    def test_nothing_known_is_nothing_shown(self):
        board, _ = self._board()
        assert board.public("Nobody") == {} and board.own("Nobody") == {} and board.player_gear(None) == {}
        board.observe_scene(snapshot(hands("Alvor")))         # in the poll with empty hands
        assert board.public("Alvor") == {}

    def test_the_player_is_the_same_kind_of_frame(self):
        board, _ = self._board()
        board.observe_actor_data(update("Ken", "equipment", equipment("Woodcutter's Axe", armor="Fur Armor"), actor_type="player"))
        assert board.player_gear("Ken") == {"equipped": "Woodcutter's Axe", "style": "melee", "last_known": True}
        assert board.get("Ken").is_player and board.get("Ken").worn == {"armor": "Fur Armor"}


class TestInTheAccumulator:
    def test_the_others_see_it_in_nearby_and_only_for_agents(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[_beings(("Faendal", False, ()), ("Hod", False, ()), ("Bear", False, ("hostile",)))],
                               active_npc_ids=["Faendal", "Hod"],
                               scene=snapshot(hands("Faendal", "Hunting Bow", drawn=True), hands("Hod", "Iron War Axe"))))
        by_name = {e["name"]: e for e in acc.nearby()}
        assert by_name["Faendal"]["gear"] == {"equipped": "Hunting Bow", "style": "ranged", "drawn": True}
        assert by_name["Hod"]["gear"] == {"equipped": "Iron War Axe", "style": "melee"}
        assert "gear" not in by_name["Bear"]

    def test_actor_data_registration_and_updatestats_all_reach_it(self):
        from shared.schemas import TypedEvent
        acc = EventAccumulator()
        registration = TypedEvent(event_type="addnpc", local_ts="t", game_ts=1.0, raw_data="Hod@...",
                                  parsed_data={"name": "Hod", "equipment": {"right_hand": "Iron War Axe", "left_hand": ""}})
        stats = TypedEvent(event_type="updatestats", local_ts="t", game_ts=1.0, raw_data="Hod@1@40@100@20@100@50@100@1",
                           parsed_data={"npc_name": "Hod", "health": 40.0, "health_max": 100.0, "magicka": 20.0, "magicka_max": 100.0,
                                        "stamina": 50.0, "stamina_max": 100.0})
        acc.ingest(TickPackage(events=[registration, stats], active_npc_ids=["Hod"],
                               actor_data=[update("Hod", "spells", [{"baseid": "1", "casting_type": 1, "name": "Healing"}])]))
        own = acc.own_loadout("Hod")
        assert own["right_hand"] == "Iron War Axe" and own["spells"] == ["Healing"] and (own["magicka"], own["stamina"]) == ("20%", "50%")

    def test_the_player_is_found_by_the_name_falcon_reports(self):
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[], active_npc_ids=[], player_name="Ken",
                               actor_data=[update("Ken", "equipment", equipment("Hunting Bow"), actor_type="player")]))
        assert acc.player_gear() == {"equipped": "Hunting Bow", "style": "ranged", "last_known": True}

    def test_a_session_reset_keeps_it_as_falcon_keeps_actor_data(self):
        from shared.schemas import TypedEvent
        acc = EventAccumulator()
        acc.ingest(TickPackage(events=[], active_npc_ids=["Hod"], scene=snapshot(hands("Hod", "Iron War Axe"))))
        acc.ingest(TickPackage(events=[TypedEvent(event_type="init", local_ts="t", game_ts=2.0, raw_data="1")], active_npc_ids=[]))
        assert acc.own_loadout("Hod")["right_hand"] == "Iron War Axe"


class TestInThePrompt:
    def _ctx(self, **kw):
        return TurnContext(player_input="", agent_buffers={"Hulda": AgentBuffer(agent_id="Hulda")}, active_npc_ids=["Hulda"],
                           world_events=[], session_events=[], group_memory=TieredMemory(), **kw)

    def _build(self, ctx, loadouts=None, tier=0):
        return pf.build_prompt(ctx, [ScheduledAgent(agent_id="Hulda", tier=tier, ticks_since_last_action=1)], all_active_npc_ids=["Hulda"],
                               idle=True, loadouts=loadouts)

    def test_an_npcs_own_kit_is_in_its_block_at_tiers_0_to_2_and_not_in_a_stub(self):
        kit = {"right_hand": "Hunting Bow", "style": "ranged", "magicka": "50%"}
        for tier in (0, 1, 2):
            assert prompt_payload(self._build(self._ctx(), {"Hulda": kit}, tier))["agents"][0]["loadout"] == kit
        assert "loadout" not in prompt_payload(self._build(self._ctx(), {"Hulda": kit}, 3))["agents"][0]
        assert "loadout" not in prompt_payload(self._build(self._ctx(), {"Hulda": {}}))["agents"][0]

    def test_what_the_player_holds_is_in_the_fresh_layer_and_never_the_stable_one(self):
        gear = {"equipped": "Hunting Bow", "style": "ranged"}
        a, b = self._build(self._ctx(player_gear=gear)), self._build(self._ctx())
        assert prompt_payload(a)["group_context"]["player_gear"] == gear and "player_gear" not in prompt_payload(b)["group_context"]
        assert a[1]["content"] == b[1]["content"]

    def test_the_system_prompt_says_what_gear_and_loadout_are(self):
        assert "carry gear" in pf.SYSTEM_PROMPT and "player_gear (only when known)" in pf.SYSTEM_PROMPT
        assert "An agent's loadout" in pf.SYSTEM_PROMPT

    @pytest.mark.asyncio
    async def test_an_idle_round_carries_it_all(self):
        scene(["Bryst", "Deem-Ja"])
        routes._accumulator.player_name = "Ken"
        routes._accumulator.ingest(TickPackage(
            events=[_beings(("Bryst", False, ()), ("Deem-Ja", False, ()), ("Wolf", False, ("hostile",)))], active_npc_ids=["Bryst", "Deem-Ja"],
            player_name="Ken", scene=snapshot(hands("Bryst", "Hunting Bow", drawn=True), hands("Deem-Ja", "Iron Dagger")),
            actor_data=[update("Ken", "equipment", equipment("Woodcutter's Axe"), actor_type="player"),
                        update("Bryst", "spells", [{"baseid": "1", "casting_type": 1, "name": "Flames"}])]))
        news("Bryst")
        llm = IdleLLM()
        await play(llm)
        data = prompt_payload(llm.prompts["Bryst"])
        by_name = {e["name"]: e for e in data["group_context"]["nearby"]}
        assert by_name["Deem-Ja"]["gear"] == {"equipped": "Iron Dagger", "style": "melee"}
        assert data["group_context"]["player_gear"]["equipped"] == "Woodcutter's Axe"
        assert data["agents"][0]["loadout"] == {"right_hand": "Hunting Bow", "style": "ranged", "weapon_drawn": True, "spells": ["Flames"]}
