"""Affordances: the per-NPC command whitelist (progeny.src.affordances)."""
from __future__ import annotations

import json

import pytest

from progeny.src import affordances
from progeny.src.affordances import Affordance, Prop, offered_commands, properties
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import AgentBuffer, TurnContext
from progeny.src.identity_kernel import IdentityKernel, parse_kernel
from progeny.src.prompt_formatter import SYSTEM_PROMPT, build_prompt
from shared.constants import COMMAND_VOCABULARY
from tests.fixtures.factories import prompt_payload

BASE = ["Talk", "LookAt", "EndConversation", "Relax", "WaitHere", "Follow", "FreeRoam", "SetCurrentTask"]


def _kernel(agent_id: str = "Deem-Ja", occupation: str = "", tags=(), bio: str = "") -> IdentityKernel:
    public = {"occupation": occupation} if occupation else {}
    return IdentityKernel(agent_id=agent_id, slug=agent_id.lower(), public=public,
                          tags=list(tags), bio_text=bio)


def _reg(right: str = "", left: str = "") -> dict:
    """An addnpc registration as Falcon's parser gives it (only the equipment matters here)."""
    return {"name": "Deem-Ja", "equipment": {"right_hand": right, "left_hand": left, "helmet": "Iron Helmet"}}


class TestProperties:
    @pytest.mark.parametrize("occupation", [
        "Bard", "Student Bard", "Lumberjack and Bard", "Musician/Bard", "bard", "Court Minstrel",
    ])
    def test_performer_occupations(self, occupation):
        assert properties(_kernel(occupation=occupation)) & Prop.BARD

    @pytest.mark.parametrize("occupation", [
        "Blacksmith", "Innkeeper", "Housecarl", "Bardiche Maker", "Hardbard", "",
    ])
    def test_non_performers(self, occupation):
        assert not properties(_kernel(occupation=occupation)) & Prop.BARD

    def test_tags_count(self):
        assert properties(_kernel(occupation="Innkeeper", tags=["musician"])) & Prop.BARD

    def test_bio_text_is_not_searched(self):
        kernel = _kernel(occupation="Farmer", bio="Her late husband was a bard who never came home.")
        assert not properties(kernel) & Prop.BARD

    def test_no_kernel_has_no_identity_properties(self):
        assert properties(None) == Prop.NONE

    def test_works_from_a_parsed_seed_profile(self):
        payload = {"slug": "lisette", "personality": {"name": "Lisette", "occupation": "Bard"},
                   "bio_text": "", "tags": [], "has_personality": True}
        assert properties(parse_kernel("Lisette", payload)) & Prop.BARD

    @pytest.mark.parametrize("hand", ["Iron Sword", "Steel War Axe", "Hunting Bow", "Glass Dagger", "Iron Mace",
                                       "Staff of Flames", "Orcish Warhammer", "iron sword"])
    def test_a_weapon_in_either_hand_means_armed(self, hand):
        assert properties(None, _reg(right=hand)) & Prop.ARMED
        assert properties(None, _reg(left=hand)) & Prop.ARMED

    @pytest.mark.parametrize("hand", ["", "Torch", "Iron Shield", "Bowl", "Pickaxe Handle", None])
    def test_other_items_do_not_mean_armed(self, hand):
        assert not properties(None, _reg(right=hand or "")) & Prop.ARMED

    def test_only_the_hand_slots_count(self):
        registration = {"equipment": {"helmet": "Iron Sword", "armor": "Dagger", "right_hand": "", "left_hand": ""}}
        assert not properties(None, registration) & Prop.ARMED

    def test_no_registration_means_unarmed(self):
        assert not properties(_kernel(), None) & Prop.ARMED
        assert not properties(_kernel(), {}) & Prop.ARMED
        assert not properties(_kernel(), {"equipment": None}) & Prop.ARMED

    def test_combat_and_scene_are_never_set_yet(self):
        props = properties(_kernel(occupation="Bard"), _reg(right="Iron Sword"))
        assert not props & (Prop.IN_COMBAT | Prop.IN_SCENE)


class TestCatalogLogic:
    """The requires / forbids test, on a small synthetic catalog."""

    CATALOG = (
        Affordance("Open"),
        Affordance("NeedsBard", requires=Prop.BARD, family="x"),
        Affordance("NeedsBoth", requires=Prop.BARD | Prop.ARMED, family="x"),
        Affordance("NoCombat", forbids=Prop.IN_COMBAT, family="x"),
        Affordance("BardNoScene", requires=Prop.BARD, forbids=Prop.IN_SCENE, family="x"),
    )

    def _offered(self, props, enabled=("x",)):
        return offered_commands(props, enabled=enabled, catalog=self.CATALOG)

    def test_no_requirements_means_everyone(self):
        assert self._offered(Prop.NONE) == ("Open", "NoCombat")

    def test_a_requirement_must_be_fully_met(self):
        assert "NeedsBard" in self._offered(Prop.BARD)
        assert "NeedsBoth" not in self._offered(Prop.BARD)
        assert "NeedsBoth" in self._offered(Prop.BARD | Prop.ARMED)

    def test_a_forbidden_property_blocks_it(self):
        assert "NoCombat" not in self._offered(Prop.IN_COMBAT)
        assert "BardNoScene" in self._offered(Prop.BARD)
        assert "BardNoScene" not in self._offered(Prop.BARD | Prop.IN_SCENE)

    def test_catalog_order_is_kept(self):
        assert self._offered(Prop.BARD | Prop.ARMED) == ("Open", "NeedsBard", "NeedsBoth", "NoCombat", "BardNoScene")

    def test_a_disabled_family_is_not_offered_but_base_always_is(self):
        assert self._offered(Prop.BARD | Prop.ARMED, enabled=()) == ("Open",)


class TestTheCatalog:
    def test_every_command_exists_in_the_vocabulary(self):
        assert {a.command for a in affordances.CATALOG} <= COMMAND_VOCABULARY

    def test_no_duplicates(self):
        names = [a.command for a in affordances.CATALOG]
        assert len(names) == len(set(names))

    def test_everyone_gets_the_base_commands(self):
        assert list(offered_commands(Prop.NONE, enabled=())) == BASE
        assert list(offered_commands(Prop.NONE)) == BASE  # default families add nothing without properties

    def test_a_performer_gets_the_song_commands(self):
        commands = offered_commands(Prop.BARD)
        assert "PlaySong" in commands and "StopSong" in commands

    def test_no_song_while_in_combat_or_a_scene(self):
        assert "PlaySong" not in offered_commands(Prop.BARD | Prop.IN_COMBAT)
        assert "PlaySong" not in offered_commands(Prop.BARD | Prop.IN_SCENE)
        assert "StopSong" in offered_commands(Prop.BARD | Prop.IN_COMBAT)  # stopping is always fine

    def test_an_armed_npc_gets_the_weapon_commands(self):
        commands = offered_commands(Prop.ARMED)
        assert {"Attack", "AttackHunt", "SheatheWeapon"} <= set(commands)
        assert "PlaySong" not in commands

    def test_an_unarmed_non_performer_gets_neither(self):
        commands = set(offered_commands(Prop.NONE))
        assert not commands & {"Attack", "AttackHunt", "SheatheWeapon", "PlaySong", "StopSong"}

    def test_commands_nobody_has_been_given_are_not_offered(self):
        everything = set(offered_commands(Prop.BARD | Prop.ARMED))
        assert not everything & {"MoveTo", "TravelTo", "GiveItemTo", "Brawl", "CastSpell", "Surrender",
                                 "MakeFollower", "SetBehavior"}


class TestSwitch:
    def test_default_enables_perform_and_arms(self, monkeypatch):
        monkeypatch.delenv("MMK_AFFORDANCES", raising=False)
        assert affordances.enabled_affordances() == {"perform", "arms"}

    def test_empty_disables_every_optional_family_but_not_the_base(self, monkeypatch):
        monkeypatch.setenv("MMK_AFFORDANCES", "")
        block = affordances.for_agent(_kernel(occupation="Bard"), _reg(right="Iron Sword"))
        assert block["commands"] == BASE and "perform" not in block

    def test_other_names_do_not_enable_perform(self, monkeypatch):
        monkeypatch.setenv("MMK_AFFORDANCES", "something_else")
        assert "PlaySong" not in affordances.for_agent(_kernel(occupation="Bard"))["commands"]

    def test_list_is_trimmed_and_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("MMK_AFFORDANCES", " Perform , other ")
        block = affordances.for_agent(_kernel(occupation="Bard"), _reg(right="Iron Sword"))
        assert "PlaySong" in block["commands"] and "Attack" not in block["commands"]


class TestForAgent:
    def test_block_has_commands_for_a_plain_npc(self):
        block = affordances.for_agent(_kernel(occupation="Innkeeper"))
        assert block == {"commands": BASE}

    def test_no_kernel_still_gets_the_base_commands(self):
        assert affordances.for_agent(None)["commands"] == BASE

    def test_a_bard_block_names_the_songs_and_instruments(self):
        block = affordances.for_agent(_kernel(occupation="Bard"))
        assert "PlaySong" in block["commands"]
        perform = block["perform"]
        assert perform["play"] == "PlaySong" and perform["stop"] == "StopSong"
        assert "The Dragonborn Comes" in perform["songs"]
        assert perform["instruments"] == ["Lute", "Flute", "Drum", "Any"]

    def test_an_armed_npc_block_has_the_weapon_commands_and_no_perform_detail(self):
        block = affordances.for_agent(_kernel(occupation="Housecarl"), _reg(right="Steel Sword"))
        assert {"Attack", "SheatheWeapon"} <= set(block["commands"]) and "perform" not in block

    def test_block_is_json_serialisable(self):
        json.dumps(affordances.for_agent(_kernel(occupation="Bard"), _reg(right="Iron Sword")))

    def test_the_block_changes_when_the_equipment_does(self):
        unarmed = affordances.for_agent(_kernel(), _reg())["commands"]
        armed = affordances.for_agent(_kernel(), _reg(right="Iron Sword"))["commands"]
        assert "Attack" not in unarmed and "Attack" in armed


class TestAllowedCommands:
    def test_the_allowed_set_is_exactly_the_block(self):
        kernel, reg = _kernel(occupation="Bard"), _reg(right="Iron Sword")
        assert affordances.allowed_commands(kernel, reg) == frozenset(affordances.for_agent(kernel, reg)["commands"])

    def test_there_is_no_tier_argument_every_tier_may_act(self):
        """A Tier 2 or 3 NPC can be on an errand Ken gave it; the tier no longer decides who may act."""
        import inspect
        assert "tier" not in inspect.signature(affordances.allowed_commands).parameters


def _ctx(ids):
    return TurnContext(
        player_input="Play something for us, Deem-Ja.",
        agent_buffers={i: AgentBuffer(agent_id=i) for i in ids},
        active_npc_ids=list(ids), world_events=[], session_events=[],
    )


def _agents(prompt):
    """Agent blocks by id, whichever message layout build_prompt used (merged or split)."""
    return {a["agent_id"]: a for a in prompt_payload(prompt)["agents"]}


class TestPromptPlacement:
    def test_each_npc_sees_its_own_list(self):
        bard = affordances.for_agent(_kernel(occupation="Bard"))
        plain = affordances.for_agent(_kernel("Bryst", occupation="Ferryman"))
        roster = [ScheduledAgent(agent_id="Deem-Ja", tier=0, ticks_since_last_action=0),
                  ScheduledAgent(agent_id="Bryst", tier=0, ticks_since_last_action=0)]
        agents = _agents(build_prompt(_ctx(["Deem-Ja", "Bryst"]), roster,
                                      affordances={"Deem-Ja": bard, "Bryst": plain}))
        assert agents["Deem-Ja"]["affordances"]["perform"]["play"] == "PlaySong"
        assert "PlaySong" in agents["Deem-Ja"]["affordances"]["commands"]
        assert agents["Bryst"]["affordances"] == {"commands": BASE}

    @pytest.mark.parametrize("tier", [0, 1, 2, 3])
    def test_every_tier_carries_it(self, tier):
        offered = affordances.for_agent(_kernel(occupation="Bard"))
        roster = [ScheduledAgent(agent_id="Deem-Ja", tier=tier, ticks_since_last_action=0)]
        agents = _agents(build_prompt(_ctx(["Deem-Ja"]), roster, affordances={"Deem-Ja": offered}))
        assert agents["Deem-Ja"]["affordances"] == offered

    @pytest.mark.parametrize("tier", [0, 1, 2, 3])
    def test_a_task_shows_in_every_tier(self, tier):
        ctx = _ctx(["Deem-Ja"])
        ctx.agent_buffers["Deem-Ja"].active_task = "fetch the Jarl's ale from the cellar"
        roster = [ScheduledAgent(agent_id="Deem-Ja", tier=tier, ticks_since_last_action=0)]
        agents = _agents(build_prompt(ctx, roster, affordances={"Deem-Ja": affordances.for_agent(_kernel())}))
        assert agents["Deem-Ja"]["active_task"] == "fetch the Jarl's ale from the cellar"

    def test_none_leaves_the_prompt_unchanged(self):
        roster = [ScheduledAgent(agent_id="Deem-Ja", tier=0, ticks_since_last_action=0)]
        plain = build_prompt(_ctx(["Deem-Ja"]), roster)
        assert build_prompt(_ctx(["Deem-Ja"]), roster, affordances=None) == plain
        assert "affordances" not in _agents(plain)["Deem-Ja"]

    def test_system_prompt_explains_the_whitelist_without_a_global_menu(self):
        assert "AFFORDANCES" in SYSTEM_PROMPT
        assert "PlaySong" in SYSTEM_PROMPT and "StopSong" in SYSTEM_PROMPT
        assert "FreeRoam" in SYSTEM_PROMPT
        assert "only commands that agent can" in SYSTEM_PROMPT
        # the old shared menu of commands is gone
        assert "Movement: MoveTo" not in SYSTEM_PROMPT and "MoveTo" not in SYSTEM_PROMPT
