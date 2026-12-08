"""Affordances: capabilities that follow from who an NPC is (progeny.src.affordances)."""
from __future__ import annotations

import json

import pytest

from progeny.src import affordances
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import AgentBuffer, TurnContext
from progeny.src.identity_kernel import IdentityKernel, parse_kernel
from progeny.src.prompt_formatter import SYSTEM_PROMPT, build_prompt
from tests.fixtures.factories import prompt_payload


def _kernel(agent_id: str = "Deem-Ja", occupation: str = "", tags=(), bio: str = "") -> IdentityKernel:
    public = {"occupation": occupation} if occupation else {}
    return IdentityKernel(agent_id=agent_id, slug=agent_id.lower(), public=public,
                          tags=list(tags), bio_text=bio)


class TestWhoCanPerform:
    @pytest.mark.parametrize("occupation", [
        "Bard", "Student Bard", "Lumberjack and Bard", "Musician/Bard", "bard", "Court Minstrel",
    ])
    def test_performer_occupations(self, occupation):
        assert affordances.for_agent(_kernel(occupation=occupation)) is not None

    @pytest.mark.parametrize("occupation", [
        "Blacksmith", "Innkeeper", "Housecarl", "Bardiche Maker", "Hardbard", "",
    ])
    def test_non_performers(self, occupation):
        assert affordances.for_agent(_kernel(occupation=occupation)) is None

    def test_tags_count(self):
        assert affordances.for_agent(_kernel(occupation="Innkeeper", tags=["musician"])) is not None

    def test_bio_text_is_not_searched(self):
        kernel = _kernel(occupation="Farmer", bio="Her late husband was a bard who never came home.")
        assert affordances.for_agent(kernel) is None

    def test_no_kernel_means_no_affordance(self):
        assert affordances.for_agent(None) is None

    def test_works_from_a_parsed_seed_profile(self):
        payload = {"slug": "lisette", "personality": {"name": "Lisette", "occupation": "Bard"},
                   "bio_text": "", "tags": [], "has_personality": True}
        assert affordances.for_agent(parse_kernel("Lisette", payload)) is not None


class TestPerformBlock:
    def test_block_names_the_commands_and_choices(self):
        block = affordances.for_agent(_kernel(occupation="Bard"))["perform"]
        assert block["play"] == "PlaySong" and block["stop"] == "StopSong"
        assert "The Dragonborn Comes" in block["songs"]
        assert block["instruments"] == ["Lute", "Flute", "Drum", "Any"]

    def test_block_is_json_serialisable(self):
        json.dumps(affordances.for_agent(_kernel(occupation="Bard")))


class TestSwitch:
    def test_default_enables_perform(self, monkeypatch):
        monkeypatch.delenv("MMK_AFFORDANCES", raising=False)
        assert affordances.enabled_affordances() == {"perform"}

    def test_empty_disables_everything(self, monkeypatch):
        monkeypatch.setenv("MMK_AFFORDANCES", "")
        assert affordances.for_agent(_kernel(occupation="Bard")) is None

    def test_other_names_do_not_enable_perform(self, monkeypatch):
        monkeypatch.setenv("MMK_AFFORDANCES", "something_else")
        assert affordances.for_agent(_kernel(occupation="Bard")) is None

    def test_list_is_trimmed_and_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("MMK_AFFORDANCES", " Perform , other ")
        assert affordances.for_agent(_kernel(occupation="Bard")) is not None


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
    def test_only_the_performer_sees_it(self):
        offered = affordances.for_agent(_kernel(occupation="Bard"))
        roster = [ScheduledAgent(agent_id="Deem-Ja", tier=0, ticks_since_last_action=0),
                  ScheduledAgent(agent_id="Bryst", tier=0, ticks_since_last_action=0)]
        agents = _agents(build_prompt(_ctx(["Deem-Ja", "Bryst"]), roster,
                                      affordances={"Deem-Ja": offered}))
        assert agents["Deem-Ja"]["affordances"]["perform"]["play"] == "PlaySong"
        assert "affordances" not in agents["Bryst"]

    @pytest.mark.parametrize("tier,present", [(0, True), (1, True), (2, False), (3, False)])
    def test_only_acting_tiers_carry_it(self, tier, present):
        offered = affordances.for_agent(_kernel(occupation="Bard"))
        roster = [ScheduledAgent(agent_id="Deem-Ja", tier=tier, ticks_since_last_action=0)]
        agents = _agents(build_prompt(_ctx(["Deem-Ja"]), roster, affordances={"Deem-Ja": offered}))
        assert ("affordances" in agents["Deem-Ja"]) is present

    def test_none_leaves_the_prompt_unchanged(self):
        roster = [ScheduledAgent(agent_id="Deem-Ja", tier=0, ticks_since_last_action=0)]
        plain = build_prompt(_ctx(["Deem-Ja"]), roster)
        assert build_prompt(_ctx(["Deem-Ja"]), roster, affordances=None) == plain
        assert "affordances" not in _agents(plain)["Deem-Ja"]

    def test_system_prompt_explains_affordances_without_naming_every_npc(self):
        assert "AFFORDANCES" in SYSTEM_PROMPT
        assert "PlaySong" in SYSTEM_PROMPT and "StopSong" in SYSTEM_PROMPT
