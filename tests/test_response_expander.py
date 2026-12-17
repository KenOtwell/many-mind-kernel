"""Tests for progeny.src.response_expander."""
from __future__ import annotations

import json

from shared.constants import EMOTIONAL_DIM
from shared.schemas import ExtractionLevel
from progeny.src.response_expander import expand_response


# ---------------------------------------------------------------------------
# Valid LLM response JSON
# ---------------------------------------------------------------------------

def _lydia_response_json() -> str:
    return json.dumps({
        "responses": [
            {
                "agent_id": "Lydia",
                "utterance": "Something's not right. Stay behind me.",
                "actor_value_deltas": {"Aggression": 2, "Confidence": 3, "Mood": 1},
                "actions": [{"command": "Follow", "target": "Player"}],
                "updated_harmonics": {
                    "base_vector": [0.1, 0.6, 0.2, 0.0, 0.3, 0.0, 0.1, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4]
                },
                "new_memories": [
                    {"text": "Sensed danger near the market. Moved to protect."}
                ],
            }
        ]
    })


def _multi_agent_json() -> str:
    return json.dumps({
        "responses": [
            {
                "agent_id": "Lydia",
                "utterance": "Stay behind me.",
                "actor_value_deltas": {"Aggression": 2, "Confidence": 3},
            },
            {
                "agent_id": "Belethor",
                "utterance": "Do come back...",
                "actor_value_deltas": {"Mood": 3},
            },
            {
                "agent_id": "Heimskr",
                "actor_value_deltas": {"Mood": 1},
            },
        ]
    })


# ---------------------------------------------------------------------------
# Strict JSON parsing
# ---------------------------------------------------------------------------

class TestStrictParse:
    def test_single_agent_full_response(self):
        responses = expand_response(_lydia_response_json(), ["Lydia"])
        assert len(responses) == 1
        r = responses[0]
        assert r.agent_id == "Lydia"
        assert r.utterance == "Something's not right. Stay behind me."
        assert r.extraction_level == ExtractionLevel.STRICT

    def test_actor_value_deltas_parsed(self):
        responses = expand_response(_lydia_response_json(), ["Lydia"])
        avd = responses[0].actor_value_deltas
        assert avd is not None
        assert avd.Aggression == 2
        assert avd.Confidence == 3
        assert avd.Mood == 1

    def test_actions_parsed(self):
        responses = expand_response(_lydia_response_json(), ["Lydia"])
        actions = responses[0].actions
        assert len(actions) == 1
        assert actions[0].command == "Follow"
        assert actions[0].target == "Player"

    def test_harmonics_parsed(self):
        responses = expand_response(_lydia_response_json(), ["Lydia"])
        h = responses[0].updated_harmonics
        assert h is not None
        assert len(h.base_vector) == EMOTIONAL_DIM

    def test_new_memories_parsed(self):
        responses = expand_response(_lydia_response_json(), ["Lydia"])
        mems = responses[0].new_memories
        assert len(mems) == 1
        assert "danger" in mems[0].text

    def test_multi_agent(self):
        responses = expand_response(
            _multi_agent_json(),
            ["Lydia", "Belethor", "Heimskr"],
        )
        assert len(responses) == 3
        assert responses[0].agent_id == "Lydia"
        assert responses[1].agent_id == "Belethor"
        assert responses[2].agent_id == "Heimskr"
        assert responses[2].utterance is None  # Heimskr had no utterance

    def test_missing_agent_gets_empty_response(self):
        """LLM skipped an agent — graceful degradation."""
        raw = json.dumps({"responses": [{"agent_id": "Lydia", "utterance": "Hi"}]})
        responses = expand_response(raw, ["Lydia", "Belethor"])
        assert len(responses) == 2
        assert responses[1].agent_id == "Belethor"
        assert responses[1].utterance is None


# ---------------------------------------------------------------------------
# Validation and clamping
# ---------------------------------------------------------------------------

class TestValidation:
    def test_clamp_aggression_above_max(self):
        raw = json.dumps({
            "responses": [{"agent_id": "Lydia", "actor_value_deltas": {"Aggression": 10}}]
        })
        responses = expand_response(raw, ["Lydia"])
        assert responses[0].actor_value_deltas.Aggression == 3  # Max is 3

    def test_clamp_confidence_below_min(self):
        raw = json.dumps({
            "responses": [{"agent_id": "Lydia", "actor_value_deltas": {"Confidence": -5}}]
        })
        responses = expand_response(raw, ["Lydia"])
        assert responses[0].actor_value_deltas.Confidence == 0  # Min is 0

    def test_unknown_command_stripped(self):
        raw = json.dumps({
            "responses": [{
                "agent_id": "Lydia",
                "actions": [
                    {"command": "Follow", "target": "Player"},
                    {"command": "FlyToMoon", "target": "Masser"},  # Invalid
                ],
            }]
        })
        responses = expand_response(raw, ["Lydia"])
        assert len(responses[0].actions) == 1
        assert responses[0].actions[0].command == "Follow"

    def test_invalid_harmonics_ignored(self):
        raw = json.dumps({
            "responses": [{
                "agent_id": "Lydia",
                "updated_harmonics": {"base_vector": [1, 2, 3]},  # Wrong length
            }]
        })
        responses = expand_response(raw, ["Lydia"])
        assert responses[0].updated_harmonics is None

    def test_empty_utterance_becomes_none(self):
        raw = json.dumps({
            "responses": [{"agent_id": "Lydia", "utterance": "   "}]
        })
        responses = expand_response(raw, ["Lydia"])
        assert responses[0].utterance is None

    def test_no_actor_values_returns_none(self):
        raw = json.dumps({
            "responses": [{"agent_id": "Lydia", "actor_value_deltas": {}}]
        })
        responses = expand_response(raw, ["Lydia"])
        assert responses[0].actor_value_deltas is None


# ---------------------------------------------------------------------------
# LLM output repair (fence stripping, trailing commas)
# ---------------------------------------------------------------------------

class TestRepairPass:
    def test_markdown_json_fence_stripped(self):
        """Models often wrap JSON in ```json ... ``` fences."""
        inner = json.dumps({"responses": [{"agent_id": "Lydia", "utterance": "Hello."}]})
        fenced = f"```json\n{inner}\n```"
        responses = expand_response(fenced, ["Lydia"])
        assert responses[0].utterance == "Hello."
        assert responses[0].extraction_level == ExtractionLevel.STRICT

    def test_bare_fence_stripped(self):
        """Some models use bare ``` without json tag."""
        inner = json.dumps({"responses": [{"agent_id": "Lydia", "utterance": "Hi."}]})
        fenced = f"```\n{inner}\n```"
        responses = expand_response(fenced, ["Lydia"])
        assert responses[0].utterance == "Hi."
        assert responses[0].extraction_level == ExtractionLevel.STRICT

    def test_fence_with_surrounding_text(self):
        """Some models add preamble before the fence."""
        inner = json.dumps({"responses": [{"agent_id": "Lydia", "utterance": "Greetings."}]})
        wrapped = f"Here is the response:\n```json\n{inner}\n```\nDone."
        responses = expand_response(wrapped, ["Lydia"])
        assert responses[0].utterance == "Greetings."
        assert responses[0].extraction_level == ExtractionLevel.STRICT

    def test_trailing_comma_fixed(self):
        """Trailing commas before } or ] are a common LLM mistake."""
        raw = '{"responses": [{"agent_id": "Lydia", "utterance": "Hey.",}]}'
        responses = expand_response(raw, ["Lydia"])
        assert responses[0].utterance == "Hey."
        assert responses[0].extraction_level == ExtractionLevel.STRICT

    def test_trailing_comma_in_array(self):
        raw = '{"responses": [{"agent_id": "Lydia", "actions": [{"command": "Follow", "target": "Player"},]},]}'
        responses = expand_response(raw, ["Lydia"])
        assert responses[0].actions[0].command == "Follow"


# ---------------------------------------------------------------------------
# Plaintext fallback
# ---------------------------------------------------------------------------

class TestPlaintextFallback:
    def test_non_json_becomes_utterance(self):
        responses = expand_response(
            "I am sworn to carry your burdens.",
            ["Lydia"],
        )
        assert len(responses) == 1
        assert responses[0].utterance == "I am sworn to carry your burdens."
        assert responses[0].extraction_level == ExtractionLevel.PLAINTEXT

    def test_plaintext_only_first_agent_gets_utterance(self):
        responses = expand_response(
            "Something happened.",
            ["Lydia", "Belethor"],
        )
        assert responses[0].utterance == "Something happened."
        assert responses[1].utterance is None

    def test_empty_text_no_utterance(self):
        responses = expand_response("", ["Lydia"])
        assert responses[0].utterance is None

    def test_json_without_responses_key_falls_back(self):
        raw = json.dumps({"dialogue": "Hello there"})
        responses = expand_response(raw, ["Lydia"])
        # Should fall back to plaintext since no "responses" key
        assert responses[0].extraction_level == ExtractionLevel.PLAINTEXT


class TestModelOutputTolerance:
    """Shapes seen from Qwen3.6 on the real prompt (2026-12-04): the extractor must keep them."""

    def test_entry_keyed_by_name_is_accepted(self):
        raw = json.dumps({"responses": [{"name": "Lydia", "utterance": "Aye, I will."}]})
        out = expand_response(raw, ["Lydia"])
        assert out[0].agent_id == "Lydia" and out[0].utterance == "Aye, I will."
        assert out[0].extraction_level == ExtractionLevel.STRICT

    def test_single_unlabeled_entry_is_used_positionally(self):
        raw = json.dumps({"responses": [{"utterance": "Hello."}]})
        out = expand_response(raw, ["Lydia"])
        assert out[0].agent_id == "Lydia" and out[0].utterance == "Hello."

    def test_positional_fallback_only_for_a_single_expected_agent(self):
        raw = json.dumps({"responses": [{"utterance": "Hello."}]})
        out = expand_response(raw, ["Lydia", "Belethor"])
        assert [r.utterance for r in out] == [None, None]

    def test_wrong_name_with_one_entry_is_not_given_to_a_different_npc(self):
        """A single entry that names someone else is still used for the single expected agent."""
        raw = json.dumps({"responses": [{"agent_id": "Belethor", "utterance": "Hm."}]})
        out = expand_response(raw, ["Lydia"])
        assert out[0].agent_id == "Lydia"

    def test_entries_for_other_npcs_are_ignored(self):
        """The model answers for every present NPC; only the expected agent's entry is kept."""
        raw = json.dumps({"responses": [
            {"agent_id": "Lydia", "utterance": "Mine."},
            {"agent_id": "Belethor", "utterance": "Not mine."},
            {"agent_id": "Ysolda", "utterance": "Also not mine."},
        ]})
        out = expand_response(raw, ["Belethor"])
        assert len(out) == 1 and out[0].agent_id == "Belethor" and out[0].utterance == "Not mine."

    def test_bare_string_actions_become_commands(self):
        raw = json.dumps({"responses": [{"agent_id": "Lydia", "utterance": "On it.",
                                         "actions": ["MoveTo", "ComeCloser", "NotARealCommand"]}]})
        out = expand_response(raw, ["Lydia"])
        assert [a.command for a in out[0].actions] == ["MoveTo", "ComeCloser"]

    def test_bare_string_memories_are_kept(self):
        raw = json.dumps({"responses": [{"agent_id": "Lydia", "utterance": "Understood.",
                                         "new_memories": ["Player gave me a protective order.", "  "]}]})
        out = expand_response(raw, ["Lydia"])
        assert [m.text for m in out[0].new_memories] == ["Player gave me a protective order."]

    def test_bare_string_acts_become_effector_acts(self):
        raw = json.dumps({"responses": [{"agent_id": "Lydia", "acts": ["Follow", "NotAnAct"]}]})
        out = expand_response(raw, ["Lydia"])
        assert [a.name for a in out[0].acts] == ["Follow"]


# ---------------------------------------------------------------------------
# Per-NPC whitelist: commands an agent was not offered are dropped and logged
# ---------------------------------------------------------------------------

class TestPerNpcWhitelist:
    """expand_response(..., allowed=...): an NPC may only use the commands in its own affordances."""

    ALLOWED = {"Lydia": frozenset({"Talk", "Follow", "FreeRoam"})}

    def _raw(self, **entry) -> str:
        return json.dumps({"responses": [{"agent_id": "Lydia", "utterance": "Aye.", **entry}]})

    def test_offered_commands_pass_in_both_schemas(self):
        raw = self._raw(actions=[{"command": "Follow", "target": "Player"}],
                        acts=[{"name": "FreeRoam", "category": "effector"}])
        out = expand_response(raw, ["Lydia"], allowed=self.ALLOWED)[0]
        assert [a.command for a in out.actions] == ["Follow"]
        assert [a.name for a in out.acts] == ["FreeRoam"]

    def test_a_command_not_offered_is_dropped_from_actions_and_acts(self):
        raw = self._raw(actions=[{"command": "Follow"}, {"command": "Attack", "target": "Mikael"}],
                        acts=[{"name": "PlaySong", "arguments": {"target": "Lute"}}, {"name": "Talk"}])
        out = expand_response(raw, ["Lydia"], allowed=self.ALLOWED)[0]
        assert [a.command for a in out.actions] == ["Follow"]
        assert [a.name for a in out.acts] == ["Talk"]

    def test_the_drop_is_logged_with_agent_command_and_target(self, caplog):
        raw = self._raw(actions=[{"command": "Attack", "target": "Mikael"}])
        with caplog.at_level("WARNING", logger="progeny.src.response_expander"):
            expand_response(raw, ["Lydia"], allowed=self.ALLOWED)
        assert any("Dropped disallowed action for Lydia: Attack -> Mikael" in r.message for r in caplog.records)

    def test_a_command_nobody_knows_is_logged_too_when_a_whitelist_is_in_force(self, caplog):
        raw = self._raw(actions=[{"command": "FlyToMoon"}])
        with caplog.at_level("WARNING", logger="progeny.src.response_expander"):
            out = expand_response(raw, ["Lydia"], allowed=self.ALLOWED)[0]
        assert out.actions == []
        assert any("FlyToMoon" in r.message for r in caplog.records)

    def test_perceptual_and_cognitive_acts_are_not_effectors_and_pass(self):
        raw = self._raw(acts=[{"name": "Notice", "category": "perceptual"},
                              {"name": "Ponder", "category": "cognitive"}])
        out = expand_response(raw, ["Lydia"], allowed={"Lydia": frozenset()})[0]
        assert [a.name for a in out.acts] == ["Notice", "Ponder"]

    def test_the_utterance_and_dials_are_untouched(self):
        raw = self._raw(actor_value_deltas={"Mood": 3}, actions=[{"command": "Attack"}])
        out = expand_response(raw, ["Lydia"], allowed={"Lydia": frozenset()})[0]
        assert out.utterance == "Aye." and out.actor_value_deltas.Mood == 3 and out.actions == []

    def test_an_agent_missing_from_the_mapping_may_use_no_commands(self):
        out = expand_response(self._raw(actions=[{"command": "Talk"}]), ["Lydia"], allowed={})[0]
        assert out.actions == []

    def test_no_mapping_means_no_per_npc_check(self):
        out = expand_response(self._raw(actions=[{"command": "Attack"}]), ["Lydia"])[0]
        assert [a.command for a in out.actions] == ["Attack"]

    def test_each_agent_is_checked_against_its_own_list(self):
        raw = json.dumps({"responses": [
            {"agent_id": "Lydia", "actions": [{"command": "Attack"}]},
            {"agent_id": "Mikael", "actions": [{"command": "PlaySong"}, {"command": "Attack"}]},
        ]})
        allowed = {"Lydia": frozenset({"Attack"}), "Mikael": frozenset({"PlaySong"})}
        out = expand_response(raw, ["Lydia", "Mikael"], allowed=allowed)
        assert [a.command for a in out[0].actions] == ["Attack"]
        assert [a.command for a in out[1].actions] == ["PlaySong"]


# ---------------------------------------------------------------------------
# One sentence for bystanders
# ---------------------------------------------------------------------------

import pytest  # noqa: E402

from progeny.src.response_expander import first_sentence  # noqa: E402


class TestFirstSentence:
    @pytest.mark.parametrize("text,expected", [
        ("Aye, my lord. We ride at dawn.", "Aye, my lord."),
        ("What? Never. I refuse to go.", "What? Never."),                         # 1 word: kept with the next
        ("Hah! The Dragonborn commands the shadows. Fine.", "Hah! The Dragonborn commands the shadows."),
        ("Well... Fine, I will go.", "Well... Fine, I will go."),
        ("Dr. Smith waits. Come.", "Dr. Smith waits."),
        ("I suppose... but only once. Then never.", "I suppose... but only once."),
        ("Stay close! The road is dangerous at night.", "Stay close!"),
        ('"Stay back," she said. "Now."', '"Stay back," she said.'),
        ("No full stop here", "No full stop here"),
        ("  Aye.  ", "Aye."),
        ("", ""),
    ])
    def test_first_sentence(self, text, expected):
        assert first_sentence(text) == expected


class TestOneSentenceForBystanders:
    LONG = "Keep your voice down. This is an inn, not a barracks. Order or leave."

    def _raw(self) -> str:
        return json.dumps({"responses": [
            {"agent_id": "Lydia", "utterance": self.LONG},
            {"agent_id": "Hulda", "utterance": self.LONG},
        ]})

    def test_only_the_listed_agents_are_cut(self):
        out = expand_response(self._raw(), ["Lydia", "Hulda"], one_sentence=["Hulda"])
        assert out[0].utterance == self.LONG
        assert out[1].utterance == "Keep your voice down."

    def test_nobody_is_cut_by_default(self):
        out = expand_response(self._raw(), ["Lydia", "Hulda"])
        assert [r.utterance for r in out] == [self.LONG, self.LONG]

    def test_a_short_utterance_is_untouched(self):
        raw = json.dumps({"responses": [{"agent_id": "Hulda", "utterance": "Hm."}]})
        assert expand_response(raw, ["Hulda"], one_sentence=["Hulda"])[0].utterance == "Hm."

    def test_no_utterance_stays_none(self):
        raw = json.dumps({"responses": [{"agent_id": "Hulda", "actor_value_deltas": {"Mood": 3}}]})
        assert expand_response(raw, ["Hulda"], one_sentence=["Hulda"])[0].utterance is None

    def test_actions_and_dials_are_not_touched(self):
        raw = json.dumps({"responses": [{"agent_id": "Hulda", "utterance": self.LONG,
                                         "actor_value_deltas": {"Mood": 3},
                                         "actions": [{"command": "LookAt", "target": "Player"}]}]})
        out = expand_response(raw, ["Hulda"], one_sentence=["Hulda"])[0]
        assert out.actor_value_deltas.Mood == 3 and [a.command for a in out.actions] == ["LookAt"]

    def test_the_plaintext_fallback_is_cut_too(self):
        out = expand_response(self.LONG, ["Hulda"], one_sentence=["Hulda"])[0]
        assert out.utterance == "Keep your voice down."
        assert out.extraction_level == ExtractionLevel.PLAINTEXT

    def test_the_cut_is_logged(self, caplog):
        with caplog.at_level("INFO", logger="progeny.src.response_expander"):
            expand_response(self._raw(), ["Lydia", "Hulda"], one_sentence=["Hulda"])
        assert any("Cut Hulda's utterance to one sentence" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Salvage: a reply cut off at max_tokens must not be spoken as raw JSON (defect 14)
# ---------------------------------------------------------------------------

class TestTruncationSalvage:
    def test_a_cut_in_a_late_field_keeps_the_earlier_ones(self):
        raw = ('{"responses":[{"agent_id":"Lydia","utterance":"Aye, my lord. We ride.",'
               '"actor_value_deltas":{"Mood":3},"updated_harmonics":{"base_vector":[0.1,0.2,0.')
        out = expand_response(raw, ["Lydia"])[0]
        assert out.extraction_level == ExtractionLevel.SALVAGED
        assert out.utterance == "Aye, my lord. We ride." and out.actor_value_deltas.Mood == 3
        assert out.updated_harmonics is None

    def test_a_cut_utterance_keeps_its_full_sentences(self):
        raw = '{"responses":[{"agent_id":"Lydia","utterance":"Aye, my lord. We ride at dawn and then I will'
        out = expand_response(raw, ["Lydia"])[0]
        assert out.utterance == "Aye, my lord."
        assert out.extraction_level == ExtractionLevel.SALVAGED

    def test_a_single_cut_off_sentence_is_dropped_not_spoken(self):
        raw = '{"responses":[{"agent_id":"Lydia","utterance":"Aye, my lord, we shall ride at dawn and then'
        out = expand_response(raw, ["Lydia"])[0]
        assert out.utterance is None and out.agent_id == "Lydia"

    def test_the_raw_json_is_never_the_utterance(self):
        raw = '{"responses":[{"agent_id":"Lydia","utterance":"Aye.","actions":[{"command":"Follow","target":"Pl'
        out = expand_response(raw, ["Lydia"])[0]
        assert out.utterance == "Aye."
        assert "{" not in (out.utterance or "") and "agent_id" not in (out.utterance or "")

    def test_a_cut_action_is_dropped_and_the_complete_one_kept(self):
        raw = ('{"responses":[{"agent_id":"Lydia","utterance":"On it.",'
               '"actions":[{"command":"Follow","target":"Player"},{"command":"Attack","target":"Mik')
        out = expand_response(raw, ["Lydia"])[0]
        assert [a.command for a in out.actions] == ["Follow"]

    def test_a_half_written_action_with_a_command_but_no_complete_target_is_dropped(self):
        raw = '{"responses":[{"agent_id":"Lydia","actions":[{"command":"Attack","target":"Mik'
        assert expand_response(raw, ["Lydia"])[0].actions == []

    def test_a_number_cut_mid_way_is_not_trusted(self):
        raw = '{"responses":[{"agent_id":"Lydia","utterance":"Aye.","actor_value_deltas":{"Mood":3'
        assert expand_response(raw, ["Lydia"])[0].actor_value_deltas is None

    def test_a_cut_object_field_keeps_its_complete_members(self):
        raw = '{"responses":[{"agent_id":"Lydia","utterance":"Aye.","actor_value_deltas":{"Mood":3,"Confidence":'
        out = expand_response(raw, ["Lydia"])[0]
        assert out.utterance == "Aye." and out.actor_value_deltas.Mood == 3
        assert out.actor_value_deltas.Confidence is None

    def test_a_cut_vector_is_not_used(self):
        raw = ('{"responses":[{"agent_id":"Lydia","utterance":"Aye.",'
               '"updated_harmonics":{"base_vector":[0.1,0.2,0.3,0.')
        assert expand_response(raw, ["Lydia"])[0].updated_harmonics is None

    def test_a_cut_memory_list_keeps_the_complete_memories(self):
        raw = ('{"responses":[{"agent_id":"Lydia","utterance":"Aye.",'
               '"new_memories":[{"text":"The player trusts me."},{"text":"We left the inn at da')
        out = expand_response(raw, ["Lydia"])[0]
        assert [m.text for m in out.new_memories] == ["The player trusts me."]

    def test_two_agents_the_second_cut_and_a_third_missing(self):
        raw = ('{"responses":[{"agent_id":"Lydia","utterance":"First reply."},'
               '{"agent_id":"Belethor","utterance":"Second reply. And a cut-off')
        out = expand_response(raw, ["Lydia", "Belethor", "Ysolda"])
        assert [r.utterance for r in out] == ["First reply.", "Second reply.", None]
        assert all(r.extraction_level == ExtractionLevel.SALVAGED for r in out)

    def test_cut_before_any_entry_leaves_everyone_silent(self):
        out = expand_response('{"responses":[', ["Lydia", "Belethor"])
        assert [r.utterance for r in out] == [None, None]
        assert all(r.extraction_level == ExtractionLevel.SALVAGED for r in out)

    def test_a_preamble_before_the_json_is_not_spoken(self):
        raw = 'Sure, here you go: {"responses":[{"agent_id":"Lydia","utterance":"Hi there."},'
        out = expand_response(raw, ["Lydia"])[0]
        assert out.utterance == "Hi there."

    def test_a_dangling_escape_at_the_cut_is_handled(self):
        raw = '{"responses":[{"agent_id":"Lydia","utterance":"Aye. She said \\'
        assert expand_response(raw, ["Lydia"])[0].utterance == "Aye."

    def test_an_escaped_quote_inside_a_kept_utterance(self):
        raw = '{"responses":[{"agent_id":"Lydia","utterance":"She said \\"stay\\". Then we left. And'
        assert expand_response(raw, ["Lydia"])[0].utterance == 'She said "stay". Then we left.'

    def test_the_whitelist_and_the_one_sentence_rule_apply_to_salvaged_entries(self):
        raw = ('{"responses":[{"agent_id":"Hulda","utterance":"Keep it down. This is an inn.",'
               '"actions":[{"command":"Attack","target":"Mikael"},{"command":"LookAt","target":"Mikael"}],'
               '"updated_harmonics":{"base_vector":[0.1')
        out = expand_response(raw, ["Hulda"], allowed={"Hulda": frozenset({"LookAt"})}, one_sentence=["Hulda"])[0]
        assert out.utterance == "Keep it down."
        assert [a.command for a in out.actions] == ["LookAt"]

    def test_prose_without_json_still_takes_the_plaintext_path(self):
        out = expand_response("I am sworn to carry your burdens.", ["Lydia"])[0]
        assert out.extraction_level == ExtractionLevel.PLAINTEXT

    def test_json_without_a_responses_key_still_takes_the_plaintext_path(self):
        out = expand_response('{"dialogue": "Hello there"}', ["Lydia"])[0]
        assert out.extraction_level == ExtractionLevel.PLAINTEXT

    def test_a_stray_brace_in_prose_is_not_json(self):
        out = expand_response("I think {maybe} so. Not sure.", ["Lydia"])[0]
        assert out.extraction_level == ExtractionLevel.PLAINTEXT

    def test_pathological_nesting_does_not_crash(self):
        raw = '{"responses":' + "[" * 5000
        out = expand_response(raw, ["Lydia"])[0]
        assert out.extraction_level in (ExtractionLevel.PLAINTEXT, ExtractionLevel.SALVAGED)

    def test_the_salvage_is_logged(self, caplog):
        with caplog.at_level("WARNING", logger="progeny.src.response_expander"):
            expand_response('{"responses":[{"agent_id":"Lydia","utterance":"Aye. And', ["Lydia"])
        assert any("cut off or malformed" in r.message for r in caplog.records)
