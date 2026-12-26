"""Nobody knows the player's name until the player says it where they can hear (Ken, 2026-12-26; progeny/src/player_name.py).

Pins down: what counts as the player giving their name; the prompt's NARRATION saying "the player" while everything anyone SAID (dialogue,
quoted speech, the player's own line) keeps the name, and the system prompt is never touched; the board of who knows the name, kept in a file;
and the pipeline: a stranger's player entry has no name, the player saying it teaches exactly the NPCs who heard (the addressed one answers
already knowing it), those out of earshot stay strangers, a name overheard in someone's mouth teaches nothing, one stranger in a group makes the
entry "a stranger" for all of them, the shared prefix is the same bytes whoever knows the name, and MMK_HIDE_PLAYER_NAME=0 turns it all off.
"""
from __future__ import annotations

import json

import pytest

from progeny.api import routes
from progeny.src import player_name
from progeny.src import prompt_formatter
from progeny.src.player_name import PlayerNameBoard, STRANGER_ENTRY, narrate, offers_name
from tests.fixtures.factories import make_turn_package, prompt_payload
from tests.test_round_delivery import Frames, Scripted, _play, _state  # noqa: F401  (_state is an autouse fixture)

NAME = "Ken"


class TestOffersTheName:
    @pytest.mark.parametrize("line", ["I'm Ken.", "Ken. My name is Ken.", "name's ken", "Pleased to meet you, I am KEN!", "Ken's the name",
                                      "They call me Ken, Ken of nowhere"])
    def test_the_name_said_as_a_word_is_an_introduction(self, line):
        assert offers_name(line, NAME)

    @pytest.mark.parametrize("line", ["Hello there.", "I'd like a token for the cart", "Kenneth is my cousin", "Is this the Keep?", ""])
    def test_a_word_that_merely_contains_it_is_not(self, line):
        assert not offers_name(line, NAME)

    def test_each_word_of_a_longer_name_counts_but_a_title_does_not(self):
        assert offers_name("I'm Ragnar.", "Lord Ragnar") and offers_name("Call me Otwell", "Ken Otwell")
        assert not offers_name("Yes, my lord.", "Lord Ragnar")

    def test_a_garbled_introduction_is_still_one(self):
        assert offers_name("Hello, I'm Ragnor", "Ragnar") and offers_name("my name is Rognar", "Ragnar")
        assert not offers_name("I'm tired", "Ragnar") and not offers_name("I'm Hulda", "Ragnar")

    def test_a_short_name_is_only_ever_matched_exactly(self):
        assert not offers_name("I'm Kin", "Ken") and not offers_name("I'm Kan", "Ken")


class TestNarrate:
    def _messages(self):
        group = {"player": {"name": NAME, "sex": "male"},
                 "shared_events": ["Mikael said to Ken: Mind the fire, Ken.", "Ken gave 10 gold to Hulda", "Hulda: Ken's tab is long."],
                 "shared_recent": [{"role": "Lydia", "content": "Ken, watch out!"}],
                 "wake": [{"what": 'Lydia said to you: "Ken, run." Then Ken left.'}],
                 "player_status": "Ken has left the Mare."}
        data = {"group_context": group, "agents": [{"dialogue_history": [{"role": "user", "content": "Hulda, I'm Ken."}]}],
                "player_input": {"text": "Hulda, thanks, Ken here again."}}
        return [{"role": "system", "content": "You voice NPCs. Ken is a fine name."},
                {"role": "user", "content": json.dumps(data) + "\n\nKen asked about a token. Ken left the Keep."}]

    def _out(self):
        out = narrate(self._messages(), NAME)
        head, _, tail = out[1]["content"].partition("\n\n")
        return json.loads(head), tail

    def test_what_the_system_says_about_the_player_says_the_player(self):
        data, tail = self._out()
        events = data["group_context"]["shared_events"]
        assert events[0].startswith("Mikael said to the player: ")                           # the listener is narration
        assert events[1] == "The player gave 10 gold to Hulda"                               # a sentence starts with a capital
        assert events[2] == "Hulda: the player's tab is long."
        assert data["group_context"]["wake"][0]["what"] == 'Lydia said to you: "Ken, run." Then the player left.'
        assert data["group_context"]["player_status"] == "The player has left the Mare."
        assert tail == "The player asked about a token. The player left the Keep."          # a word inside another word is left alone

    def test_what_anyone_said_keeps_the_name(self):
        data, _ = self._out()
        assert data["group_context"]["shared_events"][0].endswith("Mind the fire, Ken.")     # unquoted speech after `said to X:`
        assert data["group_context"]["shared_recent"][0] == {"role": "Lydia", "content": "Ken, watch out!"}
        assert data["agents"][0]["dialogue_history"][0]["content"] == "Hulda, I'm Ken."
        assert data["player_input"]["text"] == "Hulda, thanks, Ken here again."
        assert 'Lydia said to you: "Ken, run."' in data["group_context"]["wake"][0]["what"]  # quoted speech

    def test_the_player_entry_is_left_for_the_caller_to_decide(self):
        data, _ = self._out()
        assert data["group_context"]["player"] == {"name": NAME, "sex": "male"}

    def test_the_system_prompt_is_never_touched_and_the_input_is_not_changed(self):
        original = self._messages()
        out = narrate(original, NAME)
        assert out[0] == original[0] and "Ken" in original[1]["content"]

    def test_it_is_the_same_for_every_npc_and_a_message_without_the_name_is_returned_as_it_was(self):
        assert narrate(self._messages(), NAME) == narrate(self._messages(), NAME)
        plain = [{"role": "user", "content": json.dumps({"group_context": {"location": "Whiterun"}}) + "\n\nGo."}]
        assert narrate(plain, NAME)[0] is plain[0]

    def test_the_first_word_of_a_longer_name_is_narrated_away_too(self):
        out = narrate([{"role": "user", "content": json.dumps({"events": ["Ken Otwell sat. Otwell stood."]})}], "Ken Otwell")
        assert json.loads(out[0]["content"])["events"] == ["The player sat. The player stood."]


class TestTheBoard:
    def test_who_learned_it_knows_it_and_only_them(self):
        board = PlayerNameBoard()
        assert board.learn(["Lydia", "Hulda"], "pt1", NAME) == ["Lydia", "Hulda"]
        assert board.knows("Lydia", "pt1", NAME) and not board.knows("Mikael", "pt1", NAME)
        assert board.learn(["Lydia", "Mikael"], "pt1", NAME) == ["Mikael"]                    # only the new ones are reported

    def test_one_who_does_not_know_it_makes_a_group_a_group_of_strangers(self):
        board = PlayerNameBoard()
        board.learn(["Lydia"], "pt1", NAME)
        assert not board.anyone_unaware(["Lydia"], "pt1", NAME)
        assert board.anyone_unaware(["Lydia", "Hulda"], "pt1", NAME)

    def test_a_playthrough_and_a_player_are_kept_apart_and_case_does_not_matter(self):
        board = PlayerNameBoard()
        board.learn(["Lydia"], "pt1", NAME)
        assert board.knows("Lydia", "pt1", "KEN")
        assert not board.knows("Lydia", "pt2", NAME) and not board.knows("Lydia", "pt1", "Ragnar")

    def test_it_survives_a_restart(self, tmp_path):
        path = tmp_path / "state" / "known.json"
        PlayerNameBoard(path).learn(["Lydia", "Hulda"], "pt1", NAME)
        again = PlayerNameBoard(path)
        assert again.knows("Lydia", "pt1", NAME) and again.knows("Hulda", "pt1", NAME) and not again.knows("Mikael", "pt1", NAME)

    def test_a_missing_or_broken_file_means_nobody_knows_and_is_no_error(self, tmp_path):
        assert not PlayerNameBoard(tmp_path / "none.json").knows("Lydia", "pt1", NAME)
        broken = tmp_path / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        board = PlayerNameBoard(broken)
        assert not board.knows("Lydia", "pt1", NAME)
        board.learn(["Lydia"], "pt1", NAME)                                                   # and it can be written over
        assert PlayerNameBoard(broken).knows("Lydia", "pt1", NAME)

    def test_a_file_that_cannot_be_written_keeps_it_for_this_run(self, tmp_path):
        blocked = tmp_path / "file"
        blocked.write_text("x", encoding="utf-8")
        board = PlayerNameBoard(blocked / "known.json")                                       # its parent is a file
        board.learn(["Lydia"], "pt1", NAME)
        assert board.knows("Lydia", "pt1", NAME)


@pytest.fixture
def hiding(monkeypatch):
    monkeypatch.setattr(player_name, "ENABLED", True)


def _turn(text: str, ids, *, far=()):
    routes._accumulator._earshot_beings = {n: n in far for n in ids}
    return make_turn_package(text, list(ids)).model_copy(update={"player_name": NAME})


def _player_entry(llm: Scripted, agent: str) -> str:
    return prompt_payload(llm.prompts[agent])["group_context"]["player"]["name"]


class TestThePipeline:
    @pytest.mark.asyncio
    async def test_a_stranger_is_not_given_the_name(self, hiding):
        llm = Scripted()
        await _play(_turn("Lydia, what do you serve?", ["Lydia"]), llm, Frames())
        assert _player_entry(llm, "Lydia") == STRANGER_ENTRY
        assert "Ken" not in json.dumps(llm.prompts["Lydia"][1:])

    @pytest.mark.asyncio
    async def test_saying_the_name_teaches_everyone_who_heard_and_the_addressee_answers_knowing_it(self, hiding):
        llm = Scripted()
        await _play(_turn("Lydia, hello. I'm Ken.", ["Lydia", "Hulda", "Mikael"], far=("Mikael",)), llm, Frames())
        assert _player_entry(llm, "Lydia") == NAME                                            # the very turn it was said
        assert _player_entry(llm, "Hulda") == NAME                                            # in earshot, though not addressed
        assert routes._player_names.knows("Lydia", routes._lineage.playthrough_id, NAME)
        assert routes._player_names.knows("Hulda", routes._lineage.playthrough_id, NAME)
        assert not routes._player_names.knows("Mikael", routes._lineage.playthrough_id, NAME)  # out of earshot

    @pytest.mark.asyncio
    async def test_the_one_out_of_earshot_stays_a_stranger_and_the_others_keep_knowing(self, hiding):
        llm = Scripted()
        await _play(_turn("Lydia, I'm Ken.", ["Lydia", "Mikael"], far=("Mikael",)), llm, Frames())
        llm = Scripted()
        await _play(_turn("Mikael, a word?", ["Lydia", "Mikael"]), llm, Frames())             # now he can hear, but was not told
        assert _player_entry(llm, "Mikael") == STRANGER_ENTRY
        assert _player_entry(llm, "Lydia") == NAME

    @pytest.mark.asyncio
    async def test_a_name_overheard_in_someones_mouth_is_only_a_name(self, hiding, monkeypatch):
        """Lydia (who knows it) says \"Ken\" aloud: Hulda hears the word as said, and the entry still says stranger."""
        monkeypatch.setattr(prompt_formatter, "_urgency", lambda deltas: 0.0)
        routes._player_names.learn(["Lydia"], routes._lineage.playthrough_id, NAME)
        llm = Scripted({"Lydia": json.dumps({"responses": [{"agent_id": "Lydia", "utterance": "Ken, mind the bear."}]})})
        await _play(_turn("Hello everyone!", ["Lydia", "Hulda"]), llm, Frames())
        assert _player_entry(llm, "Hulda") == STRANGER_ENTRY
        assert "Ken, mind the bear." in json.dumps(prompt_payload(llm.prompts["Hulda"])["group_context"])
        assert not routes._player_names.knows("Hulda", routes._lineage.playthrough_id, NAME)

    @pytest.mark.asyncio
    async def test_the_shared_prefix_is_the_same_bytes_whoever_knows_the_name(self, hiding):
        routes._player_names.learn(["Lydia"], routes._lineage.playthrough_id, NAME)
        llm = Scripted()
        await _play(_turn("Hello everyone!", ["Lydia", "Hulda"]), llm, Frames())
        assert _player_entry(llm, "Lydia") == NAME and _player_entry(llm, "Hulda") == STRANGER_ENTRY
        assert llm.prompts["Lydia"][:2] == llm.prompts["Hulda"][:2]                           # system prompt and the stable layer

    @pytest.mark.asyncio
    async def test_a_turn_that_does_not_give_the_name_teaches_nobody(self, hiding):
        await _play(_turn("Lydia, how are you?", ["Lydia", "Hulda"]), Scripted(), Frames())
        assert not routes._player_names.knows("Lydia", routes._lineage.playthrough_id, NAME)

    @pytest.mark.asyncio
    async def test_one_stranger_in_a_group_makes_the_entry_a_stranger_for_all(self, hiding):
        routes._player_names.learn(["Lydia"], routes._lineage.playthrough_id, NAME)
        routes._accumulator.player_name = NAME
        assert routes._player_is_a_stranger_to(["Lydia", "Hulda"])
        assert not routes._player_is_a_stranger_to(["Lydia"])                                  # everyone in it knows

    @pytest.mark.asyncio
    async def test_switched_off_everyone_knows_it(self, monkeypatch):
        monkeypatch.setattr(player_name, "ENABLED", False)
        llm = Scripted()
        await _play(_turn("Lydia, what do you serve?", ["Lydia"]), llm, Frames())
        assert _player_entry(llm, "Lydia") == NAME

    @pytest.mark.asyncio
    async def test_without_a_name_from_the_game_there_is_nothing_to_hide(self, hiding):
        llm = Scripted()
        pkg = make_turn_package("Lydia, hello", ["Lydia"])                                     # no player_name on the tick
        await _play(pkg, llm, Frames())
        assert "stranger" not in json.dumps(prompt_payload(llm.prompts["Lydia"])["group_context"])
