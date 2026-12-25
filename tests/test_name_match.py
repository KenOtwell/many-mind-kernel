"""A name said to an NPC, as speech-to-text hears it (Ken, 2026-12-25: "Delfini" for Delphine got the wrong NPC or none).

An exact name still wins, now as a WORD (Hod is not in "should"); failing that, among the NPCs that are NEARBY, the one whose name sounds
closest to a name said TO someone, when it is clear enough. A guess between two NPCs is no guess.
"""
from __future__ import annotations

import pytest

from progeny.src import name_match as nm
from progeny.src import prompt_formatter as pf

NPCS = ["Delphine", "Hilde", "Hulda", "Sven", "Hod", "Faendal", "Lydia", "Alvor", "Gerdur", "Maneeshik", "Wuleen-Meeus", "Embry", "Sigrid"]


class TestBySound:
    @pytest.mark.parametrize("line, who", [
        ("Delfini, play a song.", "Delphine"),
        ("Thank you, missing your instrument there, Delfini.", "Delphine"),
        ("Hey Delfini! Come back.", "Delphine"),
        ("tell Delfini to wait", "Delphine"),
        ("Faendel, any dragons around?", "Faendal"),
        ("Lidia, come here", "Lydia"),
        ("Wuleen, what about the dragon?", "Wuleen-Meeus"),
        ("Maneshik, hold the line", "Maneeshik"),
        ("Sigred, stay close", "Sigrid"),
        ("Embree?", "Embry"),
        ("Holda, a drink please.", "Hulda"),
    ])
    def test_a_mishearing_finds_the_nearby_npc(self, line, who):
        assert nm.closest_name(line, NPCS) == who

    @pytest.mark.parametrize("line", [
        "Do you sing or do you play?", "Hold on, I should go.", "What do you think, Hod?", "I think Delfini should play",
        "Please, tell me more.", "Thank you.", "Come back.",
    ])
    def test_a_line_that_names_nobody_names_nobody(self, line):
        assert nm.closest_name(line, NPCS) is None

    def test_a_name_said_in_the_middle_of_a_sentence_is_not_guessed_at(self):
        assert nm.closest_name("I think Delfini should play", NPCS) is None

    def test_two_npcs_about_equally_close_is_nobody(self):
        assert nm.closest_name("Helda, a drink please.", ["Hilda", "Hulda"]) is None      # as close to one as to the other: no guess

    def test_a_short_name_is_only_ever_matched_exactly(self):
        assert nm.closest_name("Hold, wait.", ["Hod"]) is None and nm.closest_name("Hodd, wait.", ["Hod"]) is None

    def test_hulda_and_hilde_stay_apart(self):
        assert nm.closest_name("Hilde, a drink.", ["Hilde", "Hulda"]) == "Hilde"
        assert nm.closest_name("Hulda, a drink.", ["Hilde", "Hulda"]) == "Hulda"

    def test_only_the_candidates_given_are_considered(self):
        assert nm.closest_name("Delfini, play.", ["Hilde", "Sven"]) is None

    def test_no_candidates_no_answer(self):
        assert nm.closest_name("Delfini, play.", []) is None

    def test_how_names_sound(self):
        assert nm.sound("Delphine") == nm.sound("Delfine") and nm.sound("Lydia") == nm.sound("Lidia")
        assert nm.sound("Hulda") != nm.sound("Hilde")


class TestInTheAddresseeResolution:
    ROSTER = ["Delphine", "Hilde", "Hod", "Sven"]

    def test_the_name_as_a_word_still_wins(self):
        assert pf.resolve_addressee_with_source("Hilde, a drink please", self.ROSTER) == ("Hilde", "name")

    def test_a_name_inside_another_word_is_not_a_name(self):
        """It used to be a substring: "should" addressed Hod and "seven" addressed Sven."""
        assert pf.resolve_addressee_with_source("I should go and see seven dwarves", self.ROSTER) == (None, None)

    def test_the_first_word_of_a_long_name_counts(self):
        assert pf.resolve_addressee_with_source("Afelir, hello", ["Afelir Morel"]) == ("Afelir Morel", "name")
        assert pf.resolve_addressee_with_source("Wuleen, hello", ["Wuleen-Meeus"]) == ("Wuleen-Meeus", "name")

    def test_by_sound_among_those_nearby(self):
        got = pf.resolve_addressee_with_source("Delfini, play a song.", self.ROSTER, fuzzy_ids=["Delphine", "Sven"])
        assert got == ("Delphine", "name")

    def test_by_sound_only_for_those_nearby(self):
        assert pf.resolve_addressee_with_source("Delfini, play a song.", self.ROSTER, fuzzy_ids=["Sven"]) == (None, None)

    def test_without_the_nearby_list_it_is_as_before(self):
        assert pf.resolve_addressee_with_source("Delfini, play a song.", self.ROSTER) == (None, None)

    def test_the_game_s_listener_still_decides_when_no_name_is_clear(self):
        ctx = {"speaker": "Ken", "listener": "Hilde"}
        assert pf.resolve_addressee_with_source("A drink, please.", self.ROSTER, ctx, fuzzy_ids=self.ROSTER) == ("Hilde", "listener")
