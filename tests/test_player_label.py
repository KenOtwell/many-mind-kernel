"""The plugin puts a speaker label on every player input ("Ken:going hunting."): the NPCs are shown the words (2026-12-24)."""
from __future__ import annotations

import pytest

from progeny.src.event_accumulator import EventAccumulator, strip_speaker_label
from shared.schemas import TickPackage, TypedEvent


class TestTheLabel:
    def test_the_players_own_label_goes(self):
        assert strip_speaker_label("Ken:going hunting.", "Ken") == "going hunting."
        assert strip_speaker_label("ken: going hunting.", "Ken") == "going hunting."

    def test_only_the_first_label_goes(self):
        assert strip_speaker_label("Ken:note: this", "Ken") == "note: this"

    def test_text_with_no_label_is_left_alone(self):
        for text in ("What do you think about the war?", "", "Hello, Brian."):
            assert strip_speaker_label(text, "Ken") == text

    def test_a_colon_that_is_not_the_players_label_stays_when_the_name_is_known(self):
        assert strip_speaker_label("Remember: bring the key.", "Ken") == "Remember: bring the key."
        assert strip_speaker_label("Lydia: stay close.", "Ken") == "Lydia: stay close."

    def test_without_the_name_a_short_capitalised_label_goes(self):
        assert strip_speaker_label("Ken:going hunting.") == "going hunting."
        assert strip_speaker_label("Ken Otwell:going hunting.") == "going hunting."

    def test_without_the_name_a_sentence_before_a_colon_stays(self):
        assert strip_speaker_label("remember: bring the key.") == "remember: bring the key."
        assert strip_speaker_label("This is a long sentence before the colon: ok") == "This is a long sentence before the colon: ok"

    def test_a_label_with_digits_is_not_a_name(self):
        assert strip_speaker_label("Chapter 3: begin") == "Chapter 3: begin"

    def test_a_name_with_a_space(self):
        assert strip_speaker_label("Ken Otwell:hello", "Ken Otwell") == "hello"


@pytest.mark.parametrize("event_type", ["inputtext", "inputtext_s", "ginputtext", "ginputtext_s"])
def test_every_input_type_reaches_the_turn_without_its_label(event_type):
    acc = EventAccumulator()
    event = TypedEvent(event_type=event_type, local_ts="t", game_ts=1.0, raw_data="Ken:the game around here.")
    ctx = acc.ingest(TickPackage(events=[event], active_npc_ids=["Bryst"], player_name="Ken"))
    assert ctx is not None and ctx.player_input == "the game around here."
