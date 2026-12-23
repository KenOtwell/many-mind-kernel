"""A line aimed at another NPC by name wakes that NPC with the line itself (Ken, 2026-12-19).

The words reach the listener's own block as `wake` ("Lydia said to you: ..."), not only the shared scene, where a player's line
in the prompt outshines them (measured). A listener that fires later in the round sees it; one that does not is eligible for an
idle round. The game's own later report of the same line must not wake it a second time.
"""
from __future__ import annotations

import pytest

from progeny.api import routes
from progeny.src import idle, round_policy, wakes
from tests.fixtures.factories import make_turn_package, prompt_payload
from tests.test_round_delivery import Frames, Scripted, _play, _reply, _silent, _state  # noqa: F401


class TestAddressedNpcs:
    ALL = ["Lydia", "Mikael", "Hulda", "Afelir Morel"]

    def who(self, text, talk=(), speaker="Hulda"):
        return wakes.addressed_npcs(text, talk, speaker, self.ALL)

    def test_a_name_at_the_start_is_an_address(self):
        assert self.who("Mikael, play us something to match the mood.") == ["Mikael"]

    def test_a_name_at_the_end_is_an_address(self):
        assert self.who("Play us something, Mikael.") == ["Mikael"]
        assert self.who("Did you hear that, Lydia?") == ["Lydia"]

    def test_a_lead_word_may_come_first(self):
        assert self.who("Hey, Mikael, a song!") == ["Mikael"]
        assert self.who("Well Lydia! Over here.") == ["Lydia"]

    def test_a_name_inside_a_sentence_is_not_an_address(self):
        assert self.who("Lydia's sword is sharp.") == []
        assert self.who("I told Mikael to leave an hour ago.") == []
        assert self.who("Mikael plays beautifully.") == []

    def test_talk_with_a_target_is_an_address_whatever_the_words(self):
        assert self.who("Come closer.", talk=["Lydia"]) == ["Lydia"]
        assert self.who("Come closer.", talk=["lydia"]) == ["Lydia"]

    def test_a_full_name_or_its_first_name(self):
        assert self.who("Afelir Morel, a word.") == ["Afelir Morel"]
        assert self.who("Afelir, a word.") == ["Afelir Morel"]

    def test_the_speaker_is_never_its_own_listener(self):
        assert self.who("Hulda, you fool.", speaker="Hulda") == []

    def test_only_the_present_can_be_addressed(self):
        assert wakes.addressed_npcs("Belethor, a word.", [], "Hulda", self.ALL) == []

    def test_a_second_name_mid_sentence_is_not_a_second_listener_and_empty_is_nobody(self):
        assert self.who("Lydia, Mikael, quiet!") == ["Lydia"]
        assert self.who("") == []


class TestSmallHelpers:
    def test_has_news_ignores_silent_reasons(self):
        board = wakes.WakeBoard()
        board.post("Lydia", "player_spoke", "Ken", "", silent=True)
        assert board.has("Lydia") and not board.has_news("Lydia")
        board.post("Lydia", "hostile_seen", "Bear", "A hostile Bear is in range, not known to be attacking.")
        assert board.has_news("Lydia")

    def test_fire_log_since(self):
        clock = [100.0]
        log = round_policy.FireLog(clock=lambda: clock[0])
        assert log.since("Lydia") is None
        log.mark("Lydia")
        clock[0] += 7.5
        assert log.since("Lydia") == 7.5

    def test_the_player_hears_unless_the_npc_is_far_or_unknown(self):
        listen = lambda far, dist=None: idle.has_listener(  # noqa: E731
            "Lydia", ["Lydia", "Hulda"], lambda n: far, lambda a, b: dist)
        assert listen(False) and listen(None)          # near, or not known: not a reason to silence
        assert not listen(True)                        # far, nobody else near
        assert listen(True, 400.0)                     # far from the player, an NPC within earshot
        assert not listen(True, 900.0)                 # too far from it

    def test_alone_and_far_is_silent(self):
        assert not idle.has_listener("Lydia", ["Lydia"], lambda n: True, lambda a, b: 1.0)


def _wake_texts(llm: Scripted, agent: str) -> list[str]:
    block = prompt_payload(llm.prompts[agent])["agents"][0]
    return [w["what"] for w in block.get("wake", [])]


class TestInARound:
    @pytest.mark.asyncio
    async def test_a_listener_who_fires_later_sees_the_line_in_its_own_block(self):
        llm = Scripted({"Lydia": _reply("Lydia", "Belethor, mind the cart.")})
        await _play(make_turn_package("Lydia, watch my back", ["Lydia", "Belethor"]), llm, Frames())
        assert _wake_texts(llm, "Belethor") == ['Lydia said to you: "Belethor, mind the cart."']
        assert _wake_texts(llm, "Lydia") == []
        assert not routes._wake_board.has("Belethor")  # it fired, so the reason is answered

    @pytest.mark.asyncio
    async def test_one_who_already_fired_keeps_it_pending_for_an_idle_round(self):
        llm = Scripted({"Lydia": _reply("Lydia", "Belethor, give him a fair price.")})
        await _play(make_turn_package("Belethor, how much for this?", ["Lydia", "Belethor"]), llm, Frames())
        assert routes._wake_board.has_news("Belethor")
        assert routes._wake_board.pending("Belethor")[0].text == 'Lydia said to you: "Belethor, give him a fair price."'

    @pytest.mark.asyncio
    async def test_a_line_about_someone_wakes_nobody(self):
        llm = Scripted({"Lydia": _reply("Lydia", "Belethor's cart is a danger.")})
        await _play(make_turn_package("Belethor, how much for this?", ["Lydia", "Belethor"]), llm, Frames())
        assert not routes._wake_board.has_news("Belethor")

    @pytest.mark.asyncio
    async def test_a_silent_npc_wakes_nobody(self):
        llm = Scripted({"Lydia": _silent("Lydia")})
        await _play(make_turn_package("Belethor, how much for this?", ["Lydia", "Belethor"]), llm, Frames())
        assert not routes._wake_board.has_news("Belethor")


class TestTheGamesOwnReport:
    def _posting(self):
        return wakes.Posting("Belethor", "spoken_to", "Lydia", "Lydia spoke to you.")

    def test_the_same_line_reported_by_the_game_is_not_a_second_wake(self):
        routes._recent_directed[("Lydia", "Belethor")] = routes.time.monotonic()
        routes._apply_posting(self._posting())
        assert not routes._wake_board.has("Belethor")
        routes._apply_posting(self._posting())      # the first report consumed it: a new line is news
        assert routes._wake_board.has_news("Belethor")

    def test_an_old_directed_line_does_not_hide_a_new_one(self):
        routes._recent_directed[("Lydia", "Belethor")] = routes.time.monotonic() - routes.DIRECTED_DEDUPE_SECONDS - 1
        routes._apply_posting(self._posting())
        assert routes._wake_board.has_news("Belethor")

    def test_a_line_to_someone_else_is_still_news(self):
        routes._recent_directed[("Lydia", "Ysolda")] = routes.time.monotonic()
        routes._apply_posting(self._posting())
        assert routes._wake_board.has_news("Belethor")


class TestTheChain:
    def test_a_new_event_lets_npcs_answer_one_another_again(self):
        routes._idle_chain = idle.CHAIN_MAX
        routes._apply_posting(wakes.Posting("Lydia", "hostile_seen", "Bear", "A hostile Bear is in range, not known to be attacking."))
        assert routes._idle_chain == 0

    def test_a_directed_line_does_not_reset_it(self):
        routes._idle_chain = 2
        routes._apply_posting(wakes.Posting("Lydia", "spoken_to", "Hulda", "Hulda spoke to you."))
        assert routes._idle_chain == 2
