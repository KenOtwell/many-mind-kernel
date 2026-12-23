"""A line an NPC says to nobody in particular is HEARD by the NPCs near it (Ken, 2026-12-19).

Scope (Ken's decision): SPONTANEOUS lines only, meaning an idle round's lines and the game's own NPC dialogue (`_speech`).
An NPC's answer to the player in a player round wakes no one else. The hearers are woken with the speaker NAMED
(`Hulda said: "..."`, never through the player slot, which made NPCs answer her as if she were the player), and each one
remembers the line and has it in its own dialogue history. A line aimed at an NPC by name keeps its own wake (`spoken_to`).
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from progeny.api import routes
from progeny.src import idle, round_policy, wakes
from progeny.src.event_accumulator import EventAccumulator
from shared.schemas import LineSettlement
from tests.fixtures.factories import make_turn_package
from tests.test_idle_worker import IdleLLM, news, play, reply, scene
from tests.test_player_memory import _infonpc, _pkg, _speech
from tests.test_round_delivery import NOW, Frames, Scripted, _patched, _play, _reply, _state  # noqa: F401

LINE = "The mead is watered down again."


@pytest.fixture(autouse=True)
def _fast_overhearing(monkeypatch):
    monkeypatch.setattr(idle, "PAUSE_SECONDS", 0.0)
    monkeypatch.setattr(idle, "COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(idle, "NPC_COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(idle, "ANSWER_PAUSE_SECONDS", 0.0)
    monkeypatch.setattr(idle, "OVERHEAR", True)
    monkeypatch.setattr(round_policy, "ROUND_SIZE", 3)


@pytest.fixture
def memory(monkeypatch):
    """Stand-ins for the Qdrant client and the enrichment gate; the tests read what was written."""
    ingest = AsyncMock(return_value="key")
    monkeypatch.setattr(routes.progeny_qdrant, "get_client", lambda: object())
    monkeypatch.setattr(routes.qdrant_wrapper, "ingest", ingest)
    return ingest


def _heard_writes(ingest: AsyncMock) -> list[dict]:
    return [c.kwargs for c in ingest.await_args_list if c.kwargs["event_type"] == "heard_speech"]


def _history(agent: str) -> list[dict]:
    buf = routes._accumulator._agent_buffers.get(agent)
    return buf.dialogue_history if buf is not None else []


def _heard_wakes(*agents: str) -> dict[str, list[str]]:
    return {a: [w.text for w in routes._wake_board.pending(a) if w.kind == "heard"] for a in agents}


def _no_link() -> None:
    """Nothing settles lines (the link is not reporting playback), yet the floor lets an idle round speak: a line is remembered the
    moment it is generated. (A real unlinked floor says `can_speak` False, which drops idle speech, so this is a stub.)"""
    routes._speech_floor = SimpleNamespace(can_speak=True, link_up=False, known=False)


class TestWhoIsNear:
    @staticmethod
    def near(speaker, active, far=None, dist=None):
        return idle.hearers_of(speaker, active, lambda n: (far or {}).get(n, False), lambda a, b: dist)

    def test_those_the_game_lists_as_near_hear_and_the_speaker_does_not(self):
        assert self.near("Hulda", ["Lydia", "Hulda", "Mikael"]) == ["Lydia", "Mikael"]

    def test_before_the_game_has_listed_anyone_not_knowing_is_no_reason_to_leave_someone_out(self):
        assert idle.hearers_of("Hulda", ["Lydia", "Hulda"], lambda n: None, lambda a, b: None) == ["Lydia"]

    def test_one_far_from_the_player_hears_only_within_earshot(self):
        far = {"Mikael": True}
        assert self.near("Hulda", ["Mikael"], far) == []                       # far, and no poll to say how far from her
        assert self.near("Hulda", ["Mikael"], far, dist=400.0) == ["Mikael"]   # within MMK_IDLE_EARSHOT_UNITS
        assert self.near("Hulda", ["Mikael"], far, dist=900.0) == []

    def test_a_far_speaker_is_heard_by_whoever_stands_close_to_her(self):
        far = {"Hulda": True, "Mikael": True}
        assert self.near("Hulda", ["Mikael"], far, dist=300.0) == ["Mikael"]
        assert self.near("Hulda", ["Mikael"], far) == []


class TestTheGamesOwnLines:
    @staticmethod
    def lines(listener, companions=(), speaker="Lydia", text="Well met.", present=("Lydia", "Belethor", "Ysolda")):
        event = _speech(text, listener, list(companions), speaker=speaker)
        return wakes.overheard_lines([event], present, lambda n: n in ("Ken", "", "Player") or n.startswith("#"))

    def test_a_line_to_nobody_or_to_the_player_is_for_the_room(self):
        [heard] = self.lines("Ken", ["Belethor"])
        assert (heard.speaker, heard.text, heard.companions) == ("Lydia", "Well met.", ("Belethor",))
        assert len(self.lines("")) == 1

    def test_a_line_to_an_npc_is_that_npcs_wake_not_the_rooms(self):
        assert self.lines("Belethor") == []

    def test_the_players_own_line_is_not_one(self):
        assert self.lines("Lydia", speaker="Ken") == []

    def test_nothing_said_is_nothing_heard_and_placeholders_are_not_companions(self):
        assert self.lines("Ken", text="  ") == []
        [heard] = self.lines("Ken", ["#HERIKA_NPC1#", "Belethor"])
        assert heard.companions == ("Belethor",)


class TestTheHistoryEntry:
    def test_a_hearer_gets_a_private_attributed_entry_and_the_speaker_none(self):
        acc = EventAccumulator()
        acc.record_heard_line("Hulda", LINE, ["Lydia", "Hulda", "Mikael"])
        assert acc._agent_buffers["Lydia"].dialogue_history == [{"role": "user", "content": f"Hulda said: {LINE}"}]
        assert acc._agent_buffers["Mikael"].dialogue_history == [{"role": "user", "content": f"Hulda said: {LINE}"}]
        assert "Hulda" not in acc._agent_buffers
        assert acc._group_memory.verbatim == []   # the speaker's own record puts it in the shared timeline


class TestInAnIdleRound:
    @pytest.mark.asyncio
    async def test_a_line_to_nobody_wakes_the_near_npcs_with_the_speaker_named(self, memory):
        scene(["Hulda", "Lydia", "Mikael"])
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        assert _heard_wakes("Lydia", "Mikael", "Hulda") == {
            "Lydia": [f'Hulda said: "{LINE}"'], "Mikael": [f'Hulda said: "{LINE}"'], "Hulda": []}

    @pytest.mark.asyncio
    async def test_a_heard_line_makes_eligible_but_owes_no_answer(self, memory):
        scene(["Hulda", "Lydia"])
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        assert routes._wake_board.has_news("Lydia") and not routes._is_answerer("Lydia")

    @pytest.mark.asyncio
    async def test_a_line_to_a_named_npc_wakes_that_npc_alone(self, memory):
        scene(["Hulda", "Lydia", "Mikael"])
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", "Lydia, fetch the good mead.")}))
        assert [w.kind for w in routes._wake_board.pending("Lydia")] == ["spoken_to"]
        assert routes._wake_board.pending("Mikael") == []
        assert _history("Mikael") == [] and _heard_writes(memory) == []

    @pytest.mark.asyncio
    async def test_a_far_npc_does_not_hear_and_the_absent_are_not_here_to(self, memory):
        scene(["Hulda", "Lydia", "Mikael", "Saadia"], far=("Mikael",))
        routes._accumulator._unlisted["Saadia"] = 9      # the game's lists stopped showing her
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        assert _heard_wakes("Lydia", "Mikael", "Saadia") == {"Lydia": [f'Hulda said: "{LINE}"'], "Mikael": [], "Saadia": []}

    @pytest.mark.asyncio
    async def test_switched_off_only_the_speaker_keeps_the_line(self, monkeypatch, memory):
        monkeypatch.setattr(idle, "OVERHEAR", False)
        scene(["Hulda", "Lydia"])
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        assert routes._wake_board.pending("Lydia") == [] and _history("Lydia") == [] and _heard_writes(memory) == []

    @pytest.mark.asyncio
    async def test_a_line_that_was_dropped_is_heard_by_nobody(self, memory):
        scene(["Hulda", "Lydia"], far=("Hulda", "Lydia"))   # nobody in earshot of Hulda: the words are dropped
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        assert routes._wake_board.pending("Lydia") == [] and _heard_writes(memory) == []


class TestOnlySpontaneousSpeech:
    @pytest.mark.asyncio
    async def test_an_answer_to_the_player_wakes_nobody_else(self, memory):
        llm = Scripted({"Lydia": _reply("Lydia", "As you wish, my Thane.")})
        await _play(make_turn_package("Everyone, listen up.", ["Lydia", "Belethor"]), llm, Frames())
        assert _heard_wakes("Lydia", "Belethor") == {"Lydia": [], "Belethor": []}
        assert _heard_writes(memory) == []


class TestWhatTheyRemember:
    @pytest.mark.asyncio
    async def test_with_no_link_it_is_remembered_at_once(self, memory):
        scene(["Hulda", "Lydia", "Mikael"])
        _no_link()
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        for hearer in ("Lydia", "Mikael"):
            assert _history(hearer) == [{"role": "user", "content": f"Hulda said: {LINE}"}]
        writes = _heard_writes(memory)
        assert sorted(w["agent_id"] for w in writes) == ["Lydia", "Mikael"]
        for w in writes:
            assert w["text"] == f"Hulda said: {LINE}" and w["collection"]
            assert w["extra_payload"]["referents"] == ["Hulda", "Lydia", "Mikael"]
            assert w["emotional_override"] is not None and len(w["emotional_override"]) == 15  # the hearer's own reaction

    @pytest.mark.asyncio
    async def test_with_a_link_it_waits_for_the_line_to_be_spoken(self, memory):
        scene(["Hulda", "Lydia"])
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        [line] = routes._own_lines.pending()
        assert line.heard_by == ("Lydia",)
        assert _history("Lydia") == [] and _heard_writes(memory) == []      # not yet said as far as anyone knows
        routes._own_lines.on_settlement(LineSettlement(
            turn_id=line.turn_id, agent_id="Hulda", status="played", spoken_text=LINE, delivered_at=NOW, settled_at=NOW))
        await routes._commit_lines(wait=False)
        assert _history("Lydia") == [{"role": "user", "content": f"Hulda said: {LINE}"}]
        assert [w["agent_id"] for w in _heard_writes(memory)] == ["Lydia"]

    @pytest.mark.asyncio
    async def test_a_cut_off_line_is_heard_only_as_far_as_it_was_spoken(self, memory):
        scene(["Hulda", "Lydia"])
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        [line] = routes._own_lines.pending()
        routes._own_lines.on_settlement(LineSettlement(
            turn_id=line.turn_id, agent_id="Hulda", status="cut_off", spoken_text="The mead is", delivered_at=NOW, settled_at=NOW))
        await routes._commit_lines(wait=False)
        assert _history("Lydia") == [{"role": "user", "content": "Hulda said: The mead is\u2014"}]   # everyone heard it stop
        assert [w["text"] for w in _heard_writes(memory)] == ["Hulda said: The mead is"]              # the memory has the plain words

    @pytest.mark.asyncio
    async def test_a_line_never_spoken_is_not_remembered_by_anyone(self, memory):
        scene(["Hulda", "Lydia"])
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        [line] = routes._own_lines.pending()
        routes._own_lines.on_settlement(LineSettlement(
            turn_id=line.turn_id, agent_id="Hulda", status="never_spoken", delivered_at=NOW, settled_at=NOW))
        await routes._commit_lines(wait=False)
        assert _history("Lydia") == [] and _heard_writes(memory) == []

    @pytest.mark.asyncio
    async def test_without_qdrant_the_history_is_still_written(self):
        scene(["Hulda", "Lydia"])
        _no_link()
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))      # no client: the write is skipped, not fatal
        assert _history("Lydia") == [{"role": "user", "content": f"Hulda said: {LINE}"}]


class TestTheChain:
    @pytest.mark.asyncio
    async def test_at_the_cap_the_line_is_still_heard_but_wakes_no_one(self, monkeypatch, memory):
        monkeypatch.setattr(idle, "CHAIN_MAX", 1)
        scene(["Hulda", "Lydia"])
        _no_link()
        routes._idle_chain = 1
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        assert routes._wake_board.pending("Lydia") == [] and routes._idle_chain == 1
        assert _history("Lydia") == [{"role": "user", "content": f"Hulda said: {LINE}"}]

    @pytest.mark.asyncio
    async def test_a_line_that_wakes_someone_counts_as_a_hand_off(self):
        scene(["Hulda", "Lydia"])
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        assert routes._idle_chain == 1

    @pytest.mark.asyncio
    async def test_a_runaway_exchange_ends_at_the_cap(self, monkeypatch):
        """Two NPCs who always answer each other's unnamed line: the cap is what ends it (without one it would not)."""
        monkeypatch.setattr(idle, "CHAIN_MAX", 3)
        scene(["Lydia", "Hulda"])
        _no_link()                       # lines are remembered at once, so the worker does not wait for Falcon's settlement
        news("Lydia")
        llm = IdleLLM({"Lydia": reply("Lydia", "Quiet tonight."), "Hulda": reply("Hulda", "Aye, too quiet.")})
        with _patched(llm):
            routes._kick_idle()
            await routes._idle_task
        assert llm.calls == ["Lydia", "Hulda", "Lydia", "Hulda"]
        assert not routes._wake_board.has_news("Lydia") and not routes._wake_board.has_news("Hulda")

    @pytest.mark.asyncio
    async def test_a_hostile_is_just_another_wake_beside_the_chatter(self):
        scene(["Hulda", "Lydia"])
        _no_link()
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        news("Lydia", text="A hostile Bear is in range, not known to be attacking.")
        shown = [w["what"] for w in routes._wake_board.view("Lydia")[0]]
        assert shown == [f'Hulda said: "{LINE}"', "A hostile Bear is in range, not known to be attacking."]


class TestTheGamesOwnDialogue:
    @pytest.mark.asyncio
    async def test_the_companions_hear_it_and_the_rest_do_not(self, memory):
        await routes.ingest_tick(_pkg([_speech("Well met, traveler.", "Ken", ["Belethor"], speaker="Lydia")],
                                      ["Lydia", "Belethor", "Ysolda"]))
        assert _heard_wakes("Belethor", "Ysolda", "Lydia") == {
            "Belethor": ['Lydia said: "Well met, traveler."'], "Ysolda": [], "Lydia": []}
        assert _history("Belethor") == [{"role": "user", "content": "Lydia said: Well met, traveler."}]
        assert [w["agent_id"] for w in _heard_writes(memory)] == ["Belethor"]

    @pytest.mark.asyncio
    async def test_with_no_companions_listed_the_near_npcs_hear_it(self, memory):
        await routes.ingest_tick(_pkg([_infonpc(("Lydia", False), ("Belethor", False), ("Ysolda", True)),
                                       _speech("Well met, traveler.", "Ken", [], speaker="Lydia")],
                                      ["Lydia", "Belethor", "Ysolda"]))
        assert [a for a, texts in _heard_wakes("Belethor", "Ysolda").items() if texts] == ["Belethor"]

    @pytest.mark.asyncio
    async def test_a_game_line_does_not_stop_the_chain(self):
        routes._idle_chain = 5
        await routes.ingest_tick(_pkg([_speech("Well met.", "Ken", ["Belethor"], speaker="Lydia")], ["Lydia", "Belethor"]))
        assert routes._idle_chain == 0      # something new happened in the world

    @pytest.mark.asyncio
    async def test_a_line_to_an_npc_wakes_the_listener_only(self, memory):
        await routes.ingest_tick(_pkg([_speech("Fetch the mead.", "Belethor", ["Ysolda"], speaker="Lydia")],
                                      ["Lydia", "Belethor", "Ysolda"]))
        assert [w.kind for w in routes._wake_board.pending("Belethor")] == ["spoken_to"]
        assert routes._wake_board.pending("Ysolda") == [] and _heard_writes(memory) == []

    @pytest.mark.asyncio
    async def test_the_players_own_speech_is_not_overheard_this_way(self, memory):
        await routes.ingest_tick(_pkg([_speech("Hello", "Lydia", ["Belethor"])], ["Lydia", "Belethor"]))
        assert routes._wake_board.pending("Belethor") == [] and _heard_writes(memory) == []

    @pytest.mark.asyncio
    async def test_the_games_report_of_a_line_this_server_generated_is_not_heard_twice(self, memory):
        routes._recent_spoken[routes._line_key("Lydia", "Well met, traveler.")] = time.monotonic()
        pkg = _pkg([_speech("Well met, traveler!", "Ken", ["Belethor"], speaker="Lydia")], ["Lydia", "Belethor"])
        await routes.ingest_tick(pkg)
        assert routes._wake_board.pending("Belethor") == [] and _heard_writes(memory) == []
        await routes.ingest_tick(_pkg([_speech("Well met, traveler.", "Ken", ["Belethor"], speaker="Lydia")],
                                      ["Lydia", "Belethor"]))   # the report consumed the entry: a repeat is news
        assert _heard_wakes("Belethor") == {"Belethor": ['Lydia said: "Well met, traveler."']}

    @pytest.mark.asyncio
    async def test_a_line_generated_here_is_registered_for_that_check(self):
        scene(["Hulda", "Lydia"])
        news("Hulda")
        await play(IdleLLM({"Hulda": reply("Hulda", LINE)}))
        assert routes._line_key("Hulda", LINE.upper()) in routes._recent_spoken     # case and punctuation aside

    @pytest.mark.asyncio
    async def test_switched_off_the_game_lines_are_not_heard(self, monkeypatch, memory):
        monkeypatch.setattr(idle, "OVERHEAR", False)
        await routes.ingest_tick(_pkg([_speech("Well met.", "Ken", ["Belethor"], speaker="Lydia")], ["Lydia", "Belethor"]))
        assert routes._wake_board.pending("Belethor") == [] and _heard_writes(memory) == []


class TestSmallHelpers:
    def test_the_line_key_ignores_case_punctuation_and_spacing(self):
        assert routes._line_key("Lydia", "  Well   met, TRAVELER! ") == routes._line_key("Lydia", "well met traveler")
        assert routes._line_key("Lydia", "Well met.") != routes._line_key("Hulda", "Well met.")

    def test_old_entries_are_pruned(self):
        table = {("a", "x"): time.monotonic() - routes.DIRECTED_DEDUPE_SECONDS - 1, ("b", "y"): time.monotonic()}
        routes._prune_recent(table)
        assert list(table) == [("b", "y")]
