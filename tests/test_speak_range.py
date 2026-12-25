"""NPCs the player cannot see do not talk (Ken, 2026-12-25).

On 12-25, 19 of 22 unprompted lines came from NPCs beyond 3 m (median 19 m), and 14 of 18 bystander lines in a player's round did too.
Now an NPC speaks unprompted, or as a bystander, only within idle.SPEAK_RANGE_UNITS of the player by the scene poll (default 210 units,
about 3 m): farther away its words are dropped (it may still act), it is not picked for a player's round or the heartbeat, and the NPC a
line is addressed to always answers. Without a scene poll nothing changes.
"""
from __future__ import annotations

import pytest

from progeny.api import routes
from progeny.src import idle, wakes
from progeny.src.event_accumulator import EventAccumulator
from shared.schemas import SceneNpc, ScenePlayer, SceneSnapshot
from tests.fixtures.factories import prompt_payload
from tests.test_idle_worker import IdleLLM, _fast_idle, _silent_for, news, play, reply, scene, sent  # noqa: F401
from tests.test_round_abort import Watched, _patched
from tests.test_round_delivery import Frames, _state  # noqa: F401
from tests.test_wakes import _turn, seeded  # noqa: F401


def poll(**distances: float) -> SceneSnapshot:
    return SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0),
                         npcs=[SceneNpc(name=n, x=d, y=0, z=0, distance=d) for n, d in distances.items()])


@pytest.fixture
def ranged(monkeypatch):
    monkeypatch.setattr(idle, "SPEAK_RANGE_UNITS", 210.0)


class TestTheAccumulator:
    def test_names_are_matched_without_case(self):
        acc = EventAccumulator()
        acc.scene = poll(delphine=150.0)
        assert acc.distance_to_player("Delphine") == 150.0 and acc.within_range_of_player("Delphine", 210) is True

    def test_out_of_range_in_range_and_unknown(self):
        acc = EventAccumulator()
        assert acc.within_range_of_player("Lydia", 210) is None           # no poll: not known
        acc.scene = poll(Lydia=100.0, Hulda=900.0)
        assert acc.within_range_of_player("Lydia", 210) is True and acc.within_range_of_player("Hulda", 210) is False
        assert acc.within_range_of_player("Mikael", 210) is False         # a poll that does not list him: farther than those it does

    def test_the_poller_s_lowercase_name_is_still_in_combat_under_the_games_name(self):
        from tests.test_wakes import _beings
        from shared.schemas import TickPackage
        acc = EventAccumulator()
        snap = SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0), npcs=[SceneNpc(name="delphine", x=1, y=0, z=0, distance=1, in_combat=True)])
        acc.ingest(TickPackage(events=[_beings(("Delphine", False, ()))], active_npc_ids=["Delphine"], scene=snap))
        assert acc.situation() == {"in_combat": ["Delphine"]}


class TestUnpromptedSpeech:
    @pytest.mark.asyncio
    async def test_the_one_out_of_range_is_dropped_the_one_near_speaks_and_it_still_acts(self, ranged):
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=100.0, Hulda=5000.0)
        news("Lydia")
        news("Hulda")
        llm = IdleLLM({"Lydia": reply("Lydia", "A bear!"),
                       "Hulda": reply("Hulda", "Mind the glasses!", actions=[{"command": "LookAt", "target": "Bear"}])})
        await play(llm)
        said = {r.agent_id: (r.utterance, [a.command for a in r.actions]) for f in sink.frames for r in f.responses}
        assert said["Lydia"][0] == "A bear!"
        assert said["Hulda"] == (None, ["LookAt"])                         # words dropped, the deed delivered

    @pytest.mark.asyncio
    async def test_chatter_to_nobody_is_dropped_even_with_another_npc_beside_it(self, ranged):
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=5100.0)        # together, far from the player
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "Quiet night, this.")}))
        assert sent(sink) == []

    @pytest.mark.asyncio
    async def test_without_a_poll_it_is_as_before(self, ranged):
        sink = scene(["Lydia"])
        assert routes._accumulator.scene is None
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear!")}))
        assert sent(sink) == [("Lydia", "A bear!")]

    @pytest.mark.asyncio
    async def test_the_limit_can_be_switched_off(self):
        sink = scene(["Lydia"])
        routes._accumulator.scene = poll(Lydia=5000.0)
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "A bear!")}))
        assert sent(sink) == [("Lydia", "A bear!")]


class TestTheHeartbeat:
    @pytest.mark.asyncio
    async def test_it_goes_to_one_who_can_be_heard(self, ranged):
        scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=100.0)
        _silent_for(61)
        llm = IdleLLM()
        await play(llm)
        assert llm.calls == ["Hulda"]

    @pytest.mark.asyncio
    async def test_with_nobody_in_range_there_is_no_turn_and_no_spinning(self, ranged):
        scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=4000.0)
        _silent_for(500)
        llm = IdleLLM()
        assert await play(llm) is False and llm.calls == []
        assert routes._last_heartbeat is not None                          # counted as given: not asked again at once


class TestAPlayersRound:
    @pytest.mark.asyncio
    async def test_those_out_of_range_are_not_picked(self, seeded, ranged):
        near = {"Belethor": 100.0, "Lydia": 900.0}
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Hello everyone!", ["Lydia", "Belethor"], near), emit=Frames())
        assert [a for _, a in llm.calls] == ["Belethor"]

    @pytest.mark.asyncio
    async def test_the_one_addressed_answers_from_anywhere(self, seeded, ranged):
        near = {"Belethor": 100.0, "Lydia": 900.0}
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Lydia, a word!", ["Lydia", "Belethor"], near), emit=Frames())
        assert [a for _, a in llm.calls][0] == "Lydia"

    @pytest.mark.asyncio
    async def test_a_line_to_the_room_with_nobody_near_is_still_answered_once(self, seeded, ranged):
        far = {"Belethor": 1000.0, "Lydia": 900.0}
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Hello everyone!", ["Lydia", "Belethor"], far), emit=Frames())
        assert len(llm.calls) >= 1

    @pytest.mark.asyncio
    async def test_a_name_heard_slightly_wrong_picks_the_nearby_npc(self, seeded):
        near = {"Belethor": 100.0, "Lydia": 100.0}
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Belethar, a word please!", ["Lydia", "Belethor"], near), emit=Frames())
        assert [a for _, a in llm.calls][0] == "Belethor"


class TestNoTurnsForNewsNobodyWouldHear:
    """2026-12-25 (the Whiterun session): 96 of 119 idle calls were arrivals, departures and overheard lines of NPCs out of the player's range,
    and every line was dropped after the model had been asked. Chatter now earns no turn out of range; danger still does."""

    @pytest.mark.asyncio
    async def test_chatter_for_one_out_of_range_costs_no_model_call_and_is_dropped(self, ranged):
        scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=100.0)
        news("Lydia", "Belethor has come near.", "arrived", "Belethor")
        llm = IdleLLM()
        assert await play(llm) is False and llm.calls == []
        assert not routes._wake_board.has("Lydia")                         # not kept to fire stale when she walks up

    @pytest.mark.asyncio
    async def test_the_one_in_range_with_the_same_news_does_fire(self, ranged):
        scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=100.0)
        news("Lydia", "Belethor has come near.", "arrived", "Belethor")
        news("Hulda", "Belethor has come near.", "arrived", "Belethor")
        llm = IdleLLM()
        await play(llm)
        assert llm.calls == ["Hulda"]

    @pytest.mark.asyncio
    async def test_danger_still_earns_a_turn_out_of_range_to_act_but_not_to_be_heard(self, ranged):
        sink = scene(["Lydia"])
        routes._accumulator.scene = poll(Lydia=5000.0)
        news("Lydia")                                                       # a hostile_seen
        llm = IdleLLM({"Lydia": reply("Lydia", "A bear!", actions=[{"command": "LookAt", "target": "Bear"}])})
        await play(llm)
        [resp] = [r for f in sink.frames for r in f.responses]
        assert llm.calls == ["Lydia"] and resp.utterance is None and resp.actions[0].command == "LookAt"

    @pytest.mark.asyncio
    async def test_chatter_and_danger_together_keep_only_the_danger(self, ranged):
        scene(["Lydia"])
        routes._accumulator.scene = poll(Lydia=5000.0)
        news("Lydia", "Belethor has come near.", "arrived", "Belethor")
        news("Lydia")
        llm = IdleLLM()
        await play(llm)
        shown = [w["what"] for w in prompt_payload(llm.prompts["Lydia"])["agents"][0]["wake"]]
        assert shown == ["A hostile Bear is in range, not known to be attacking."]

    @pytest.mark.asyncio
    async def test_without_the_limit_nothing_is_discarded(self):
        scene(["Lydia"])
        routes._accumulator.scene = poll(Lydia=5000.0)
        news("Lydia", "Belethor has come near.", "arrived", "Belethor")
        llm = IdleLLM()
        await play(llm)
        assert llm.calls == ["Lydia"]

    def test_the_board_drops_only_news_of_other_kinds_and_keeps_silent_reasons(self):
        from progeny.src.wakes import WakeBoard
        board = WakeBoard()
        board.post("Lydia", "arrived", "Belethor", "Belethor has come near.")
        board.post("Lydia", "hostile_seen", "Bear", "A hostile Bear.")
        board.post("Lydia", "player_spoke", "Ken", "", silent=True)
        assert board.discard_news_except("Lydia", {"hostile_seen"}) == 1
        assert sorted(w.kind for w in board.pending("Lydia")) == ["hostile_seen", "player_spoke"]
        assert board.discard_news_except("Lydia", {"hostile_seen"}) == 0
        assert board.discard_news_except("Nobody", {"x"}) == 0


class TestNpcsTalkingToEachOtherWithoutThePlayer:
    """Ken, 2026-12-25: NPCs may talk without him when they are actually communicating, not muttering; "go and tell Hilde" must work.
    Of the 39 lines dropped on 12-25, one was said to an NPC (Frodnar to Faendal), 25 to the player from afar, 13 to nobody."""

    @pytest.mark.asyncio
    async def test_a_line_said_to_an_npc_in_earshot_is_delivered_though_the_player_is_far(self, ranged):
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=5100.0)
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "Hulda, did you hear that?")}))
        assert sent(sink) == [("Lydia", "Hulda, did you hear that?")]

    @pytest.mark.asyncio
    async def test_a_talk_target_counts_as_much_as_a_name(self, ranged):
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=5100.0)
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "Did you hear that?", actions=[{"command": "Talk", "target": "Hulda"}])}))
        assert sent(sink) == [("Lydia", "Did you hear that?")]

    @pytest.mark.asyncio
    async def test_said_to_one_too_far_from_the_speaker_to_hear_is_dropped(self, ranged):
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=9000.0)        # 4000 units apart: out of earshot of each other
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "Hulda, did you hear that?")}))
        assert sent(sink) == []

    @pytest.mark.asyncio
    async def test_the_one_spoken_to_gets_its_turn_though_the_player_is_far_and_may_answer(self, ranged):
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=5100.0)
        routes._wake_board.post("Hulda", "spoken_to", "Lydia", 'Lydia said to you: "Hulda, did you hear that?"')
        llm = IdleLLM({"Hulda": reply("Hulda", "Aye, I heard it.")})        # an answer that names nobody
        await play(llm)
        assert llm.calls == ["Hulda"] and sent(sink) == [("Hulda", "Aye, I heard it.")]

    @pytest.mark.asyncio
    async def test_but_an_answer_to_one_too_far_away_is_not_a_conversation(self, ranged):
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=1000.0, Hulda=9000.0)
        routes._wake_board.post("Hulda", "spoken_to", "Lydia", 'Lydia said to you: "Hulda, did you hear that?"')
        await play(IdleLLM({"Hulda": reply("Hulda", "Aye, I heard it.")}))
        assert sent(sink) == []

    @pytest.mark.asyncio
    async def test_a_line_to_the_player_from_afar_is_still_dropped(self, ranged):
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=5100.0)
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "Mind your step, Ken.")}))
        assert sent(sink) == []


class TestErrands:
    def _dist(self, table):
        return lambda a, b: table.get((a, b), table.get((b, a)))

    def test_the_one_named_in_the_task_coming_within_earshot_wakes_the_runner_once(self):
        watcher = wakes.ErrandWatcher()
        tasks = {"Lydia": "Tell Hulda the ale is ready"}
        far, near = self._dist({("Lydia", "Hulda"): 900.0}), self._dist({("Lydia", "Hulda"): 300.0})
        assert watcher.observe(tasks, ["Lydia", "Hulda"], far, 600.0) == []
        [posting] = watcher.observe(tasks, ["Lydia", "Hulda"], near, 600.0)
        assert (posting.agent_id, posting.kind, posting.subject) == ("Lydia", "errand_target_near", "Hulda")
        assert posting.text == "Hulda is now within earshot of you; you can tell them now. Your task: Tell Hulda the ale is ready."
        assert watcher.observe(tasks, ["Lydia", "Hulda"], near, 600.0) == []              # a standing condition is not news again
        watcher.observe(tasks, ["Lydia", "Hulda"], far, 600.0)
        assert len(watcher.observe(tasks, ["Lydia", "Hulda"], near, 600.0)) == 1          # apart and together again

    def test_only_the_one_the_task_names_and_only_with_a_known_distance(self):
        watcher = wakes.ErrandWatcher()
        close = self._dist({("Lydia", "Hulda"): 100.0, ("Lydia", "Mikael"): 100.0})
        assert [p.subject for p in watcher.observe({"Lydia": "Tell hulda hello"}, ["Lydia", "Hulda", "Mikael"], close, 600.0)] == ["Hulda"]
        assert wakes.ErrandWatcher().observe({"Lydia": "Tell Hulda hello"}, ["Lydia", "Hulda"], lambda a, b: None, 600.0) == []

    def test_no_task_no_wake_and_a_first_name_is_enough(self):
        close = self._dist({("Lydia", "Wuleen-Meeus"): 100.0})
        assert wakes.ErrandWatcher().observe({"Lydia": ""}, ["Lydia", "Wuleen-Meeus"], close, 600.0) == []
        assert len(wakes.ErrandWatcher().observe({"Lydia": "Find Wuleen"}, ["Lydia", "Wuleen-Meeus"], close, 600.0)) == 1

    @pytest.mark.asyncio
    async def test_through_the_pipeline_an_errand_is_delivered_far_from_the_player(self, ranged):
        from shared.schemas import TickPackage
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=9000.0)
        routes._accumulator._get_or_create_buffer("Lydia").active_task = "Tell Hulda the ale is ready"
        await routes._post_wakes(TickPackage(events=[], active_npc_ids=["Lydia", "Hulda"]))
        assert not routes._wake_board.has("Lydia")                          # Hulda is far from her: nothing yet
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=5200.0)        # she has walked up to her
        await routes._post_wakes(TickPackage(events=[], active_npc_ids=["Lydia", "Hulda"]))
        assert [w.kind for w in routes._wake_board.pending("Lydia")] == ["errand_target_near"]
        llm = IdleLLM({"Lydia": reply("Lydia", "Hulda, the ale is ready.")})
        await play(llm)
        assert llm.calls == ["Lydia"] and sent(sink) == [("Lydia", "Hulda, the ale is ready.")]
        assert [w.kind for w in routes._wake_board.pending("Hulda")] == ["spoken_to"]    # and Hulda is owed an answer
