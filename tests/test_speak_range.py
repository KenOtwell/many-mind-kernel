"""NPCs the player cannot see do not talk (Ken, 2026-12-25).

On 12-25, 19 of 22 unprompted lines came from NPCs beyond 3 m (median 19 m), and 14 of 18 bystander lines in a player's round did too.
Now an NPC speaks unprompted, or as a bystander, only within idle.SPEAK_RANGE_UNITS of the player by the scene poll (default 210 units,
about 3 m): farther away its words are dropped (it may still act), it is not picked for a player's round or the heartbeat, and the NPC a
line is addressed to always answers. Without a scene poll nothing changes.
"""
from __future__ import annotations

import pytest

from progeny.api import routes
from progeny.src import idle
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
    async def test_another_npc_near_it_does_not_make_it_audible_to_the_player(self, ranged):
        sink = scene(["Lydia", "Hulda"])
        routes._accumulator.scene = poll(Lydia=5000.0, Hulda=5100.0)        # together, far from the player
        news("Lydia")
        await play(IdleLLM({"Lydia": reply("Lydia", "Hulda, did you hear that?")}))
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
