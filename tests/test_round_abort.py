"""A round fires only a few NPCs, and the player speaking again aborts it (queue Phase 2, step B).

  - the addressee first, then the highest-priority NPCs, up to the round size; the rest wait, none is dropped;
  - an NPC that waits keeps the events it has not been shown (the narrative ledger), so its next turn sees them, once;
  - the player speaking aborts the round in flight: the model call is cancelled, nothing of it is recorded, a frame
    already sent stays sent, and a round that sent nothing still sends the one empty `final` frame;
  - a session reset makes everyone new to the policy again.
"""
from __future__ import annotations

import asyncio
import collections
from unittest.mock import patch

import pytest

from progeny.api import routes
from progeny.src import round_policy
from progeny.src.llm_client import GenerateResult
from shared.schemas import SceneNpc, ScenePlayer, SceneSnapshot, TickPackage, TypedEvent, TurnResponse
from tests.fixtures.factories import make_inputtext_event, prompt_payload
# The harness of test_round_delivery.py: a scripted model, a frame sink, and the autouse state fixture.
from tests.test_round_delivery import Frames, Scripted, _reply, _state  # noqa: F401  (_state is a fixture)

LINE = "Aye, my Thane."


class Watched(Scripted):
    """A scripted model with a gate per NPC, a record of which generations were cancelled, and every prompt."""

    def __init__(self, replies=None, gates=None, stubborn: bool = False) -> None:
        super().__init__(replies)
        self.gates: dict[str, asyncio.Event] = gates or {}
        self.started: dict[str, asyncio.Event] = collections.defaultdict(asyncio.Event)
        self.cancelled: list[str] = []
        self.history: list[tuple[str, str, list]] = []   # (player's words, agent, messages), in asking order
        self.stubborn = stubborn  # swallows the cancellation and answers anyway: a result that arrives late

    async def __call__(self, messages, **kwargs):
        data = prompt_payload(messages)
        agent = data["agents"][0]["agent_id"]
        self.calls.append((data["player_input"]["text"], agent))
        self.history.append((data["player_input"]["text"], agent, messages))
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.started[agent].set()
        try:
            gate = self.gates.get(agent)
            if gate is not None:
                try:
                    await gate.wait()
                except asyncio.CancelledError:
                    self.cancelled.append(agent)
                    if not self.stubborn:
                        raise
            return GenerateResult(content=self.replies.get(agent) or _reply(agent))
        finally:
            self.active -= 1

    def recent_events(self, agent: str, nth: int = -1) -> list[str]:
        """The `recent_events` in the prompt this agent was given (the last one by default)."""
        prompts = [m for _, a, m in self.history if a == agent]
        return prompt_payload(prompts[nth])["agents"][0].get("recent_events", [])

    def omitted(self, agent: str, nth: int = -1) -> int:
        """How many older events that prompt said it did not show."""
        prompts = [m for _, a, m in self.history if a == agent]
        return prompt_payload(prompts[nth])["agents"][0].get("earlier_events_not_shown", 0)


def _patched(llm: Watched):
    async def generate(messages, **kwargs):
        return await llm(messages, **kwargs)
    return patch("progeny.src.llm_client.generate", side_effect=generate)


def _scene(distances: dict[str, float] | None) -> SceneSnapshot | None:
    if not distances:
        return None
    return SceneSnapshot(player=ScenePlayer(x=0, y=0, z=0),
                         npcs=[SceneNpc(name=n, x=d, y=0, z=0, distance=d) for n, d in distances.items()])


def _turn(text: str, ids, distances: dict[str, float] | None = None) -> TickPackage:
    return TickPackage(events=[make_inputtext_event(text)], active_npc_ids=list(ids),
                       scene=_scene(distances), tick_interval_ms=2000)


def _hurt(agent: str, text: str) -> TypedEvent:
    """A narrative game event that only one NPC perceives (an item it gave away): the ledger caches it for that NPC."""
    return TypedEvent(event_type="itemtransfer", local_ts="t", game_ts=1.0, raw_data=text,
                      parsed_data={"source": agent, "dest": "Player", "item_name": "gold", "count": 1})


def _asked(llm: Watched) -> list[str]:
    return [agent for _, agent in llm.calls]


IDS = ["Lydia", "Belethor", "Ysolda", "Heimskr", "Hulda"]
NEAR_TO_FAR = {"Lydia": 100.0, "Belethor": 200.0, "Heimskr": 300.0, "Hulda": 900.0, "Ysolda": 2800.0}


class TestTheRoundHasASize:
    @pytest.mark.asyncio
    async def test_the_addressee_and_the_nearest_two_fire(self):
        llm, sink = Watched(), Frames()
        with _patched(llm):
            await routes.ingest_tick(_turn("Hulda, what is the news?", IDS, NEAR_TO_FAR), emit=sink)
        assert _asked(llm) == ["Hulda", "Lydia", "Belethor"]
        assert sink.agents() == [["Hulda"], ["Lydia"], ["Belethor"]]

    @pytest.mark.asyncio
    async def test_with_nobody_addressed_the_three_nearest_fire(self):
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Hello everyone!", IDS, NEAR_TO_FAR), emit=Frames())
        assert _asked(llm) == ["Lydia", "Belethor", "Heimskr"]

    @pytest.mark.asyncio
    async def test_the_size_can_be_changed(self, monkeypatch):
        monkeypatch.setattr(round_policy, "ROUND_SIZE", 2)
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Hulda, what is the news?", IDS, NEAR_TO_FAR), emit=Frames())
        assert _asked(llm) == ["Hulda", "Lydia"]

    @pytest.mark.asyncio
    async def test_a_size_of_zero_lets_everyone_fire(self, monkeypatch):
        monkeypatch.setattr(round_policy, "ROUND_SIZE", 0)
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Hulda, what is the news?", IDS, NEAR_TO_FAR), emit=Frames())
        assert _asked(llm) == ["Hulda", "Lydia", "Belethor", "Heimskr", "Ysolda"]

    @pytest.mark.asyncio
    async def test_nobody_is_dropped_the_ones_left_out_fire_when_they_have_waited(self, monkeypatch):
        """Round after round the near NPCs win, but a silent one's priority rises until it is chosen."""
        clock = [1000.0]
        monkeypatch.setattr(routes, "_fire_log", round_policy.FireLog(clock=lambda: clock[0]))
        for npc in IDS:
            routes._fire_log.mark(npc)
        seen_ysolda = None
        llm = Watched()
        with _patched(llm):
            for round_no in range(1, 60):
                clock[0] += 30.0
                await routes.ingest_tick(_turn("Hello everyone!", IDS, NEAR_TO_FAR), emit=Frames())
                if "Ysolda" in _asked(llm):
                    seen_ysolda = round_no
                    break
        assert seen_ysolda is not None, "the farthest NPC never got a turn"
        assert seen_ysolda > 1  # and the nearest ones went first

    @pytest.mark.asyncio
    async def test_an_npc_that_fires_is_marked_and_one_that_waits_is_not(self):
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Hello everyone!", IDS, NEAR_TO_FAR), emit=Frames())
        log = routes._fire_log
        assert log.staleness("Lydia") < 0.05 and log.staleness("Ysolda") == round_policy.NEVER_FIRED_STALENESS


class TestWhatAWaitingNpcHasNotBeenShown:
    @pytest.mark.asyncio
    async def test_it_sees_the_event_once_when_it_finally_fires(self):
        scene = NEAR_TO_FAR
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(TickPackage(events=[_hurt("Ysolda", "Ysolda took a hit.")],
                                                 active_npc_ids=IDS, scene=_scene(scene)))
            await routes.ingest_tick(_turn("Hello everyone!", IDS, scene), emit=Frames())  # Ysolda waits
            assert "Ysolda" not in _asked(llm)
            await routes.ingest_tick(_turn("Ysolda, what happened?", IDS, scene), emit=Frames())
            assert "Ysolda took a hit." in llm.recent_events("Ysolda")
            await routes.ingest_tick(_turn("Ysolda, and now?", IDS, scene), emit=Frames())
            assert "Ysolda took a hit." not in llm.recent_events("Ysolda")  # it was shown, so it is not carried on

    @pytest.mark.asyncio
    async def test_nothing_is_dropped_the_prompt_shows_the_newest_and_counts_the_rest(self):
        from progeny.src.prompt_formatter import RECENT_EVENTS_SHOWN
        shown = RECENT_EVENTS_SHOWN[0]
        llm = Watched()
        with _patched(llm):
            for n in range(shown + 15):
                await routes.ingest_tick(TickPackage(events=[_hurt("Ysolda", f"gave {n}")], active_npc_ids=IDS,
                                                     scene=_scene(NEAR_TO_FAR)))
            assert len(routes._accumulator.ledger.unseen("Ysolda")) == shown + 15  # all cached, none dropped
            await routes.ingest_tick(_turn("Ysolda, what happened?", IDS, NEAR_TO_FAR), emit=Frames())
            assert llm.recent_events("Ysolda") == [f"gave {n}" for n in range(15, shown + 15)]  # the newest, in order
            assert llm.omitted("Ysolda") == 15
            assert routes._accumulator.ledger.unseen("Ysolda") == []  # once it has been shown, it is seen

    @pytest.mark.asyncio
    async def test_state_events_are_never_cached(self):
        """Stats lines, registrations and the like just update state: they are not something that happened."""
        stats = TypedEvent(event_type="updatestats", local_ts="t", game_ts=1.0, raw_data="Ysolda@1@50@100",
                           parsed_data={"npc_name": "Ysolda"})
        with _patched(Watched()):
            await routes.ingest_tick(TickPackage(events=[stats], active_npc_ids=IDS))
        assert routes._accumulator.ledger.unseen("Ysolda") == []


class TestThePlayerSpeakingAbortsTheRound:
    @pytest.mark.asyncio
    async def test_the_generation_in_flight_is_cancelled(self):
        gate = asyncio.Event()
        llm = Watched(gates={"Lydia": gate})
        first_sink, second_sink = Frames(), Frames()
        with _patched(llm):
            first = asyncio.create_task(routes.ingest_tick(_turn("Lydia, first.", ["Lydia", "Belethor"]),
                                                           emit=first_sink))
            await asyncio.wait_for(llm.started["Lydia"].wait(), 2)
            second = asyncio.create_task(routes.ingest_tick(_turn("Belethor, second.", ["Lydia", "Belethor"]),
                                                            emit=second_sink))
            await asyncio.sleep(0.05)
            assert llm.cancelled == ["Lydia"]  # cancelled at once, not when the gate opens
            gate.set()
            await asyncio.wait_for(asyncio.gather(first, second), 5)
        # The aborted round asked nobody else; the new round is Belethor (addressed) and then Lydia.
        assert [(t, a) for t, a in llm.calls] == [("Lydia, first.", "Lydia"),
                                                  ("Belethor, second.", "Belethor"), ("Belethor, second.", "Lydia")]
        assert second_sink.agents() == [["Belethor"], ["Lydia"]]

    @pytest.mark.asyncio
    async def test_a_round_that_sent_nothing_still_releases_the_held_input(self):
        gate = asyncio.Event()
        llm = Watched(gates={"Lydia": gate})
        first_sink = Frames()
        with _patched(llm):
            first = asyncio.create_task(routes.ingest_tick(_turn("Lydia, first.", ["Lydia", "Belethor"]),
                                                           emit=first_sink))
            await asyncio.wait_for(llm.started["Lydia"].wait(), 2)
            second = asyncio.create_task(routes.ingest_tick(_turn("Lydia, again.", ["Lydia", "Belethor"]),
                                                            emit=Frames()))
            await asyncio.sleep(0.05)  # the abort has taken effect
            gate.set()
            result = await asyncio.wait_for(first, 5)
            await asyncio.wait_for(second, 5)
        assert len(first_sink.frames) == 1
        assert first_sink.frames[0].responses == [] and first_sink.frames[0].final is True
        assert isinstance(result, TurnResponse) and result.responses == [] and result.model_used == "none"

    @pytest.mark.asyncio
    async def test_a_frame_already_sent_stays_sent_and_nothing_follows_it(self):
        gate = asyncio.Event()
        llm = Watched(gates={"Belethor": gate})
        first_sink = Frames()
        with _patched(llm):
            first = asyncio.create_task(routes.ingest_tick(_turn("Lydia, first.", ["Lydia", "Belethor"]),
                                                           emit=first_sink))
            await asyncio.wait_for(llm.started["Belethor"].wait(), 2)  # Lydia is done, Belethor is generating
            second = asyncio.create_task(routes.ingest_tick(_turn("Lydia, again.", ["Lydia", "Belethor"]),
                                                            emit=Frames()))
            await asyncio.sleep(0.05)  # the abort has taken effect
            gate.set()
            await asyncio.wait_for(asyncio.gather(first, second), 5)
        assert first_sink.agents() == [["Lydia"]]  # no empty frame after the real one
        assert llm.cancelled == ["Belethor"]

    @pytest.mark.asyncio
    async def test_an_aborted_generation_records_nothing(self):
        gate = asyncio.Event()
        llm = Watched(gates={"Lydia": gate})
        with _patched(llm):
            first = asyncio.create_task(routes.ingest_tick(_turn("Lydia, first.", ["Lydia", "Belethor"]),
                                                           emit=Frames()))
            await asyncio.wait_for(llm.started["Lydia"].wait(), 2)
            assert routes._fire_log.staleness("Lydia") == round_policy.NEVER_FIRED_STALENESS
            second = asyncio.create_task(routes.ingest_tick(_turn("Belethor, hello.", ["Lydia", "Belethor"]),
                                                            emit=Frames()))
            await asyncio.sleep(0.05)
            # The cancelled call left no line (the second round's Belethor has already spoken, Lydia has not),
            # and did not count as a turn for her.
            assert [m["role"] for m in routes._accumulator._group_memory.verbatim] == ["Belethor"]
            assert routes._fire_log.staleness("Lydia") == round_policy.NEVER_FIRED_STALENESS
            gate.set()
            await asyncio.wait_for(asyncio.gather(first, second), 5)
        said = [m["role"] for m in routes._accumulator._group_memory.verbatim]
        assert said == ["Belethor", "Lydia"]  # only the second round's lines

    @pytest.mark.asyncio
    async def test_a_result_that_arrives_as_the_player_speaks_is_dropped(self):
        gate = asyncio.Event()
        llm = Watched(gates={"Lydia": gate}, stubborn=True)  # swallows the cancel and answers anyway
        sink = Frames()
        with _patched(llm):
            first = asyncio.create_task(routes.ingest_tick(_turn("Lydia, first.", ["Lydia"]), emit=sink))
            await asyncio.wait_for(llm.started["Lydia"].wait(), 2)
            second = asyncio.create_task(routes.ingest_tick(_turn("Lydia, second.", ["Lydia"]), emit=Frames()))
            await asyncio.sleep(0.05)
            gate.set()
            await asyncio.wait_for(asyncio.gather(first, second), 5)
        assert llm.cancelled == ["Lydia"]
        assert len(sink.frames) == 1 and sink.frames[0].responses == []  # the late answer was not delivered
        assert [m["content"] for m in routes._accumulator._group_memory.verbatim] == [LINE]  # only round two's

    @pytest.mark.asyncio
    async def test_the_npcs_the_aborted_round_never_reached_keep_their_events(self):
        gate = asyncio.Event()
        ids = ["Lydia", "Belethor", "Ysolda"]
        llm = Watched(gates={"Lydia": gate})
        with _patched(llm):
            await routes.ingest_tick(TickPackage(events=[_hurt("Belethor", "Belethor took a hit.")],
                                                 active_npc_ids=ids), emit=Frames())
            first = asyncio.create_task(routes.ingest_tick(_turn("Lydia, first.", ids), emit=Frames()))
            await asyncio.wait_for(llm.started["Lydia"].wait(), 2)
            second = asyncio.create_task(routes.ingest_tick(_turn("Lydia, again.", ids), emit=Frames()))
            await asyncio.sleep(0.05)
            gate.set()
            await asyncio.wait_for(asyncio.gather(first, second), 5)
        # Belethor was never asked in round one, and sees the event, once, in round two.
        assert llm.recent_events("Belethor").count("Belethor took a hit.") == 1
        assert [a for t, a, _ in llm.history if a == "Belethor"] == ["Belethor"]

    @pytest.mark.asyncio
    async def test_the_npc_whose_generation_was_cancelled_has_not_seen_its_events_either(self):
        gate = asyncio.Event()
        llm = Watched(gates={"Lydia": gate})
        ids = ["Lydia", "Belethor"]
        with _patched(llm):
            await routes.ingest_tick(TickPackage(events=[_hurt("Lydia", "Lydia gave a coin.")], active_npc_ids=ids))
            first = asyncio.create_task(routes.ingest_tick(_turn("Lydia, first.", ids), emit=Frames()))
            await asyncio.wait_for(llm.started["Lydia"].wait(), 2)
            assert "Lydia gave a coin." in llm.recent_events("Lydia")  # round one's prompt showed it...
            second = asyncio.create_task(routes.ingest_tick(_turn("Lydia, again.", ids), emit=Frames()))
            await asyncio.sleep(0.05)
            assert routes._accumulator.ledger.unseen("Lydia")  # ...but the answer never came, so it is still unseen
            gate.set()
            await asyncio.wait_for(asyncio.gather(first, second), 5)
        assert llm.recent_events("Lydia").count("Lydia gave a coin.") == 1  # shown again in round two, then seen
        assert routes._accumulator.ledger.unseen("Lydia") == []

    @pytest.mark.asyncio
    async def test_a_data_tick_never_aborts_a_round(self):
        gate = asyncio.Event()
        llm = Watched(gates={"Lydia": gate})
        sink = Frames()
        with _patched(llm):
            first = asyncio.create_task(routes.ingest_tick(_turn("Lydia, first.", ["Lydia", "Belethor"]), emit=sink))
            await asyncio.wait_for(llm.started["Lydia"].wait(), 2)
            await routes.ingest_tick(TickPackage(events=[_hurt("Belethor", "Belethor took a hit.")],
                                                 active_npc_ids=["Lydia", "Belethor"]))
            assert llm.cancelled == []
            gate.set()
            await asyncio.wait_for(first, 5)
        assert sink.agents() == [["Lydia"], ["Belethor"]]


class TestASessionReset:
    @pytest.mark.asyncio
    async def test_everyone_is_new_to_the_policy_again(self):
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(_turn("Lydia, hello.", ["Lydia"]), emit=Frames())
        assert routes._fire_log.staleness("Lydia") < 0.05
        await routes.ingest_tick(TickPackage(events=[TypedEvent(event_type="init", local_ts="t", game_ts=2.0,
                                                                raw_data="1.0")], active_npc_ids=["Lydia"]))
        assert routes._fire_log.staleness("Lydia") == round_policy.NEVER_FIRED_STALENESS


class TestCancellingAGenerationClosesTheConnection:
    """What makes an abort cheap: llama-server drops a request when its client goes away, and frees the slot.

    This checks our half with the real `llm_client.generate` and a local socket server (no model): cancelling
    the call closes the connection.
    """

    @pytest.mark.asyncio
    async def test_the_model_server_sees_the_client_go_away(self, monkeypatch):
        from progeny.src import llm_client
        got_request, closed = asyncio.Event(), asyncio.Event()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            seen = b""
            while b"\r\n\r\n" not in seen:
                seen += await reader.read(4096)
            got_request.set()
            while await reader.read(4096):  # the model is "generating": nothing is ever answered
                pass
            closed.set()  # EOF: the client hung up
            writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(llm_client, "_config", llm_client.LLMConfig(host="127.0.0.1", port=port))
        try:
            task = asyncio.create_task(llm_client.generate([{"role": "user", "content": "hello"}]))
            await asyncio.wait_for(got_request.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(closed.wait(), 5)  # and promptly
        finally:
            server.close()
            await server.wait_closed()
