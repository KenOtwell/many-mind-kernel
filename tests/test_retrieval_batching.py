"""Memory retrieval is batched (2026-12-18). Measured against Falcon's Qdrant with 5 NPCs: one after another 446 ms,
all at once 91 ms; an NPC's own two searches one after another 89 ms, at once 46 ms (whole round: 446 -> 53 ms).

  - an NPC's emotional and semantic searches run at once;
  - every present NPC is retrieved at once, not one after another, and one NPC's failure costs only that NPC;
  - retrieved memories are MERGED into what the tick already queued (recognition, valence), not written over it.
"""
from __future__ import annotations

import asyncio

import pytest

from progeny.api import routes
from progeny.src import memory_retrieval
from progeny.src.memory_retrieval import MemoryBundle, MemoryRetriever
from tests.fixtures.factories import make_turn_package
from tests.test_round_abort import Watched, _patched
from tests.test_round_delivery import Frames, _state  # noqa: F401  (_state is an autouse fixture)


class TestAnNpcsTwoSearches:
    @pytest.mark.asyncio
    async def test_they_run_at_once(self, monkeypatch):
        active = peak = 0

        async def search(**kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return []

        monkeypatch.setattr(memory_retrieval, "search_vector", search)
        await MemoryRetriever().retrieve_for_agent(
            agent_id="Lydia", semantic_query=[0.0] * 384, emotional_query=[0.0] * 15, lambda_t=0.5,
            current_game_ts=0.0)
        assert peak == 2


class TestTheRoundRetrievesEveryoneAtOnce:
    @staticmethod
    def _fake(active_counter: dict, fail: str | None = None):
        async def retrieve(**kwargs):
            active_counter["now"] += 1
            active_counter["peak"] = max(active_counter["peak"], active_counter["now"])
            active_counter["asked"].append(kwargs["agent_id"])
            await asyncio.sleep(0.02)
            active_counter["now"] -= 1
            if kwargs["agent_id"] == fail:
                raise RuntimeError("qdrant hiccup")
            return MemoryBundle(agent_id=kwargs["agent_id"], summaries=[{"text": f"about {kwargs['agent_id']}"}])
        return retrieve

    @pytest.mark.asyncio
    async def test_all_present_npcs_are_retrieved_concurrently_not_just_the_ones_that_fire(self, monkeypatch):
        counter = {"now": 0, "peak": 0, "asked": []}
        monkeypatch.setattr(routes._memory_retriever, "retrieve_for_agent", self._fake(counter))
        ids = ["Lydia", "Belethor", "Ysolda", "Heimskr", "Hulda"]  # a round fires only three of them
        with _patched(Watched()):
            await routes.ingest_tick(make_turn_package("Hello everyone!", ids), emit=Frames())
        assert sorted(counter["asked"]) == sorted(ids)
        assert counter["peak"] == len(ids)  # all in flight together
        assert sorted(routes._reminding_queue) == sorted(ids)  # every bundle is queued for the next round

    @pytest.mark.asyncio
    async def test_one_npcs_failure_costs_only_that_npc(self, monkeypatch):
        counter = {"now": 0, "peak": 0, "asked": []}
        monkeypatch.setattr(routes._memory_retriever, "retrieve_for_agent", self._fake(counter, fail="Belethor"))
        ids = ["Lydia", "Belethor", "Ysolda"]
        llm = Watched()
        with _patched(llm):
            await routes.ingest_tick(make_turn_package("Hello everyone!", ids), emit=Frames())
        assert sorted(routes._reminding_queue) == ["Lydia", "Ysolda"]
        assert sorted(a for _, a in llm.calls) == sorted(ids)  # and the round itself went ahead


class TestMergeNotOverwrite:
    def test_a_bundle_is_added_to_what_the_tick_already_queued(self):
        queue = {"Lydia": MemoryBundle(agent_id="Lydia", summaries=[{"text": "recognised Hulda"}])}
        routes._queue_bundle(queue, "Lydia", MemoryBundle(
            agent_id="Lydia", recent=[{"text": "Ken asked"}], summaries=[{"text": "arc"}], expandable_refs=["p1"]))
        merged = queue["Lydia"]
        assert [s["text"] for s in merged.summaries] == ["recognised Hulda", "arc"]
        assert merged.recent == [{"text": "Ken asked"}] and merged.expandable_refs == ["p1"]

    def test_with_nothing_queued_it_is_simply_stored(self):
        queue: dict = {}
        bundle = MemoryBundle(agent_id="Lydia", summaries=[{"text": "arc"}])
        routes._queue_bundle(queue, "Lydia", bundle)
        assert queue["Lydia"] is bundle
