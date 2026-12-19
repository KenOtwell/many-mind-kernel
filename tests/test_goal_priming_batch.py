"""Goal priming's Qdrant searches are batched, and "out of range" counts as far (2026-12-19).

  - an NPC's emotional and semantic goal searches run at once;
  - every NPC's resonance probe runs at once, then what they change is applied one NPC at a time; one NPC's failure
    costs only that NPC;
  - an NPC the game does not list in `infonpc` is out of range, so it counts as far away (the round policy then ranks
    it below the NPCs the player is actually near).

Measured on Falcon's Qdrant: the seeded goal catalogue is a handful of goals, so these searches are bound by round trips
and the saving is small (9.2 -> 7.7 ms for 5 NPCs, on an empty collection). It is not the win retrieval was.
"""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from mindcore.goal import prime_from_hits
from progeny.api import routes
from progeny.src import goal_priming, round_policy
from progeny.src.event_accumulator import EventAccumulator
from progeny.src.goal_lifecycle import LifecycleStore
from progeny.src.goal_pool import GoalPool, build_seed_goals
from shared.schemas import TickPackage, TypedEvent
from tests.fixtures.factories import make_inputtext_event
from tests.test_round_abort import Watched, _patched
from tests.test_round_delivery import Frames, _state  # noqa: F401  (_state is an autouse fixture)


def _infonpc(*beings: tuple[str, bool]) -> TypedEvent:
    return TypedEvent(event_type="infonpc", local_ts="t", game_ts=1.0, raw_data="(beings in range)",
                      parsed_data={"beings": [{"name": n, "far_away": far, "status": []} for n, far in beings]})


class TestAnNpcsTwoGoalSearches:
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

        monkeypatch.setattr(goal_priming, "search_vector", search)
        await goal_priming.prime_goals("Lydia", [0.0] * 384, [0.0] * 15)
        assert peak == 2


class TestEveryNpcIsProbedAtOnce:
    @staticmethod
    def _pool(owners: list[str]) -> GoalPool:
        pool = GoalPool()
        for owner in owners:
            for node in build_seed_goals(owner=owner):
                pool.register(node)
        return pool

    @pytest.mark.asyncio
    async def test_the_probes_overlap_and_one_failure_costs_only_that_npc(self, monkeypatch):
        owners = ["Lydia", "Belethor", "Ysolda"]
        monkeypatch.setattr(routes, "_goal_pool", self._pool(owners))
        monkeypatch.setattr(routes, "_lifecycle", LifecycleStore())
        state = {"now": 0, "peak": 0, "asked": []}

        async def probe(agent_id, semantic_query, emotional_query, lambda_t=0.5, **kw):
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            state["asked"].append(agent_id)
            await asyncio.sleep(0.02)
            state["now"] -= 1
            if agent_id == "Belethor":
                raise RuntimeError("qdrant hiccup")
            return prime_from_hits(agent_id=agent_id, emotional_hits=[], semantic_hits=[], lambda_t=lambda_t)

        monkeypatch.setattr(routes.goal_priming, "prime_goals", probe)
        # Called directly, nothing has loaded the embedding models yet; the probe only needs a vector to pass on.
        monkeypatch.setattr(routes.shared_embedding, "is_loaded", lambda: True)
        monkeypatch.setattr(routes.shared_emotional, "is_loaded", lambda: True)
        monkeypatch.setattr(routes.shared_embedding, "embed_one", lambda text: np.zeros(384))
        acc = EventAccumulator()
        ctx = acc.ingest(TickPackage(events=[make_inputtext_event("A bear is coming!")], active_npc_ids=owners))
        results = await routes._prime_goals_for_turn(ctx)
        assert sorted(state["asked"]) == sorted(owners)
        assert state["peak"] == len(owners)          # all in flight together
        assert sorted(results) == ["Lydia", "Ysolda"]  # Belethor's failure cost only Belethor


class TestOutOfRangeIsFar:
    def test_a_registered_npc_the_list_does_not_mention_is_far_away(self):
        acc = EventAccumulator()
        assert acc.is_far_away("Lydia") is None  # no list yet: unknown
        acc.ingest(TickPackage(events=[_infonpc(("Lydia", False), ("Ysolda", True))],
                               active_npc_ids=["Lydia", "Belethor", "Ysolda"]))
        assert acc.is_far_away("Lydia") is False    # listed, near
        assert acc.is_far_away("Ysolda") is True    # listed, marked far
        assert acc.is_far_away("Belethor") is True  # registered but not listed: out of range

    @pytest.mark.asyncio
    async def test_the_round_prefers_the_npc_the_player_is_actually_near(self, monkeypatch):
        """With room for one, the listed NPC fires and the unlisted one (first in the roster) waits."""
        monkeypatch.setattr(round_policy, "ROUND_SIZE", 1)
        llm = Watched()
        ids = ["Lydia", "Belethor"]
        with _patched(llm):
            await routes.ingest_tick(
                TickPackage(events=[_infonpc(("Belethor", False)), make_inputtext_event("Hello everyone!")],
                            active_npc_ids=ids), emit=Frames())
        assert [a for _, a in llm.calls] == ["Belethor"]
