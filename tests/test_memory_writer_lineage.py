"""MemoryWriter stamps every memory-bearing point with its lineage (opt-in)."""
from __future__ import annotations

import pytest
from qdrant_client import AsyncQdrantClient

import progeny.src.qdrant_client as client_mod
from progeny.src.lineage import Lineage
from progeny.src.memory_writer import MemoryWriter
from progeny.src.qdrant_client import ensure_collections, get_points_by_ids
from shared.constants import (
    COLLECTION_NPC_MEMORIES,
    COLLECTION_WORLD_EVENTS,
    EMOTIONAL_DIM,
    SEMANTIC_DIM,
)


@pytest.fixture
async def qdrant():
    mem = AsyncQdrantClient(location=":memory:")
    client_mod.configure(mem)
    await ensure_collections()
    yield mem
    client_mod.configure(None)


def _sem() -> list[float]:
    v = [0.1] * SEMANTIC_DIM
    mag = sum(x * x for x in v) ** 0.5
    return [x / mag for x in v]


def _emo() -> list[float]:
    v = [0.5] * EMOTIONAL_DIM
    mag = sum(x * x for x in v) ** 0.5
    return [x / mag for x in v]


async def _payload(collection: str, point_id: str) -> dict:
    return (await get_points_by_ids(collection, [point_id]))[0]["payload"]


LIN = {"playthrough_id": "pt-1", "chunk_id": "c4"}


@pytest.fixture
def writer():
    return MemoryWriter(lineage=Lineage("pt-1", "c4"))


class TestEveryMemoryWritePathIsStamped:
    async def test_raw_event(self, qdrant, writer):
        pid = await writer.write_raw_event(
            agent_id="Lydia", content="x", semantic_vector=_sem(),
            emotional_vector=_emo(), game_ts=1.0, event_type="info")
        p = await _payload(COLLECTION_NPC_MEMORIES, pid)
        assert {k: p[k] for k in LIN} == LIN

    async def test_raw_batch(self, qdrant, writer):
        ids = await writer.write_raw_batch([
            {"agent_id": "Lydia", "content": "a", "semantic_vector": _sem(),
             "emotional_vector": _emo(), "game_ts": 1.0, "event_type": "info"},
            {"agent_id": "Lydia", "content": "b", "semantic_vector": _sem(),
             "emotional_vector": _emo(), "game_ts": 2.0, "event_type": "info"},
        ])
        for pid in ids:
            p = await _payload(COLLECTION_NPC_MEMORIES, pid)
            assert {k: p[k] for k in LIN} == LIN

    async def test_arc_summary(self, qdrant, writer):
        pid = await writer.write_arc_summary(
            agent_id="Lydia", summary_text="arc", semantic_vector=_sem(),
            emotional_vector=_emo(), arc_start_ts=1.0, arc_end_ts=2.0,
            raw_point_ids=[], game_ts=2.0)
        p = await _payload(COLLECTION_NPC_MEMORIES, pid)
        assert {k: p[k] for k in LIN} == LIN

    async def test_compressed_essence(self, qdrant, writer):
        pid = await writer.write_compressed_essence(
            agent_id="Lydia", essence_text="e", semantic_vector=_sem(),
            emotional_vector=_emo(), source_arc_ids=[], game_ts=3.0)
        p = await _payload(COLLECTION_NPC_MEMORIES, pid)
        assert {k: p[k] for k in LIN} == LIN

    async def test_reconsolidated_summary(self, qdrant, writer):
        pid = await writer.write_reconsolidated_summary(
            agent_id="Lydia", gist_text="gist", semantic_vector=_sem(),
            emotional_vector=_emo(), raw_point_ids=[], session_ts=4.0)
        p = await _payload(COLLECTION_NPC_MEMORIES, pid)
        assert {k: p[k] for k in LIN} == LIN

    async def test_world_event(self, qdrant, writer):
        pid = await writer.write_world_event(
            event_type="weather", content="rain", semantic_vector=_sem(),
            emotional_vector=_emo(), game_ts=5.0)
        p = await _payload(COLLECTION_WORLD_EVENTS, pid)
        assert {k: p[k] for k in LIN} == LIN


class TestLineageIsOptIn:
    async def test_writer_without_lineage_adds_no_lineage_fields(self, qdrant):
        """A writer used outside Skyrim (e.g. Quantum) must not gain these fields."""
        pid = await MemoryWriter().write_raw_event(
            agent_id="Lydia", content="x", semantic_vector=_sem(),
            emotional_vector=_emo(), game_ts=1.0, event_type="info")
        p = await _payload(COLLECTION_NPC_MEMORIES, pid)
        assert "playthrough_id" not in p and "chunk_id" not in p

    async def test_explicit_extra_payload_wins_over_the_stamp(self, qdrant, writer):
        pid = await writer.write_raw_event(
            agent_id="Lydia", content="x", semantic_vector=_sem(),
            emotional_vector=_emo(), game_ts=1.0, event_type="info",
            extra_payload={"chunk_id": "forced"})
        p = await _payload(COLLECTION_NPC_MEMORIES, pid)
        assert p["chunk_id"] == "forced"
        assert p["playthrough_id"] == "pt-1"

    async def test_stamp_follows_the_active_lineage(self, qdrant):
        lin = Lineage("pt-1", "c1")
        w = MemoryWriter(lineage=lin)
        first = await w.write_raw_event(
            agent_id="Lydia", content="a", semantic_vector=_sem(),
            emotional_vector=_emo(), game_ts=1.0, event_type="info")
        lin.activate("pt-1", "c2")  # a save sealed c1
        second = await w.write_raw_event(
            agent_id="Lydia", content="b", semantic_vector=_sem(),
            emotional_vector=_emo(), game_ts=2.0, event_type="info")
        assert (await _payload(COLLECTION_NPC_MEMORIES, first))["chunk_id"] == "c1"
        assert (await _payload(COLLECTION_NPC_MEMORIES, second))["chunk_id"] == "c2"
