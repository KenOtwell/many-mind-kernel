"""Payload indexes for the lineage-aware memory collections.

The local in-memory Qdrant accepts create_payload_index but does not record the
schema, so creation is verified by spying on the calls, and the "what is
missing" logic is verified against a fake that reports a schema.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PayloadSchemaType

import progeny.src.qdrant_client as client_mod
from progeny.src.qdrant_client import (
    PAYLOAD_INDEXES,
    ensure_collections,
    ensure_payload_indexes,
    missing_payload_indexes,
)
from shared.constants import (
    COLLECTION_LORE,
    COLLECTION_NPC_MEMORIES,
    COLLECTION_WORLD_EVENTS,
)


def _fake_client(indexed: dict | None = None, create_side_effect=None):
    return SimpleNamespace(
        get_collection=AsyncMock(return_value=SimpleNamespace(payload_schema=indexed or {})),
        create_payload_index=AsyncMock(side_effect=create_side_effect),
    )


def _fields(collection: str) -> list[str]:
    return [f for f, _ in PAYLOAD_INDEXES[collection]]


class TestIndexSpecs:
    def test_memory_collections_are_indexed_for_lineage(self):
        for coll in (COLLECTION_NPC_MEMORIES, COLLECTION_WORLD_EVENTS):
            assert "playthrough_id" in _fields(coll)
            assert "chunk_id" in _fields(coll)
        assert "agent_id" in _fields(COLLECTION_NPC_MEMORIES)

    def test_lineage_fields_are_plain_keyword_indexes(self):
        """Plain, not tenant-style: per-tenant HNSW (m=0, payload_m) is deferred
        until the save partitioning design settles."""
        for coll in (COLLECTION_NPC_MEMORIES, COLLECTION_WORLD_EVENTS):
            schemas = dict(PAYLOAD_INDEXES[coll])
            assert schemas["playthrough_id"] == PayloadSchemaType.KEYWORD
            assert schemas["chunk_id"] == PayloadSchemaType.KEYWORD

    def test_chunk_and_agent_ids_are_plain_keyword_indexes(self):
        schemas = dict(PAYLOAD_INDEXES[COLLECTION_NPC_MEMORIES])
        assert schemas["chunk_id"] == PayloadSchemaType.KEYWORD
        assert schemas["agent_id"] == PayloadSchemaType.KEYWORD

    def test_lore_is_global_and_has_no_lineage_fields(self):
        """Seed data is shared by every playthrough: indexed, but not partitioned."""
        fields = _fields(COLLECTION_LORE)
        assert "playthrough_id" not in fields and "chunk_id" not in fields

    def test_public_table_is_the_one_ensure_collections_uses(self):
        assert PAYLOAD_INDEXES is client_mod._PAYLOAD_INDEXES


class TestMissingIndexes:
    async def test_reports_unindexed_fields(self):
        client = _fake_client(indexed={"agent_id": object()})
        missing = await missing_payload_indexes(COLLECTION_NPC_MEMORIES, client)
        assert missing == [f for f in _fields(COLLECTION_NPC_MEMORIES) if f != "agent_id"]
        assert "playthrough_id" in missing and "chunk_id" in missing

    async def test_nothing_missing_when_all_present(self):
        client = _fake_client(indexed={f: object() for f in _fields(COLLECTION_NPC_MEMORIES)})
        assert await missing_payload_indexes(COLLECTION_NPC_MEMORIES, client) == []

    async def test_collection_without_a_spec_is_not_queried(self):
        client = _fake_client()
        assert await missing_payload_indexes("not_a_skyrim_collection", client) == []
        client.get_collection.assert_not_called()

    async def test_is_read_only(self):
        client = _fake_client()
        await missing_payload_indexes(COLLECTION_NPC_MEMORIES, client)
        client.create_payload_index.assert_not_called()


class TestEnsurePayloadIndexes:
    async def test_creates_only_the_missing_ones(self):
        client = _fake_client(indexed={"agent_id": object()})
        created = await ensure_payload_indexes(COLLECTION_NPC_MEMORIES, client)
        expected = [f for f in _fields(COLLECTION_NPC_MEMORIES) if f != "agent_id"]
        assert created == expected
        made = [c.kwargs["field_name"] for c in client.create_payload_index.await_args_list]
        assert made == expected
        assert all(c.kwargs["collection_name"] == COLLECTION_NPC_MEMORIES
                   for c in client.create_payload_index.await_args_list)

    async def test_noop_when_everything_is_indexed(self):
        client = _fake_client(indexed={f: object() for f in _fields(COLLECTION_NPC_MEMORIES)})
        assert await ensure_payload_indexes(COLLECTION_NPC_MEMORIES, client) == []
        client.create_payload_index.assert_not_called()

    async def test_one_failure_does_not_stop_the_rest(self):
        calls = {"n": 0}

        async def flaky(**kwargs):
            calls["n"] += 1
            if kwargs["field_name"] == "playthrough_id":
                raise RuntimeError("boom")

        client = _fake_client(create_side_effect=flaky)
        created = await ensure_payload_indexes(COLLECTION_NPC_MEMORIES, client)
        fields = _fields(COLLECTION_NPC_MEMORIES)
        assert "playthrough_id" not in created
        assert created == [f for f in fields if f != "playthrough_id"]
        assert calls["n"] == len(fields)  # every index was attempted

    async def test_unreadable_collection_returns_empty_instead_of_raising(self):
        client = SimpleNamespace(
            get_collection=AsyncMock(side_effect=RuntimeError("down")),
            create_payload_index=AsyncMock(),
        )
        assert await ensure_payload_indexes(COLLECTION_NPC_MEMORIES, client) == []
        client.create_payload_index.assert_not_called()


class TestEnsureCollections:
    async def test_new_collections_are_created_with_their_indexes(self):
        mem = AsyncQdrantClient(location=":memory:")
        client_mod.configure(mem)
        try:
            with patch.object(mem, "create_payload_index",
                              wraps=mem.create_payload_index) as spy:
                await ensure_collections()
            made = {(c.kwargs["collection_name"], c.kwargs["field_name"])
                    for c in spy.call_args_list}
            expected = {(coll, f) for coll in PAYLOAD_INDEXES for f in _fields(coll)}
            assert made == expected
        finally:
            client_mod.configure(None)

    async def test_existing_collections_are_never_modified(self):
        """The documented invariant: ensure_collections adds no indexes to a
        collection that already exists."""
        mem = AsyncQdrantClient(location=":memory:")
        client_mod.configure(mem)
        try:
            await ensure_collections()  # first run creates everything
            with patch.object(mem, "create_payload_index",
                              wraps=mem.create_payload_index) as spy:
                await ensure_collections()  # second run: all exist
            spy.assert_not_called()
        finally:
            client_mod.configure(None)
