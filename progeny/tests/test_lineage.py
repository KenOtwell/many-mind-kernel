"""Lineage: the active (playthrough, chunk) identity stamped on memory points."""
from __future__ import annotations

import pytest

from progeny.src.lineage import Lineage
from shared.constants import (
    DEFAULT_CHUNK_ID,
    LEGACY_PLAYTHROUGH_ID,
    PAYLOAD_CHUNK_ID,
    PAYLOAD_PLAYTHROUGH_ID,
)


def test_defaults_to_the_unidentified_legacy_label():
    lin = Lineage()
    assert lin.playthrough_id == LEGACY_PLAYTHROUGH_ID == "legacy"
    assert lin.chunk_id == DEFAULT_CHUNK_ID == "c0"


def test_payload_uses_the_indexed_field_names():
    assert Lineage("pt-1", "c7").payload() == {
        PAYLOAD_PLAYTHROUGH_ID: "pt-1",
        PAYLOAD_CHUNK_ID: "c7",
    }
    assert (PAYLOAD_PLAYTHROUGH_ID, PAYLOAD_CHUNK_ID) == ("playthrough_id", "chunk_id")


def test_memory_stamp_carries_the_game_clock_and_lineage():
    stamp = Lineage("pt-1", "c7").memory_stamp(54321.0)
    assert stamp == {"game_ts": 54321.0, "playthrough_id": "pt-1", "chunk_id": "c7"}


def test_activate_switches_identity():
    lin = Lineage()
    lin.activate("pt-2", "c3")
    assert lin.payload() == {"playthrough_id": "pt-2", "chunk_id": "c3"}


@pytest.mark.parametrize("pt, chunk", [("", "c1"), ("pt", ""), ("  ", "c1"), ("pt", "\t"),
                                       (None, "c1"), ("pt", None), (5, "c1")])
def test_activate_rejects_blank_or_non_string_ids(pt, chunk):
    lin = Lineage("keep", "me")
    with pytest.raises(ValueError):
        lin.activate(pt, chunk)
    # A rejected activation must not half-apply.
    assert lin.payload() == {"playthrough_id": "keep", "chunk_id": "me"}


def test_reset_returns_to_default():
    lin = Lineage("pt-9", "c9")
    lin.reset()
    assert lin == Lineage()
