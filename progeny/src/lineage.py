"""Lineage — which playthrough and save-tree chunk a memory point belongs to.

Every memory point carries two small keyword fields:

* ``playthrough_id`` — one per New Game (the tenant key; all of a playthrough's
  memory shares it).
* ``chunk_id`` — one per stretch of play between saves. Points are written into
  the currently open chunk and never rewritten; a leaf's visible memory is the
  union of the chunks on its ancestry path (see the branching design).

Until the game side reports real identities, everything is stamped
``("legacy", "c0")``: "no playthrough identity known". That is also the label to
give the points that were written before lineage tracking existed.

``Lineage`` is only the holder for the *active* identity. It does not decide
when a new playthrough or chunk begins; whatever reports session/save events
calls :meth:`activate`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shared.constants import (
    DEFAULT_CHUNK_ID,
    LEGACY_PLAYTHROUGH_ID,
    PAYLOAD_CHUNK_ID,
    PAYLOAD_PLAYTHROUGH_ID,
)


@dataclass
class Lineage:
    """The active (playthrough, chunk) identity that writes are stamped with."""

    playthrough_id: str = LEGACY_PLAYTHROUGH_ID
    chunk_id: str = DEFAULT_CHUNK_ID

    def payload(self) -> dict[str, str]:
        """Payload fields identifying where a new point belongs."""
        return {
            PAYLOAD_PLAYTHROUGH_ID: self.playthrough_id,
            PAYLOAD_CHUNK_ID: self.chunk_id,
        }

    def memory_stamp(self, game_ts: float) -> dict[str, Any]:
        """Extra payload for a memory point: its game-clock time plus lineage.

        ``game_ts`` is written explicitly because the key retrieval reads
        (``payload["game_ts"]``) is not guaranteed to be the one the embedding
        wrapper writes: mindcore's IRAD ``ingest`` stores the clock as
        ``session_ts`` only.
        """
        return {"game_ts": game_ts, **self.payload()}

    def activate(self, playthrough_id: str, chunk_id: str) -> None:
        """Switch the active identity (new game, load, or a save sealing a chunk)."""
        for name, value in (("playthrough_id", playthrough_id), ("chunk_id", chunk_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        self.playthrough_id = playthrough_id
        self.chunk_id = chunk_id

    def reset(self) -> None:
        """Back to the unidentified default."""
        self.playthrough_id = LEGACY_PLAYTHROUGH_ID
        self.chunk_id = DEFAULT_CHUNK_ID
