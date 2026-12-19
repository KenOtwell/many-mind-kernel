"""A memory point reads the same whichever writer produced it (found 2026-12-18).

`MemoryWriter` stores `content` and `game_ts`; the enrichment wrapper (`qdrant_wrapper.ingest`, which the RAW pass,
NPC utterances and the player-line memories use) stores `text` and `session_ts`. Retrieval read only the first pair,
so wrapper-written points came back with an empty text and no time.
"""
from __future__ import annotations

import asyncio

import pytest

from progeny.src.lineage import Lineage
from progeny.src.memory_payload import point_text, point_time
from progeny.src.memory_retrieval import MemoryRetriever

WRAPPER = {"agent_id": "Lydia", "tier": "RAW", "text": "Ken said to Lydia: any news?", "event_type": "player_speech",
           "session_ts": 5.0, "wall_ts": 1.0}
WRITER = {"agent_id": "Lydia", "tier": "RAW", "content": "Ken said to Lydia: any news?", "event_type": "player_speech",
          "game_ts": 5.0}


class TestThePayloadReaders:
    def test_text_from_either_writer(self):
        assert point_text(WRAPPER) == point_text(WRITER) == "Ken said to Lydia: any news?"

    def test_content_wins_when_both_are_present(self):
        assert point_text({"content": "a", "text": "b"}) == "a"

    def test_no_text_is_empty_not_an_error(self):
        assert point_text({}) == "" and point_text(None) == ""

    def test_time_from_either_writer(self):
        assert point_time(WRAPPER) == point_time(WRITER) == 5.0

    def test_game_ts_wins_and_a_real_zero_is_kept(self):
        assert point_time({"game_ts": 7.0, "session_ts": 5.0}) == 7.0
        assert point_time({"game_ts": 0.0, "session_ts": 5.0}) == 0.0  # zero is a time, not a missing one

    def test_no_time_is_zero(self):
        assert point_time({}) == 0.0 and point_time(None) == 0.0 and point_time({"game_ts": "garbage"}) == 0.0

    def test_the_stamp_the_routes_add_does_not_change_the_text(self):
        stamped = {**WRAPPER, **Lineage().memory_stamp(5.0)}
        assert point_text(stamped) == "Ken said to Lydia: any news?" and point_time(stamped) == 5.0


class TestRetrievalShowsBoth:
    @staticmethod
    def _bundle(payload: dict, now: float = 5.0):
        retriever = MemoryRetriever()
        hit = {"id": "p1", "score": 0.9, "payload": payload}
        candidates = retriever._merge_and_score([hit], [hit], 0.5)
        retriever._apply_recency_decay(candidates, now, 50.0)
        return candidates, asyncio.run(retriever._expand_to_bundle("Lydia", candidates))

    @pytest.mark.parametrize("payload", [WRAPPER, WRITER], ids=["wrapper", "memory_writer"])
    def test_the_prompt_gets_the_text_and_the_time(self, payload):
        candidates, bundle = self._bundle(payload)
        assert candidates[0].content == "Ken said to Lydia: any news?"
        assert bundle.recent == [{"text": "Ken said to Lydia: any news?", "game_ts": 5.0,
                                  "event_type": "player_speech"}]

    def test_recency_uses_the_wrappers_time_too(self):
        """A just-written wrapper point must not be scored as ancient because its time was not read."""
        fresh, _ = self._bundle({**WRAPPER}, now=5.0)
        stale, _ = self._bundle({**WRAPPER}, now=5000.0)
        assert fresh[0].recency_score > stale[0].recency_score
        assert fresh[0].recency_score == pytest.approx(1.0)
