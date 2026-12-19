"""
Memory retrieval — dual-vector search with λ(t) blending.

Implements the multi-axis retrieval described in the living doc:
  1. Emotional resonance (mood-congruent, via 15d semagram similarity)
  2. Semantic similarity (text content, via 384d all-MiniLM)
  3. Role referents (payload filter: who was involved?)
  4. Recency (exponential game-time decay)
  5. Sensory anchors (-log frequency weighting for rare features)

λ(t) controls the emotional–residual retrieval balance:
  λ → 1 = emotion-first (episodes, narratives, grudges)
  λ → 0 = residual-first (domain knowledge, combat tactics)

See living doc §Multi-Axis Retrieval and §Buffer-Sequenced Retrieval.
"""
from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from qdrant_client.models import FieldCondition, Filter, MatchValue

from shared.constants import (
    COLLECTION_LORE,
    COLLECTION_NPC_MEMORIES,
)

from .memory_payload import point_text, point_time
from .qdrant_client import get_points_by_ids, search_vector

logger = logging.getLogger(__name__)

# Retrieval tuning defaults
DEFAULT_BROAD_LIMIT = 30       # Candidates in initial broad pass
DEFAULT_FINAL_LIMIT = 8        # Final anchors after re-ranking
DEFAULT_RECENCY_HALFLIFE = 50.0  # Game-time units for 50% decay


@dataclass
class RetrievalResult:
    """A single retrieved memory with scoring breakdown."""
    point_id: str
    content: str
    tier: str
    score: float
    emotional_score: float = 0.0
    semantic_score: float = 0.0
    recency_score: float = 0.0
    anchor_boost: float = 0.0
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryBundle:
    """
    Assembled memory context for one agent's prompt block.

    Maps to the canonical JSON schema:
      state_history.recent[]        <- RAW points around anchors
      state_history.summaries[]     <- MOD arc summaries
      state_history.expandable_refs[] <- point IDs for on-demand expansion
    """
    agent_id: str
    recent: list[dict[str, Any]] = field(default_factory=list)
    summaries: list[dict[str, Any]] = field(default_factory=list)
    expandable_refs: list[str] = field(default_factory=list)
    lore_hits: list[dict[str, Any]] = field(default_factory=list)


class MemoryRetriever:
    """
    Retrieves memories from Qdrant using multi-axis scoring.

    The retrieval pipeline:
      1. Broad resonance pass — dual-vector search with λ(t) blending
      2. Referent filtering — boost memories involving scene participants
      3. Re-rank — apply recency decay + sensory anchor boost
      4. Top anchors selected
      5. Arc expansion — find parent arc summaries, get time bounds
      6. Wrapper block retrieval — pull RAW points in arc windows
    """

    # ------------------------------------------------------------------
    # Main retrieval pipeline
    # ------------------------------------------------------------------

    async def retrieve_for_agent(
        self,
        agent_id: str,
        semantic_query: list[float],
        emotional_query: list[float],
        lambda_t: float,
        current_game_ts: float,
        referents: Optional[list[str]] = None,
        broad_limit: int = DEFAULT_BROAD_LIMIT,
        final_limit: int = DEFAULT_FINAL_LIMIT,
        recency_halflife: float = DEFAULT_RECENCY_HALFLIFE,
    ) -> MemoryBundle:
        """
        Full retrieval pipeline for one agent.

        Args:
            agent_id: NPC identifier.
            semantic_query: 384d embedding of current context.
            emotional_query: 15d semagram of current emotional state.
            lambda_t: Emotional–residual balance [0, 1].
            current_game_ts: Current game timestamp for recency scoring.
            referents: NPCs in the current scene (for referent boosting).
            broad_limit: Candidates in initial pass.
            final_limit: Final anchor count.
            recency_halflife: Game-time units for 50% recency decay.

        Returns:
            MemoryBundle ready for prompt assembly.
        """
        anchors = await self.resonate(
            agent_id, semantic_query, emotional_query, lambda_t, current_game_ts,
            referents=referents, broad_limit=broad_limit, final_limit=final_limit,
            recency_halflife=recency_halflife,
        )

        # Step 6: Expand anchors to arc context
        bundle = await self._expand_to_bundle(agent_id, anchors)

        logger.debug(
            "Retrieved %d anchors for %s (λ=%.2f, %d recent, %d summaries)",
            len(anchors), agent_id, lambda_t,
            len(bundle.recent), len(bundle.summaries),
        )
        return bundle

    async def resonate(
        self,
        agent_id: str,
        semantic_query: list[float],
        emotional_query: list[float],
        lambda_t: float,
        current_game_ts: float,
        referents: Optional[list[str]] = None,
        broad_limit: int = DEFAULT_BROAD_LIMIT,
        final_limit: int = DEFAULT_FINAL_LIMIT,
        recency_halflife: float = DEFAULT_RECENCY_HALFLIFE,
    ) -> list[RetrievalResult]:
        """Steps 1 to 5 of retrieval: the scored anchors, best first, with their score breakdown (semantic and emotional
        similarity, recency, referent boost) and no arc expansion. This is what the recall shadow detector reads
        (progeny/src/recall_shadow.py); `retrieve_for_agent` expands the same anchors into a bundle."""
        # Step 1: Broad dual-vector search
        agent_filter = Filter(
            must=[FieldCondition(key="agent_id", match=MatchValue(value=agent_id))]
        )

        # The two searches are independent, so they run at once: measured against Falcon's Qdrant (2026-12-18)
        # a sequential pair is two round trips, a concurrent pair costs about one.
        emotional_hits, semantic_hits = await asyncio.gather(
            search_vector(
                collection=COLLECTION_NPC_MEMORIES,
                vector_name="emotional",
                query=emotional_query,
                limit=broad_limit,
                query_filter=agent_filter,
            ),
            search_vector(
                collection=COLLECTION_NPC_MEMORIES,
                vector_name="semantic",
                query=semantic_query,
                limit=broad_limit,
                query_filter=agent_filter,
            ),
        )

        # Step 2: Merge and score with λ(t) blending
        candidates = self._merge_and_score(
            emotional_hits, semantic_hits, lambda_t
        )

        # Step 3: Apply recency decay
        self._apply_recency_decay(candidates, current_game_ts, recency_halflife)

        # Step 4: Apply referent boosting
        if referents:
            self._apply_referent_boost(candidates, referents)

        # Step 5: Sort and take top anchors
        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates[:final_limit]

    # ------------------------------------------------------------------
    # Lore retrieval (semantic only, no emotional axis)
    # ------------------------------------------------------------------

    async def retrieve_lore(
        self,
        semantic_query: list[float],
        limit: int = 3,
        score_threshold: float = 0.3,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant lore entries by semantic similarity."""
        return await search_vector(
            collection=COLLECTION_LORE,
            vector_name="semantic",
            query=semantic_query,
            limit=limit,
            score_threshold=score_threshold,
        )

    # ------------------------------------------------------------------
    # Internal scoring pipeline
    # ------------------------------------------------------------------

    def _merge_and_score(
        self,
        emotional_hits: list[dict[str, Any]],
        semantic_hits: list[dict[str, Any]],
        lambda_t: float,
    ) -> list[RetrievalResult]:
        """
        Merge emotional and semantic search results with λ(t) blending.

        similarity = λ(t) · emotional_sim + (1 - λ(t)) · semantic_sim

        Deduplicates by point ID, keeping the blended score.
        """
        scores: dict[str, RetrievalResult] = {}

        # Emotional hits
        for hit in emotional_hits:
            pid = hit["id"]
            payload = hit.get("payload", {})
            scores[pid] = RetrievalResult(
                point_id=pid,
                content=point_text(payload),
                tier=payload.get("tier", "RAW"),
                score=lambda_t * hit["score"],
                emotional_score=hit["score"],
                payload=payload,
            )

        # Semantic hits — merge or create
        complement = 1.0 - lambda_t
        for hit in semantic_hits:
            pid = hit["id"]
            payload = hit.get("payload", {})
            if pid in scores:
                scores[pid].semantic_score = hit["score"]
                scores[pid].score += complement * hit["score"]
            else:
                scores[pid] = RetrievalResult(
                    point_id=pid,
                    content=point_text(payload),
                    tier=payload.get("tier", "RAW"),
                    score=complement * hit["score"],
                    semantic_score=hit["score"],
                    payload=payload,
                )

        return list(scores.values())

    def _apply_recency_decay(
        self,
        candidates: list[RetrievalResult],
        current_ts: float,
        halflife: float,
    ) -> None:
        """
        Apply exponential recency decay to candidate scores.

        decay = 0.5 ^ (age / halflife)
        Final score = blended_score * (0.7 + 0.3 * decay)

        The 0.7 floor ensures old but strongly resonant memories
        can still surface — recency is a tiebreaker, not a gate.
        """
        if halflife <= 0:
            return
        ln2_over_halflife = math.log(2) / halflife
        for c in candidates:
            game_ts = point_time(c.payload)
            age = max(current_ts - game_ts, 0)
            decay = math.exp(-ln2_over_halflife * age)
            c.recency_score = decay
            c.score *= (0.7 + 0.3 * decay)

    def _apply_referent_boost(
        self,
        candidates: list[RetrievalResult],
        scene_referents: list[str],
    ) -> None:
        """
        Boost memories involving NPCs present in the current scene.

        A 20% score boost per matching referent, capped at 60%.
        """
        scene_set = frozenset(r.lower() for r in scene_referents)
        for c in candidates:
            memory_referents = c.payload.get("referents", [])
            memory_set = frozenset(r.lower() for r in memory_referents)
            overlap = len(scene_set & memory_set)
            if overlap > 0:
                boost = min(overlap * 0.2, 0.6)
                c.anchor_boost = boost
                c.score *= (1.0 + boost)

    # ------------------------------------------------------------------
    # Arc expansion
    # ------------------------------------------------------------------

    async def _expand_to_bundle(
        self,
        agent_id: str,
        anchors: list[RetrievalResult],
    ) -> MemoryBundle:
        """
        Expand anchor points into a full memory bundle.

        For each anchor:
          - RECON reconsolidated summary → preferred: add the reframed gist to
            summaries[] and route its source RAW ids into expandable_refs[]
            (lazy — fetched only on deep recall).
          - MOD arc summary → add to summaries[] and pull its RAW points into
            recent[], unless a surfaced RECON already supersedes them.
          - RAW point → include directly in recent[], unless a RECON covers it.
          - MAX essence → include as expandable_ref.

        Reconsolidation preference: a RECON summary supersedes its source RAW
        (and any MOD fully covered by it), so recall surfaces the latest
        reinterpretation while keeping the original RAW one hop away.
        """
        bundle = MemoryBundle(agent_id=agent_id)
        seen_raw_ids: set[str] = set()

        # RAW ids covered by a surfaced RECON — collected first so suppression
        # is independent of anchor order.
        recon_covered: set[str] = set()
        for anchor in anchors:
            if anchor.tier == "RECON":
                recon_covered.update(anchor.payload.get("raw_point_ids", []))

        for anchor in anchors:
            tier = anchor.tier

            if tier == "RECON":
                # Prefer the reinterpreted gist; keep the source RAW lazy.
                bundle.summaries.append({
                    "text": anchor.content,
                    "tier": "RECON",
                    "arc_id": anchor.point_id,
                    "score": anchor.score,
                })
                for rid in anchor.payload.get("raw_point_ids", []):
                    if rid not in bundle.expandable_refs:
                        bundle.expandable_refs.append(rid)

            elif tier == "MOD":
                # Arc summary — add to summaries and expand raw points.
                raw_ids = anchor.payload.get("raw_point_ids", [])
                # A MOD fully superseded by a RECON is dropped (no double-surfacing).
                if raw_ids and all(rid in recon_covered for rid in raw_ids):
                    continue
                bundle.summaries.append({
                    "text": anchor.content,
                    "tier": "MOD",
                    "arc_id": anchor.point_id,
                    "score": anchor.score,
                })
                # Retrieve the underlying RAW points (skip any a RECON covers).
                unseen = [
                    rid for rid in raw_ids
                    if rid not in seen_raw_ids and rid not in recon_covered
                ]
                if unseen:
                    raw_points = await get_points_by_ids(
                        COLLECTION_NPC_MEMORIES, unseen
                    )
                    for rp in raw_points:
                        seen_raw_ids.add(rp["id"])
                        bundle.recent.append({
                            "text": point_text(rp["payload"]),
                            "game_ts": point_time(rp["payload"]),
                            "event_type": rp["payload"].get("event_type", ""),
                        })

            elif tier == "RAW":
                # Suppress a RAW a RECON already covers (kept lazy via refs).
                if anchor.point_id in recon_covered:
                    continue
                if anchor.point_id not in seen_raw_ids:
                    seen_raw_ids.add(anchor.point_id)
                    bundle.recent.append({
                        "text": anchor.content,
                        "game_ts": point_time(anchor.payload),
                        "event_type": anchor.payload.get("event_type", ""),
                    })

            elif tier == "MAX":
                bundle.expandable_refs.append(anchor.point_id)

        # Sort recent by game_ts for chronological order
        bundle.recent.sort(key=lambda r: r.get("game_ts", 0))

        return bundle
