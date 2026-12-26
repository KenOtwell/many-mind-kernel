"""
Progeny API routes.

POST /ingest  — the spine. Accepts TickPackage from Falcon, orchestrates
               the full cognitive pipeline, returns TurnResponse or AckResponse.
GET  /ws      — the same pipeline over the persistent Falcon link, one frame per NPC.
GET  /health  — liveness + LLM connectivity check.

One NPC at a time: the scheduler partitions the roster into dispatch groups (solo calls for Tier 0
agents, batch calls for lower tiers). A player's turn fires the groups one after another, the addressee's
first, and each result goes out the moment it is ready. Every group's prompt shares the same system
prompt + stable world-state prefix for KV cache reuse, and is built at fire time so the NPC fired second
sees what the first one just did. The pipeline lock is never held across an LLM call.
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field, replace as dc_replace
from typing import Any, Awaitable, Callable, Union
from uuid import UUID, uuid4

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from shared.schemas import (
    AckResponse,
    AgentResponse,
    LLMTimings,
    TickPackage,
    TurnResponse,
)
from shared.constants import COLLECTION_NPC_MEMORIES, EMOTIONAL_DIM
from mindcore import qdrant_wrapper
from progeny.src.event_accumulator import (
    AgentBuffer, EventAccumulator, TurnContext, _felt_vector, _inferior_speech_duplicates,
)
from progeny.src.line_ledger import LineLedger
from progeny.src.game_clock import GameClock
from progeny.src.lineage import Lineage
from progeny.src.agent_scheduler import AgentScheduler, DispatchGroup, NpcScheduleInfo
from progeny.src.fact_pool import FactPool
from progeny.src import prompt_formatter
from progeny.src import llm_client
from progeny.src.llm_client import GenerateResult, LLMError
from progeny.src import response_expander
from progeny.src import speech_stream
from progeny.src.memory_compressor import slide_window
from progeny.src import emotional_delta
from mindcore.harmonic_buffer import HarmonicState
from progeny.src.modulators import build_modulators
from progeny.src.memory_writer import MemoryWriter
from progeny.src.memory_retrieval import MemoryRetriever, MemoryBundle
from progeny.src.compression import ArcCompressor, SceneCompressor
from progeny.src import qdrant_client as progeny_qdrant
from mindcore.uncertainty import compute_certainty
from mindcore.event_log import get_event_log
from progeny.src import goal_priming
from progeny.src import goal_lifecycle
from progeny.src import identity_kernel
from progeny.src import affordances as affordances_mod
from progeny.src import conversation_partner
from progeny.src import event_kinds
from progeny.src import closing_line
from progeny.src import idle
from progeny.src import player_name
from progeny.src import recall_shadow
from progeny.src import round_policy
from progeny.src import wakes
from progeny.src.speech_floor import SESSION_RESET_TYPES, SpeechFloor
from progeny.src import acquaintance
from progeny.src import valence
from progeny.src import social_goals
from progeny.src import disclosure
from progeny.src import memory_reconsolidation
from progeny.src.goal_pool import GoalPool, GoalState, seed_goals
from mindcore.goal import DEFAULT_ACTIVATION_FLOOR
from progeny.src.goal_lifecycle import LifecycleStore
from mindcore import embedding as shared_embedding
from mindcore import emotional as shared_emotional
from shared.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Pipeline state — lives for the process lifetime.
# Phase 2: these move to a proper application state container.
# ---------------------------------------------------------------------------
_fact_pool = FactPool()
_accumulator = EventAccumulator(fact_pool=_fact_pool)
# Falcon's speech-floor reports (WebSocket frames `floor` and `settlement`): a passive store.
_speech_floor = SpeechFloor()
# The NPCs' own lines, remembered only as far as Falcon says they were spoken (progeny/src/line_ledger.py).
_own_lines = LineLedger()
# Before a turn's prompt is built, how long to wait for Falcon to settle the lines still pending. Falcon cuts
# lines off when the player speaks and reports it on its next 0.2 s poll, so the settlement can trail the tick
# that carries the player's words. A line still unsettled after this is treated as unknown (not remembered).
SETTLE_WAIT_SECONDS = float(os.environ.get("MMK_SETTLE_WAIT_SECONDS", "0.6"))
# Speech first (Ken, 2026-12-25): an NPC's reply is STREAMED and its line goes to Falcon the moment its words are complete, before its dials,
# actions and memories are written (progeny/src/speech_stream.py). 0 = the whole reply first, as before.
STREAM_SPEECH = os.environ.get("MMK_STREAM_SPEECH", "1").strip().lower() not in ("", "0", "false", "no", "off")
# What a line that was cut off ends with, in the speaker's history and the shared timeline.
CUT_OFF_MARK = "\u2014"
_scheduler = AgentScheduler()
_harmonic_state = HarmonicState()
# Active (playthrough, chunk) identity that memory writes are stamped with. Stays
# at the "legacy" default until the game side reports a playthrough.
_lineage = Lineage()
_memory_writer = MemoryWriter(lineage=_lineage)
_memory_retriever = MemoryRetriever()
_arc_compressor = ArcCompressor(writer=_memory_writer)
_scene_compressor = SceneCompressor()

# Game clock (CHIM gamets) of the most recent timed event on the wire. Every
# memory write is stamped from it and every retrieval measures age against it;
# wall time is never mixed in (wall_ts is recorded separately by the wrapper).
_game_clock = GameClock()

# Append-only event log (photographic memory). Session opened in the server
# lifespan; records are written off the hot path.
_event_log = get_event_log()
# Turn counter for checkpoint cadence (EVENT_LOG_CHECKPOINT_EVERY).
_turn_counter = 0

# Goal resonance pool — seeded at startup via initialize_goals().
_goal_pool = GoalPool()

# Per-(agent, goal) defeasible lifecycle state (Phase 2).
_lifecycle = LifecycleStore()

# Reminding queue
# Retrieval from tick N enters the prompt on tick N+1 (not N).
# This is the anti-recursion guard from the Living Doc: a memory that
# enters the prompt is immediately in the current context and excluded
# from future retrieval. Remindings can never trigger more retrieval
# in the same cycle because the output of retrieval is separated from
# the input of retrieval by exactly one tick.
_reminding_queue: dict[str, MemoryBundle] = {}

# Pipeline serialization lock: protects the mutable state (_accumulator, _harmonic_state, _scheduler, the
# line ledger). It is held to accumulate a tick, to prepare a round, to build an NPC's prompt and to apply
# its result, and NEVER across an LLM call: data ticks and Falcon's settlements are handled while the
# model generates.
_pipeline_lock = asyncio.Lock()
# Serializes player rounds, so two player lines cannot interleave their NPCs. Data ticks never take it.
_round_lock = asyncio.Lock()
# The round whose NPCs are being fired right now (None between rounds). A new player line aborts it.
_active_round: "_Round | None" = None
# When each NPC last fired: the staleness half of the round policy (progeny/src/round_policy.py).
_fire_log = round_policy.FireLog()
# Wake events (progeny/src/wakes.py): what has happened that an NPC may react to, pending until it fires, and the
# detector that finds the edges in the scene tick by tick. A wake makes an NPC eligible; the round policy still chooses.
_wake_board = wakes.WakeBoard()
# Which NPCs know the player is GONE (progeny/src/wakes.py PresenceBoard): a standing state set by `player_left`, cleared by `player_entered`,
# by hearing the player and by a session reset. An idle turn shows it as one sentence (fresh layer and closing line).
_presence = wakes.PresenceBoard()
# Identity lookups run every tick now (the wake detector needs to know who is named), so a lookup that fails is not
# tried again for this long.
IDENTITY_RETRY_SECONDS = 30.0
_identity_retry_after: dict[str, float] = {}
_wake_detector = wakes.WakeDetector(is_named=lambda name: _is_named(name))
_errands = wakes.ErrandWatcher()
# Who knows the player's name (progeny/src/player_name.py): nobody until the player says it where they can hear. An NPC that does not know it is
# shown "a stranger" instead; the board is kept in a file so a restart does not make old friends strangers.
_player_names = player_name.PlayerNameBoard(player_name.STATE_FILE)
# Idle rounds (progeny/src/idle.py): where an NPC's own line goes when nobody spoke (the WebSocket sets it while Falcon is
# connected: an `unsolicited` frame sink), the one worker that fires them, and how many times in a row idle NPCs have
# handed a line to a named listener with no player line and no new event between.
_idle_sink: Any = None
_idle_task: "asyncio.Task | None" = None
_idle_chain = 0
# Player rounds waiting for _round_lock: an idle round does not start in front of one.
_players_waiting = 0
# (speaker, listener) -> when this server woke the listener with the speaker's own line. The game's later report of the same
# line (`_speech` with a listener) is then not a second wake.
_recent_directed: dict[tuple[str, str], float] = {}
DIRECTED_DEDUPE_SECONDS = 90.0
# (speaker, the line's words) -> when this server generated it. Whatever the game reports back of a line already handled here
# (`_speech`) is not heard a second time by whoever is near.
_recent_spoken: dict[tuple[str, str], float] = {}
# The heartbeat clock (progeny/src/idle.py): when any NPC last spoke (monotonic; None until the first look, which starts the
# clock) and when the last heartbeat turn was given. Both are None at the start of a session.
_last_npc_speech: float | None = None
_last_heartbeat: float | None = None
# Recall wakes in SHADOW mode (progeny/src/recall_shadow.py): built on first use; the observation tasks in flight (one at a
# time: a tick that arrives while one runs is not looked at).
_recall_shadow: Any = None
_shadow_tasks: set = set()


# ---------------------------------------------------------------------------
# Scheduler helpers
# ---------------------------------------------------------------------------

def _build_schedule_info(turn_context: TurnContext) -> list[NpcScheduleInfo]:
    """Build NpcScheduleInfo list from current pipeline state.

    Extracts curvature from harmonic buffers and collaboration status
    from agent buffers. Position data from util_location_npc events
    will be added when NPC position tracking is wired in.
    """
    info_list = []
    for agent_id in turn_context.active_npc_ids:
        # Curvature from harmonic state
        delta = _harmonic_state.get_delta(agent_id)
        curvature = delta.curvature if delta else 0.0

        # Collaboration: has an active task or is a known collaborator
        buf = _accumulator._agent_buffers.get(agent_id)
        is_collaborating = bool(buf and buf.active_task)

        info_list.append(NpcScheduleInfo(
            agent_id=agent_id,
            position=None,  # TODO: wire from util_location_npc parsed data
            is_collaborating=is_collaborating,
            curvature=curvature,
        ))
    return info_list


# ---------------------------------------------------------------------------
# Goal resonance — priming, curiosity nudge, recalled-content surfacing
# ---------------------------------------------------------------------------

async def initialize_goals() -> None:
    """Seed the goal catalogue into Qdrant + the in-memory pool.

    Called once from the server lifespan after collections exist. Idempotent:
    deterministic goal IDs make re-seeding an in-place upsert. Safe to call when
    the embedding pipeline isn't loaded — it degrades to in-memory only.
    """
    try:
        count = await seed_goals(_goal_pool)
        social = await social_goals.seed_social_goals(_goal_pool)
        logger.info(
            "Goal pool initialized: %d goals (%d + %d social persisted to Qdrant)",
            len(_goal_pool), count, social,
        )
    except Exception:
        logger.exception("Goal seeding failed — continuing without goals")


def _scene_percept_text(turn_context: TurnContext) -> str:
    """Build a single percept string for this tick's scene.

    Concatenates recent world events and the player input — the shared,
    observable frame that goal attractors resonate against. Embedded once and
    reused across agents (the scene is shared; only the emotional query differs
    per agent).
    """
    parts: list[str] = []
    for event in turn_context.world_events[-10:]:
        if event.raw_data:
            parts.append(event.raw_data)
    if turn_context.player_input:
        parts.append(turn_context.player_input)
    return " ".join(parts).strip()


async def _prime_goals_for_turn(
    turn_context: TurnContext,
) -> dict[str, goal_priming.GoalPrimingResult]:
    """Resonance-prime goals for every active agent that carries them.

    Applies the curiosity nudge and standing motivational pull to the harmonic
    buffers immediately (before scheduling, so volatility can promote attention
    this same turn). Returns per-agent results so the caller can surface
    recalled goal content into this tick's prompt. No actions are emitted —
    priming only shifts affect and recall.
    """
    if not shared_embedding.is_loaded() or not shared_emotional.is_loaded():
        return {}
    if len(_goal_pool) == 0:
        return {}

    percept = _scene_percept_text(turn_context)
    if not percept:
        return {}

    # Embed the shared scene once — the percept is identical per agent, so
    # computing it per agent would be wasteful (compute-once).
    try:
        semantic_query = shared_embedding.embed_one(percept).tolist()
    except Exception:
        logger.exception("Goal priming: percept embedding failed")
        return {}

    view = goal_lifecycle.PerceptView.from_turn_context(turn_context)

    # 6d: surface each agent's co-present strangers so the get-acquainted goal's
    # acquainted() predicate and social activation can be evaluated this tick.
    present = set(turn_context.active_npc_ids)
    for aid in turn_context.active_npc_ids:
        strangers = social_goals.present_strangers(aid, present)
        if strangers:
            view.strangers[aid] = strangers
    social_id = social_goals.social_goal_id()

    # The resonance probes (two Qdrant searches each) are independent per NPC and read only that NPC's own state,
    # so they run all at once; what they CHANGE (nudges, lifecycle, dopamine) is then applied one NPC at a time in
    # the old order. Before this they ran one NPC after another, two searches at a time.
    probes = [aid for aid in turn_context.active_npc_ids if _goal_pool.by_owner(aid)]
    probe_args = {}
    for aid in probes:
        probe_delta = _harmonic_state.get_delta(aid)
        probe_args[aid] = (_harmonic_state.get_semagram(aid),
                           probe_delta.lambda_t if probe_delta is not None else 0.5)
    primed = dict(zip(probes, await asyncio.gather(
        *(goal_priming.prime_goals(aid, semantic_query, probe_args[aid][0], lambda_t=probe_args[aid][1])
          for aid in probes),
        return_exceptions=True)))

    results: dict[str, goal_priming.GoalPrimingResult] = {}
    for agent_id in turn_context.active_npc_ids:
        owned = _goal_pool.by_owner(agent_id)
        if not owned:
            continue

        delta = _harmonic_state.get_delta(agent_id)

        res = primed.get(agent_id)
        if res is None:
            continue
        if isinstance(res, BaseException):
            logger.error("Goal priming failed for %s: %s", agent_id, res)
            continue

        # Defeasible lifecycle: recompute predicates and transition per-agent
        # goal state (candidate/committed/satisfied/reverted) for this tick.
        activations = {a.goal_id: a.activation for a in res.activations}

        # 6d: the get-acquainted goal is driven by the social state, not by
        # semantic resonance alone — inject its activation from co-present
        # strangers, gated by valence (warmth promotes, wariness suppresses).
        agent_strangers = view.strangers.get(agent_id, set())
        if agent_strangers:
            social_act = social_goals.social_activation(agent_id, agent_strangers)
            activations[social_id] = max(activations.get(social_id, 0.0), social_act)

        transitions = goal_lifecycle.update_lifecycle(
            agent_id, owned, _lifecycle, activations, view,
        )

        # Prior-vs-individual affect gap toward any co-present person — an
        # expectation violation is a salience signal fed into dissonance (6d).
        gap = social_goals.affect_gap(agent_id, present)

        # Dissonance: unmet enablers + volatility + uncertainty + affect gap.
        dissonance = goal_lifecycle.compute_dissonance(
            agent_id, owned, _lifecycle, view,
            curvature=(delta.curvature if delta is not None else 0.0),
            snap=(delta.snap if delta is not None else 0.0),
            coherence=(delta.coherence if delta is not None else 1.0),
            certainty=_harmonic_state.get_certainty(agent_id),
            affect_gap=gap,
        )

        # Transient curiosity spike from the leading resonance this tick.
        if any(res.nudge):
            _nudge_now = time.monotonic()
            _harmonic_state.apply_nudge(agent_id, res.nudge, now=_nudge_now)
            _event_log.log_nudge(agent_id, res.nudge, now=_nudge_now)

        # Standing motivational pull from active (unsatisfied) goals, amplified
        # by dissonance — the unmet hunt tugs harder when enablers are missing.
        active = _lifecycle.active_nodes(agent_id, owned)
        if active:
            base = goal_priming.STANDING_PULL_GAIN * sum(n.base_weight for n in active)
            pull_mag = base * (1.0 + dissonance)
            pull = [v * pull_mag for v in goal_priming.curiosity_direction()]
            _pull_now = time.monotonic()
            _harmonic_state.apply_nudge(agent_id, pull, now=_pull_now)
            _event_log.log_nudge(agent_id, pull, now=_pull_now)

        # 6d: surface the get-acquainted goal as recalled content while it is
        # active (candidate/committed) — affect + recall, never an imperative.
        social_node = _goal_pool.get(social_id)
        if (
            social_node is not None
            and _lifecycle.state_of(agent_id, social_node)
            in (GoalState.CANDIDATE, GoalState.COMMITTED)
            and social_node.statement not in res.recall
        ):
            res.recall.append(social_node.statement)

        # Reinforce: reset dopamine priming clock for the goal that fired this tick.
        if res.top is not None and res.top.activation >= DEFAULT_ACTIVATION_FLOOR:
            _goal_pool.reinforce(res.top.goal_id)
        if res.top is not None or transitions:
            logger.info(
                "Goal priming: agent=%s top=%s act=%.3f dissonance=%.2f recall=%d transitions=%s",
                agent_id,
                res.top.name if res.top else "-",
                res.top.activation if res.top else 0.0,
                dissonance,
                len(res.recall),
                [f"{t.name}:{t.old.value}->{t.new.value}" for t in transitions] or "none",
            )
        results[agent_id] = res

    return results


# ---------------------------------------------------------------------------
# Two-pass emotional evaluation — LLM harmonics application
# ---------------------------------------------------------------------------

def _apply_llm_harmonics(
    responses: list[AgentResponse],
    certainty_map: dict[str, float] | None = None,
) -> None:
    """Apply LLM-proposed updated_harmonics as Pass 2 emotional correction.

    Pass 1 (mechanical): text → embed → 15d projection → EMA update.
        Captures the content's emotional signature (speaker intent).
    Pass 2 (this): LLM evaluates the agent's contextual reaction.
        The proposed base_vector is blended into the harmonic buffer,
        weighted by llm_harmonics_blend. This corrects for context the
        mechanical pipeline can't see (identity, history, stakes).

    Per-agent certainty modulation: the blend weight is scaled by the
    agent's certainty factor (from LLM token entropy). Uncertain model
    → lower effective blend → defer to mechanical pipeline. The model's
    own uncertainty about an NPC's situation prevents confabulated
    emotional corrections from poisoning the buffer.

    The blend ensures the mechanical pipeline provides the baseline
    (honest but dumb) and the LLM provides the contextual correction
    (smart but potentially confabulated). Neither alone is sufficient.
    """
    from mindcore.harmonic_buffer import _config as hb_config

    base_blend = hb_config.llm_harmonics_blend
    if base_blend <= 0.0:
        return  # LLM harmonics disabled

    applied = 0
    for resp in responses:
        if resp.updated_harmonics is None:
            continue

        proposed = resp.updated_harmonics.base_vector
        if len(proposed) != EMOTIONAL_DIM:
            continue

        # Per-agent blend: scale by certainty factor.
        # Uncertain model → lower blend → trust mechanical pipeline more.
        certainty = 1.0
        if certainty_map is not None:
            certainty = certainty_map.get(resp.agent_id, 1.0)
        blend = base_blend * certainty

        # Blend: weighted average of current state and LLM proposal.
        # new = (1 - blend) * current + blend * proposed
        # Then update the buffer with this blended target.
        current = _harmonic_state.get_semagram(resp.agent_id)
        blended = [
            (1.0 - blend) * c + blend * p
            for c, p in zip(current, proposed)
        ]

        # Apply as a regular buffer update — the EMA smoothing provides
        # additional damping, so a single LLM proposal can't jerk the
        # buffer violently even at blend=1.0. Logged as a delta (with its exact
        # decay time) so replay reproduces this Pass-2 correction.
        now = time.monotonic()
        result = _harmonic_state.update(resp.agent_id, blended, now=now)
        _event_log.log_delta(
            resp.agent_id, ["<llm-harmonics>"], blended, result, now=now)
        applied += 1

    if applied:
        logger.info(
            "Pass 2 emotional correction: %d agents updated via LLM harmonics (base_blend=%.2f)",
            applied, base_blend,
        )


# ---------------------------------------------------------------------------
# Recognition bootstrap — presence-change retrieval
# ---------------------------------------------------------------------------

async def _fire_recognition_retrieval(
    entered_npc_ids: list[str],
    all_active_npc_ids: list[str],
) -> None:
    """Fire referent-filtered retrieval when NPCs enter the scene.

    For each existing agent who was already present, retrieve memories
    involving each newcomer. Results go into _reminding_queue (one-tick
    delay) — the recognition surfaces on the next prompt, private to
    each agent. The newcomer's face triggers the recall; the agent's
    face may change (curvature spike) but the group context sees nothing.

    Lightweight: uses only the emotional axis (the agent's current state)
    with a referent filter. No semantic query needed — the face IS the
    query. Retrieval limit is small (3 memories per newcomer per agent).
    """
    global _reminding_queue

    if not shared_embedding.is_loaded() or not shared_emotional.is_loaded():
        return

    # Existing agents = everyone active EXCEPT the newcomers
    entered_set = set(entered_npc_ids)
    existing_agents = [npc for npc in all_active_npc_ids if npc not in entered_set]

    if not existing_agents:
        return

    recognition_count = 0
    stranger_count = 0
    for agent_id in existing_agents:
        emo_query = _harmonic_state.get_semagram(agent_id)
        # Dummy semantic query — recognition is emotion/referent driven.
        # Use the agent's own emotional state projected to 384d as a
        # semantic stand-in. In practice, the referent filter does the
        # heavy lifting; the semantic axis is secondary here.
        semantic_query = [0.0] * 384  # Neutral — referent filter dominates

        for newcomer_id in entered_npc_ids:
            try:
                bundle = await _memory_retriever.retrieve_for_agent(
                    agent_id=agent_id,
                    semantic_query=semantic_query,
                    emotional_query=emo_query,
                    lambda_t=0.8,  # Emotion-first — "this feels like that time..."
                    current_game_ts=_game_clock.now(),
                    referents=[newcomer_id],
                    broad_limit=10,
                    final_limit=3,  # Lightweight — just top recognition hits
                )
                recognized = bool(bundle.recent or bundle.summaries)
                if recognized:
                    # Merge into existing reminding queue entry for this agent
                    existing = _reminding_queue.get(agent_id)
                    if existing is None:
                        _reminding_queue[agent_id] = bundle
                    else:
                        existing.recent.extend(bundle.recent)
                        existing.summaries.extend(bundle.summaries)
                        existing.expandable_refs.extend(bundle.expandable_refs)
                    recognition_count += 1

                # Stranger detection (Phase 6b): no personal memory recalled
                # AND no FactPool belief/reputation-lore about the newcomer ->
                # this agent regards the newcomer as a stranger. Server-side
                # signal only (feeds 6c valence + 6d goal); never prompt-injected.
                if acquaintance.is_stranger(
                    _fact_pool, agent_id, newcomer_id, recognition_empty=not recognized,
                ):
                    if not acquaintance.is_known_stranger(agent_id, newcomer_id):
                        stranger_count += 1
                    acquaintance.record_stranger(agent_id, newcomer_id)
                else:
                    acquaintance.clear_stranger(agent_id, newcomer_id)
            except Exception as exc:
                logger.debug(
                    "Recognition retrieval failed for %s re: %s: %s",
                    agent_id, newcomer_id, exc,
                )

    if recognition_count:
        logger.info(
            "Recognition bootstrap: %d agents recalled memories of %d newcomers",
            recognition_count, len(entered_npc_ids),
        )
    if stranger_count:
        logger.info(
            "Stranger detection: %d new stranger pair(s) across %d newcomers",
            stranger_count, len(entered_npc_ids),
        )


# ---------------------------------------------------------------------------
# Valence-conditioned approach (Phase 6c)
# ---------------------------------------------------------------------------

# Approach-nudge tunables — a lean, not a shove (cf. goal_priming gains).
VALENCE_NUDGE_GAIN = 0.3       # base magnitude, scaled by |valence|·confidence·support
VALENCE_SUPPORT_CAP = 4        # supporting memories at which the support factor saturates
STRANGER_CURIOSITY = 0.1       # mild novelty curiosity toward a neutral unknown person
_VALENCE_EPS = 1e-6


def _wariness_direction() -> list[float]:
    """Guarded affect direction: raise fear, lower safety.

    The fear component is damped per-agent by the Confidence modulator, so a
    Brave/Foolhardy NPC barely registers it while a Cowardly one feels it
    sharply — personality shaping for free, no keyword controller.
    """
    d = [0.0] * EMOTIONAL_DIM
    d[0] = 1.0     # fear up
    d[7] = -1.0    # safety down
    return d


async def _condition_approach_by_valence(
    entered_npc_ids: list[str],
    all_active_npc_ids: list[str],
) -> None:
    """Condition each existing agent's approach disposition toward each
    newcomer by valence (Phase 6c).

    One percept-cued retrieval per (observer, newcomer): the perceived person
    (sharpened by occupation/tags) on the semantic axis, the observer's affect
    on the emotional axis. Specific memories of the newcomer override the class
    prior as a blend with hysteresis. Warmth promotes the get-acquainted
    resonance (a curiosity nudge); wariness suppresses it (a guarded nudge); a
    neutral disposition toward a known stranger yields mild novelty curiosity.
    Expressed ONLY as an affect nudge plus class-congruent recall (queued
    one-tick-delayed, anti-recursion) — never an imperative; the
    Assistance/Confidence/Aggression dials emerge from the felt state.
    """
    global _reminding_queue

    if not shared_embedding.is_loaded() or not shared_emotional.is_loaded():
        return

    entered_set = set(entered_npc_ids)
    existing_agents = [npc for npc in all_active_npc_ids if npc not in entered_set]
    if not existing_agents:
        return

    warm_count = 0
    wary_count = 0
    for observer in existing_agents:
        emo_query = _harmonic_state.get_deviation(observer)
        obs_kernel = identity_kernel.get(observer)
        traits = None
        tone = ""
        if obs_kernel is not None:
            raw_traits = obs_kernel.public.get("corePersonalityTraits")
            traits = raw_traits if isinstance(raw_traits, list) else None
            tone = obs_kernel.tone()
        approach_gain = valence.approachability(traits, tone)

        for subject in entered_npc_ids:
            subj_kernel = identity_kernel.get(subject)
            class_signal = subj_kernel.class_signal() if subj_kernel is not None else ""
            percept = valence.build_percept_text(subject, class_signal)
            if not percept:
                continue
            try:
                semantic_query = shared_embedding.embed_one(percept).tolist()
                reading = await valence.percept_cued_valence(
                    observer, subject, semantic_query, emo_query,
                )
            except Exception as exc:
                logger.debug(
                    "Valence conditioning failed for %s re: %s: %s",
                    observer, subject, exc,
                )
                continue

            blended = valence.blend_valence(reading)
            # 6d: cache the effective valence + prior-vs-individual gap so the
            # get-acquainted goal can gate its activation and feed dissonance.
            gap = (
                abs(reading.general - reading.individual)
                if (reading.general_support and reading.individual_support)
                else 0.0
            )
            valence.record_social(observer, subject, blended.effective, gap)
            support = reading.general_support + reading.individual_support
            support_factor = (
                min(support, VALENCE_SUPPORT_CAP) / VALENCE_SUPPORT_CAP
                if support else 0.0
            )
            evidence_mag = (
                VALENCE_NUDGE_GAIN * abs(blended.effective)
                * reading.confidence * support_factor
            )

            if blended.effective > _VALENCE_EPS and evidence_mag > 0.0:
                gain = evidence_mag * approach_gain
                nudge = [v * gain for v in goal_priming.curiosity_direction()]
                warm_count += 1
            elif blended.effective < -_VALENCE_EPS and evidence_mag > 0.0:
                gain = evidence_mag / max(approach_gain, 0.1)
                nudge = [v * gain for v in _wariness_direction()]
                wary_count += 1
            elif acquaintance.is_known_stranger(observer, subject):
                # Neutral disposition toward an unknown person: mild novelty
                # curiosity. The get-acquainted goal (6d) builds on this.
                gain = VALENCE_NUDGE_GAIN * STRANGER_CURIOSITY * approach_gain
                nudge = [v * gain for v in goal_priming.curiosity_direction()]
                warm_count += 1
            else:
                continue

            _valence_now = time.monotonic()
            _harmonic_state.apply_nudge(observer, nudge, now=_valence_now)
            _event_log.log_nudge(observer, nudge, now=_valence_now)

            # Surface class-congruent recall as ordinary recalled content for
            # the NEXT tick (one-tick delay, like recognition).
            if reading.recall:
                bundle = _reminding_queue.get(observer)
                if bundle is None:
                    bundle = MemoryBundle(agent_id=observer)
                    _reminding_queue[observer] = bundle
                for text in reading.recall:
                    bundle.summaries.append({"text": text, "tier": "SOCIAL"})

    if warm_count or wary_count:
        logger.info(
            "Valence approach conditioning: %d warm, %d wary nudge(s) across %d newcomers",
            warm_count, wary_count, len(entered_npc_ids),
        )


# ---------------------------------------------------------------------------
# Disclosure -> hearsay propagation (Phase 6e)
# ---------------------------------------------------------------------------

async def _propagate_disclosures(
    responses: list[AgentResponse],
    all_active_npc_ids: list[str],
) -> None:
    """Reciprocal disclosure -> hearsay propagation (Phase 6e).

    For each NPC that spoke this turn, treat its utterance to a not-yet-met
    co-present NPC as an introduction: write the listener a hearsay memory and
    the speaker a reciprocal telling memory (so both remember the exchange),
    record a symbolic identity fact, and clear the stranger flag both ways.
    Gated on the stranger ledger so it fires once per pair and is idempotent if
    it re-fires. Server-side only; nothing is injected into the prompt.
    """
    if not shared_embedding.is_loaded() or not shared_emotional.is_loaded():
        return
    spoke = {r.agent_id for r in responses if r.utterance}
    if not spoke:
        return
    others = [npc for npc in all_active_npc_ids if npc not in ("Player", "")]

    count = 0
    for speaker in spoke:
        kernel = identity_kernel.get(speaker)
        if kernel is None:
            continue
        listeners = [
            listener for listener in others
            if listener != speaker
            and (
                acquaintance.is_known_stranger(speaker, listener)
                or acquaintance.is_known_stranger(listener, speaker)
            )
        ]
        if not listeners:
            continue
        descriptor = disclosure.identity_descriptor(kernel)
        try:
            id_vec = shared_embedding.embed_one(
                disclosure.fact_content(speaker, descriptor)
            ).tolist()
        except Exception:
            logger.debug("Disclosure embedding failed for %s", speaker, exc_info=True)
            continue
        speaker_reaction = _harmonic_state.get_deviation(speaker)
        for listener in listeners:
            try:
                if await disclosure.propagate_introduction(
                    writer=_memory_writer,
                    fact_pool=_fact_pool,
                    speaker=speaker,
                    listener=listener,
                    speaker_kernel=kernel,
                    identity_semantic_vec=id_vec,
                    listener_reaction=_harmonic_state.get_deviation(listener),
                    speaker_reaction=speaker_reaction,
                    game_ts=_game_clock.now(),
                ):
                    count += 1
            except Exception as exc:
                logger.debug(
                    "Disclosure propagation failed %s -> %s: %s", speaker, listener, exc,
                )

    if count:
        logger.info("Disclosure propagation: %d introduction(s) propagated", count)


# ---------------------------------------------------------------------------
# Sleep-time memory reconsolidation (goodnight trigger)
# ---------------------------------------------------------------------------

# Session event types that trigger an offline reconsolidation pass. `goodnight`
# is the canonical sleep boundary; `waitstart` could be added later for naps.
SLEEP_SESSION_TYPES: frozenset[str] = frozenset({"goodnight"})

RECON_REINTERPRET_PROMPT = (
    "You re-interpret an NPC's old memory through their matured understanding. "
    "Rewrite it as ONE concise sentence capturing what the memory now means to "
    "them and how they would understand or handle that kind of situation today "
    "— the latest version of the lesson, useful when facing a similar problem. "
    "Preserve the facts; invent nothing. Output only the sentence."
)


def _has_sleep_trigger(package: TickPackage) -> bool:
    """True if this tick carries a sleep/goodnight session event."""
    return any(e.event_type in SLEEP_SESSION_TYPES for e in package.events)


async def _reconsolidation_reinterpreter(content: str) -> str:
    """LLM reframing for the SWS phase.

    Returns '' on failure so the orchestrator falls back to its heuristic gist.
    Reuses the shared llm_client; the prompt asks for the matured, problem-
    solving understanding of the memory (the latest version of the lesson).
    """
    try:
        result = await llm_client.generate([
            {"role": "system", "content": RECON_REINTERPRET_PROMPT},
            {"role": "user", "content": content},
        ])
        return (result.content or "").strip()
    except LLMError as exc:
        logger.debug("Reconsolidation reinterpret LLM error (using fallback): %s", exc)
        return ""


async def _run_sleep_reconsolidation() -> None:
    """Run the goodnight reconsolidation pass for every agent with live state.

    Reads the live slow buffers as the matured baseline and writes RECON points
    (the source RAW stays immutable). Independent of the turn pipeline and of
    operational age-salience compaction. Non-fatal.
    """
    agent_ids = _harmonic_state.agent_ids
    if not agent_ids:
        logger.info("Goodnight: no agents with emotional state — reconsolidation skipped")
        return
    try:
        report = await memory_reconsolidation.run_reconsolidation(
            agent_ids,
            _harmonic_state.get_slow,
            writer=_memory_writer,
            reinterpret_fn=_reconsolidation_reinterpreter,
        )
        logger.info(
            "Goodnight reconsolidation: agents=%d reconsolidated=%d resolved=%d "
            "stalled=%d blocked=%d",
            report.scanned_agents, report.reconsolidated, report.resolved,
            report.stalled, report.skipped_blocked,
        )
    except Exception:
        logger.exception("Goodnight reconsolidation pass failed (non-fatal)")


# ---------------------------------------------------------------------------
# Dynamic modulator application on NPC registration
# ---------------------------------------------------------------------------

def _apply_modulators_for_new_npcs(turn_context: TurnContext) -> None:
    """Apply dynamic modulators for NPCs seen for the first time.

    Checks each active NPC's agent buffer for addnpc events with parsed_data.
    If the NPC doesn't yet have modulators on its harmonic buffer, constructs
    modulators from the parsed registration data and applies them.

    Currently: the addnpc wire event doesn't carry the 5 behavioral actor
    values (Aggression, Confidence, Morality, Mood, Assistance) — this is a
    known wire protocol gap. We apply default modulators (all-zero = uniform
    dynamics) so the infrastructure is exercised. When the Papyrus extension
    sends the values, they'll be extracted from parsed_data here.
    """
    for agent_id in turn_context.active_npc_ids:
        buf = _harmonic_state._buffers.get(agent_id)
        if buf is not None and buf._modulators is not None:
            continue  # Already has modulators

        # Look for addnpc parsed_data to extract actor values.
        # Future: parsed_data will contain aggression, confidence, etc.
        agent_buf = turn_context.agent_buffers.get(agent_id)
        if agent_buf is None:
            continue

        for event in agent_buf.events:
            if event.event_type == "addnpc" and event.parsed_data is not None:
                pd = event.parsed_data
                # Extract engine preset values when available in the wire data.
                # For now, use defaults — the modulator infrastructure is
                # exercised with uniform dynamics until the wire gap closes.
                actor_values = {
                    "aggression": int(pd.get("aggression", 0)),
                    "confidence": int(pd.get("confidence", 2)),
                    "morality": int(pd.get("morality", 3)),
                    "mood": int(pd.get("mood", 0)),
                    "assistance": int(pd.get("assistance", 0)),
                }
                mods = build_modulators(**actor_values)
                _harmonic_state.apply_modulators(agent_id, mods)
                _event_log.log_modulators(agent_id, actor_values)
                logger.info(
                    "Applied modulators for %s: reactivity=%.2f fear_damp=%.2f mood=%s",
                    agent_id, mods.reactivity_gain, mods.fear_dampening,
                    mods.mood_axis,
                )
                break  # One addnpc per agent is enough


async def _bootstrap_identities_for_new_npcs(turn_context: TurnContext) -> None:
    """Load seed identity kernels for the NPCs of a turn that have none yet (see _bootstrap_identities)."""
    await _bootstrap_identities(turn_context.active_npc_ids)


def _is_named(name: str) -> bool:
    """A NAMED NPC (Ken, 2026-12-19): one that has a seeded profile. The caller has already checked it is registered
    (`addnpc`), which excludes creatures. A modded NPC with no profile does not count."""
    kernel = identity_kernel.get(name)
    return kernel is not None and kernel.is_seeded()


async def _bootstrap_identities(agent_ids: list[str]) -> None:
    """Load seed identity kernels for NPCs seen for the first time (Phase 6a).

    Pure ID fetch from skyrim_npc_profiles — no embedding required. Cached per
    agent for the process lifetime. Degrades gracefully: NPCs absent from the
    seed (modded/custom) get an empty sentinel kernel so we do not re-query
    them every tick, and simply contribute no identity clause. A transient
    Qdrant error is left uncached so the next tick can retry.
    """
    loaded = 0
    for agent_id in agent_ids:
        if identity_kernel.has(agent_id):
            continue
        slug = identity_kernel.agent_id_to_slug(agent_id)
        if not slug:
            identity_kernel.put(identity_kernel.IdentityKernel(agent_id=agent_id, slug=""))
            continue
        if time.monotonic() < _identity_retry_after.get(agent_id, 0.0):
            continue  # a lookup failed moments ago: do not make every tick wait for Qdrant again
        try:
            payload = await progeny_qdrant.read_profile(slug)
        except Exception:
            logger.debug("Identity bootstrap failed for %s", agent_id, exc_info=True)
            _identity_retry_after[agent_id] = time.monotonic() + IDENTITY_RETRY_SECONDS
            continue
        if payload is None:
            # Negative cache: the seed has no such NPC — don't re-query each tick.
            identity_kernel.put(identity_kernel.IdentityKernel(agent_id=agent_id, slug=slug))
            continue
        identity_kernel.put(identity_kernel.parse_kernel(agent_id, payload))
        loaded += 1
    if loaded:
        logger.info("Identity bootstrap: loaded %d identity kernel(s)", loaded)


# ---------------------------------------------------------------------------
# Per-group pipeline: prompt → LLM → expand
# ---------------------------------------------------------------------------

def _closing_note(agent_id: str, ctx: TurnContext) -> closing_line.AgentNote:
    """What an idle NPC's closing line is made from: its news as it will be shown, its task, its last line and how long ago it fired, and
    whether it knows the player is gone. Reads live state: call under _pipeline_lock."""
    buf = _accumulator._agent_buffers.get(agent_id)
    news = [(w.kind, w.text + (f" (x{w.count})" if w.count > 1 else ""))
            for w in _wake_board.pending(agent_id) if not w.silent and w.text]
    last = next((str(m.get("content", "")) for m in reversed(buf.memory.verbatim) if m.get("role") == "assistant"), "") if buf else ""
    earshot = _accumulator.earshot_ids() or frozenset()
    allies = [n for n in _accumulator.present_npc_ids() if n != agent_id and n in earshot]
    return closing_line.AgentNote(
        agent_id=agent_id, wakes=news, task=(buf.active_task if buf else "") or "", last_line=last,
        last_age=_fire_log.since(agent_id), player_name=ctx.player.get("name", ""), gone_from=_presence.gone_from(agent_id),
        nearby_allies=allies, health=_accumulator.recent_health(agent_id))


def _build_group_messages(
    group: DispatchGroup,
    turn_context: TurnContext,
    all_active_npc_ids: list[str],
    emotional_deltas: dict | None = None,
    memory_bundles: dict[str, MemoryBundle] | None = None,
    stable_prefix: str | None = None,
    addressee_id: Any = prompt_formatter.ADDRESSEE_UNRESOLVED,
    round_lines: list[dict[str, str]] | None = None,
    idle: bool = False,
) -> tuple[list[dict[str, str]], dict[str, frozenset[str]], dict[str, Any]]:
    """The prompt for one dispatch group, the commands each of its NPCs may use, and what each NPC's prompt held:
    {"upto": narrative-ledger position, "wakes": ids of the pending wakes}. Reads live state: call it under
    _pipeline_lock, right before the generation, so the prompt shows what the NPCs just did, everything each NPC has
    not yet been shown, and what has just happened that it may react to."""
    identities: dict[str, Any] = {}
    npc_affordances: dict[str, dict[str, Any]] = {}
    allowed: dict[str, frozenset[str]] = {}
    # What each NPC has not been shown, from the ledger. The world events the shared scene already shows are left
    # out of the NPC's own list so a line is not said twice.
    already_in_scene = {id(e) for e in prompt_formatter.shared_world_events(turn_context)}
    unseen_events: dict[str, list[str]] = {}
    shown_upto: dict[str, int] = {}
    wake_items: dict[str, list[dict[str, Any]]] = {}
    wake_ids: dict[str, list[int]] = {}
    for scheduled in group.agents:
        unseen_events[scheduled.agent_id], shown_upto[scheduled.agent_id] = _accumulator.unseen_events(
            scheduled.agent_id, already_in_scene)
        wake_items[scheduled.agent_id], wake_ids[scheduled.agent_id] = _wake_board.view(scheduled.agent_id)
        kernel = identity_kernel.get(scheduled.agent_id)
        if kernel is not None:
            clause = kernel.self_clause()
            if clause:
                identities[scheduled.agent_id] = clause
        # What this NPC can do: its legal commands (base set plus what its identity and equipment
        # allow) are offered, never imposed, and anything else it writes is dropped and logged.
        registration = _accumulator.registration(scheduled.agent_id)
        npc_affordances[scheduled.agent_id] = affordances_mod.for_agent(kernel, registration)
        allowed[scheduled.agent_id] = frozenset(npc_affordances[scheduled.agent_id]["commands"])

    # An idle turn ends with a line saying what is happening NOW (progeny/src/closing_line.py), and while the player is gone the
    # fresh layer says so too (measured: both places beat either). Player turns keep the generic instruction.
    # Who is nearby is read live for every call (idle or a player's turn), like the presence flag: the fresh layer only.
    closing, call_ctx = None, dc_replace(turn_context, nearby=_accumulator.nearby(), player_gear=_accumulator.player_gear())
    if _player_is_a_stranger_to(group.agent_ids):
        call_ctx = dc_replace(call_ctx, player={**call_ctx.player, "name": player_name.STRANGER_ENTRY})
    if idle and closing_line.ENABLED:
        notes = [_closing_note(s.agent_id, turn_context) for s in group.agents if s.tier < 3]
        closing = closing_line.closing_line(notes) or None
        if notes and all(n.gone_from is not None for n in notes):
            call_ctx = dc_replace(call_ctx, player_status=closing_line.presence_sentence(notes[0].player_name, notes[0].gone_from))
    messages = prompt_formatter.build_prompt(
        call_ctx, group.agents, all_active_npc_ids,
        harmonic_state=_harmonic_state,
        emotional_deltas=emotional_deltas,
        fact_pool=_fact_pool,
        memory_bundles=memory_bundles,
        speech_earshot=_accumulator._speech_earshot,
        identities=identities or None,
        stable_prefix=stable_prefix,
        addressee_id=addressee_id,
        affordances=npc_affordances or None,
        unseen_events=unseen_events,
        wakes=wake_items,
        loadouts={s.agent_id: _accumulator.own_loadout(s.agent_id) for s in group.agents},
        round_lines=round_lines,
        idle=idle,
        closing=closing,
    )
    messages = _narrate_the_player(messages)
    return messages, allowed, {"upto": shown_upto, "wakes": wake_ids}


def _player_is_a_stranger_to(agent_ids: list[str]) -> bool:
    """Has any NPC this prompt is for not been told the player's name (progeny/src/player_name.py)? One prompt serves a whole group, so one
    stranger makes the player's entry "a stranger" for all of them; the usual group is one NPC. Reads live state: call under _pipeline_lock."""
    name = _accumulator.player_name
    return bool(player_name.ENABLED and name and _player_names.anyone_unaware(agent_ids, _lineage.playthrough_id, name))


def _narrate_the_player(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """The prompt with the player's name out of its narration (never out of what anyone said): the same for every NPC, so the shared prefix
    does not depend on who knows the name. The name is only in the NPC's own `player` entry (progeny/src/player_name.py)."""
    name = _accumulator.player_name
    if not (player_name.ENABLED and name):
        return messages
    return player_name.narrate(messages, name)


def _note_introduction(turn_context: TurnContext | None) -> None:
    """The player said their name: every NPC that heard the line now knows it, the one addressed included (progeny/src/player_name.py).
    Runs as the turn is accepted, before any prompt is built, so the NPCs answer the introduction already knowing the name."""
    name = _accumulator.player_name
    if turn_context is None or not (player_name.ENABLED and name) or not player_name.offers_name(turn_context.player_input, name):
        return
    heard = _accumulator.hearers_of_player(turn_context)
    learned = _player_names.learn(heard, _lineage.playthrough_id, name)
    if learned:
        logger.info("The player gave their name: %s now know it", ", ".join(learned))


async def _generate_group(
    group: DispatchGroup,
    messages: list[dict[str, str]],
    allowed: dict[str, frozenset[str]],
    turn_context: TurnContext,
    all_active_npc_ids: list[str],
    addressee_id: Any = prompt_formatter.ADDRESSEE_UNRESOLVED,
    n_keep: int = 0,
    idle: bool = False,
    on_speech: Callable[[str, str], None] | None = None,
) -> tuple[list[AgentResponse], GenerateResult | None]:
    """LLM call and expansion for one dispatch group. Touches no pipeline state, so it runs without the lock.

    n_keep: tokens to pin in KV cache (system + Layer 1a). On an LLM error returns empty responses + None.
    idle: an idle round: every NPC in it is cut to its first sentence (measured: the instruction alone is not obeyed).
    on_speech: given, the reply is streamed and this is called ONCE, with (agent_id, words), the moment the one NPC's utterance is
    complete (progeny/src/speech_stream.py). Only for a group of one NPC; the reply is still returned whole at the end.
    """
    try:
        if on_speech is not None and len(group.agent_ids) == 1:
            watcher = speech_stream.SpeechWatcher(group.agent_ids[0])

            def on_text(text: str) -> None:
                said = watcher.feed(text)
                if said:
                    on_speech(watcher.agent_id, said)

            result = await llm_client.generate(messages, n_keep=n_keep, on_text=on_text)
        else:
            result = await llm_client.generate(messages, n_keep=n_keep)
    except LLMError as exc:
        logger.error("Group %s: LLM error — %s", group.label, exc)
        # Graceful degradation: empty responses for this group
        return [AgentResponse(agent_id=aid) for aid in group.agent_ids], None

    agent_responses = response_expander.expand_response(
        result.content, group.agent_ids, allowed=allowed,
        one_sentence=(frozenset(group.agent_ids) if idle
                      else _one_sentence_ids(group, turn_context, addressee_id, all_active_npc_ids)),
    )
    return agent_responses, result


async def _run_group(
    group: DispatchGroup,
    turn_context: TurnContext,
    all_active_npc_ids: list[str],
    emotional_deltas: dict | None = None,
    memory_bundles: dict[str, MemoryBundle] | None = None,
    stable_prefix: str | None = None,
    n_keep: int = 0,
    addressee_id: Any = prompt_formatter.ADDRESSEE_UNRESOLVED,
) -> tuple[list[AgentResponse], GenerateResult | None]:
    """
    Execute the full pipeline for one dispatch group: prompt -> LLM -> expand.

    stable_prefix: pre-serialized Layer 1a JSON (built once, shared across groups).
    n_keep: tokens to pin in KV cache (system + Layer 1a).
    Returns (agent_responses, generate_result). On LLM error returns empty + None.
    (The round itself builds and generates separately, so it can release the pipeline lock in between.)
    """
    messages, allowed, _ = _build_group_messages(
        group, turn_context, all_active_npc_ids, emotional_deltas, memory_bundles,
        stable_prefix, addressee_id)
    return await _generate_group(group, messages, allowed, turn_context, all_active_npc_ids,
                                 addressee_id, n_keep=n_keep)


def _one_sentence_ids(group: DispatchGroup, turn_context: TurnContext, addressee_id: Any,
                      all_active_npc_ids: list[str]) -> frozenset[str]:
    """The NPCs in this group who may speak only one sentence this turn (Ken's rules, 2026-12-17).

    Bystanders (the player is talking to someone else) get one sentence. So does everyone when the
    player spoke to a group (nobody in particular) with more than one NPC present: the player learns
    to name one NPC when they want a longer answer. The addressee may say as much as it likes, and a
    lone NPC is never limited.
    """
    if addressee_id is prompt_formatter.ADDRESSEE_UNRESOLVED:
        addressee_id = prompt_formatter.resolve_addressee_id(
            turn_context.player_input, group.agent_ids, _accumulator._speech_earshot)
    if addressee_id is None:
        return frozenset(group.agent_ids) if len(all_active_npc_ids) > 1 else frozenset()
    return frozenset(a for a in group.agent_ids if a != addressee_id)


def _addressee_first(responses: list[AgentResponse], addressee_id: str | None) -> list[AgentResponse]:
    """The same responses with the addressee's first (stable: everyone else keeps their order).

    Nothing changes when nobody in particular was addressed or the addressee has no response.
    """
    if addressee_id is None:
        return responses
    return sorted(responses, key=lambda r: r.agent_id != addressee_id)


def _effector_calls(resp: AgentResponse) -> list[tuple[str, str]]:
    """(command, target) for each effector the agent chose: acts first, then legacy actions.

    Mirrors what Falcon sends to the engine, so Progeny's own bookkeeping (e.g. the
    agent's active task) sees the same commands the game does.
    """
    calls: list[tuple[str, str]] = [
        (act.name, str(act.arguments.get("target") or ""))
        for act in resp.acts if act.category == "effector"
    ]
    calls.extend((a.command, a.target or "") for a in resp.actions)
    return calls


def _aggregate_timings(results: list[GenerateResult | None]) -> LLMTimings:
    """
    Aggregate timing data across the dispatch groups of a round.

    The groups fire one after another, so tokens and wall times are both summed.
    """
    total_prompt_tok = 0
    total_prompt_ms = 0.0
    total_gen_tok = 0
    total_gen_ms = 0.0
    total_cache_tok = 0

    for r in results:
        if r is None:
            continue
        total_prompt_tok += r.prompt_tokens
        total_prompt_ms += r.prompt_ms
        total_gen_tok += r.generated_tokens
        total_gen_ms += r.generation_ms
        total_cache_tok += r.cache_tokens

    prompt_tps = (total_prompt_tok / (total_prompt_ms / 1000.0)) if total_prompt_ms > 0 else 0.0
    gen_tps = (total_gen_tok / (total_gen_ms / 1000.0)) if total_gen_ms > 0 else 0.0

    return LLMTimings(
        prompt_tokens=total_prompt_tok,
        prompt_ms=total_prompt_ms,
        prompt_tokens_per_sec=round(prompt_tps, 1),
        generated_tokens=total_gen_tok,
        generation_ms=total_gen_ms,
        generation_tokens_per_sec=round(gen_tps, 1),
        cache_tokens=total_cache_tok,
    )


@router.post("/ingest", response_model=Union[TurnResponse, AckResponse])
async def ingest(package: TickPackage) -> TurnResponse | AckResponse:
    """
    Ingest a TickPackage from Falcon over HTTP.

    The same pipeline as the WebSocket path, run to completion: the NPCs fire one after another, the
    addressee first, and every response comes back merged in one TurnResponse. (The WebSocket path
    sends each NPC's response as its own frame the moment it is ready; see ingest_tick.)
    """
    return await ingest_tick(package)


# Where a finished NPC's frame goes (the WebSocket sends it to Falcon). A sink that raises is dropped for
# the rest of the round: the round itself carries on, because the state it changes must stay consistent.
FrameSink = Callable[[TurnResponse], Awaitable[None]]


async def ingest_tick(package: TickPackage, emit: FrameSink | None = None) -> TurnResponse | AckResponse:
    """
    Ingest a TickPackage: accumulate, and when the player spoke, play a round.

    Three phases, so a slow LLM never blocks the data coming in:
      1. accept (under _pipeline_lock): accumulate the events and detect the turn boundary. Every tick,
         data-only ones included, goes through this and nothing more; it is quick.
      2. prepare (under _round_lock, then _pipeline_lock): the state changes a player's turn makes before
         any NPC is asked (record the player's words, emotional processing, retrieval, scheduling).
      3. fire (under _round_lock): the NPCs, one after another, the addressee first. _pipeline_lock is
         held only to build a prompt and to apply a result, never across an LLM call, so data ticks and
         settlements are handled while the model is generating.

    A player line ABORTS the round in flight (see _abort_active_round): its generation is cancelled, which
    closes the connection to the model server and frees the slot at once, and the NPCs it had not yet
    fired keep what they had not been shown (the narrative ledger). _round_lock then lets the new round
    start as soon as the old one has wound down. Who fires and how many is round_policy's decision.

    emit: when given, each NPC's response is handed to it as a TurnResponse frame as soon as that NPC is
    done (`final=False` on all but the last group's), and one empty `final=True` frame closes a round in
    which nobody had anything to deliver. The return value is then only informational.
    """
    global _players_waiting
    async with _pipeline_lock:
        accepted = await _accept_tick(package)
    if isinstance(accepted, AckResponse):
        _kick_idle()  # a data tick may have posted news (a wake) for NPCs nobody has spoken to
        return accepted
    # The player spoke: whatever the NPCs were still working on (an idle round included) is no longer what the scene needs.
    _abort_active_round()
    _players_waiting += 1  # an idle round does not start in front of a player's line
    counted = True
    try:
        async with _round_lock:
            _players_waiting -= 1
            counted = False
            return await _play_turn(accepted, package.tick_id, emit)
    finally:
        if counted:  # cancelled while waiting for its turn
            _players_waiting -= 1
        _kick_idle()  # whoever this round did not answer may still hold news


async def _accept_tick(package: TickPackage) -> TurnContext | AckResponse:
    """Phase 1, under _pipeline_lock: accumulate a tick. An Ack for a data-only tick, else the turn's context."""
    tick_id = package.tick_id

    # Event log: capture ALL inbound perception verbatim (every tick, not just
    # turns) as the first thing we do — the photographic-memory record.
    _event_log.log_tick(package)

    # Advance the game clock from every inbound tick (not just turns), so stamps
    # and recency reflect the latest game time even across data-only ticks.
    _game_clock.observe(package.events)

    # Step 1: Accumulate events, detect turn boundary
    turn_context = _accumulator.ingest(package, is_own_line=_is_own_recent_line)
    _note_introduction(turn_context)

    # A new session: Falcon has cleared its speech ledger (and sends no frame when it does), so nothing the
    # old session had playing is still playing.
    if any(e.event_type in SESSION_RESET_TYPES for e in package.events):
        _speech_floor.reset()
        _own_lines.reset()  # nothing the old session said is remembered; Falcon will never settle it
        _fire_log.reset()   # nobody has fired in the new session
        _wake_detector.reset()  # the next view of the scene is a baseline again
        _errands.reset()
        _wake_board.reset()
        _presence.reset()
        _reset_heartbeat()
        if _recall_shadow is not None:
            _recall_shadow.habituation.reset()
    await _post_wakes(package)
    _shadow_recall(package, turn_context)

    # Sleep-time memory reconsolidation: a goodnight session event triggers an
    # offline pass (REM probe -> SWS reinterpret) over each known agent's
    # memories. Independent of the turn pipeline; returns an Ack (no turn).
    if _has_sleep_trigger(package):
        await _commit_lines(wait=False)
        await _run_sleep_reconsolidation()
        return AckResponse(tick_id=tick_id)

    if turn_context is None:
        logger.debug("Tick %s: data-only, accumulated %d events", tick_id, len(package.events))
        await _commit_lines(wait=False)  # remember the lines Falcon has settled since the last tick
        return AckResponse(tick_id=tick_id)
    return turn_context



async def _post_wakes(package: TickPackage) -> None:
    """Find this tick's wake events and post them to the NPCs they concern. Runs under _pipeline_lock, every tick."""
    view = _accumulator.scene_view()
    await _bootstrap_identities(sorted(view.registered))  # "named" needs the profile, and a data tick may be first
    duplicates = _inferior_speech_duplicates(package.events)
    events = [e for e in package.events if id(e) not in duplicates]
    for e in events:  # the game's own dialogue is speech too: an NPC just spoke, so the room is not silent
        if e.event_type == "_speech" and e.parsed_data and str(e.parsed_data.get("speaker") or "") in view.registered:
            _note_npc_speech()
    for posting in _wake_detector.observe(view) + wakes.speech_wakes(events, view.registered, _accumulator._is_non_agent):
        _apply_posting(posting)
    tasks = {n: b.active_task for n, b in _accumulator._agent_buffers.items() if b.active_task and n in view.registered}
    for posting in _errands.observe(tasks, view.registered, _npc_distance, idle.EARSHOT_UNITS):
        _apply_posting(posting)
    for heard in wakes.overheard_lines(events, view.registered, _accumulator._is_non_agent):
        await _hear_game_line(heard)


def _get_recall_shadow() -> "recall_shadow.RecallShadow":
    global _recall_shadow
    if _recall_shadow is None:
        async def embed(text: str) -> list[float]:
            return (await asyncio.to_thread(shared_embedding.embed_one, text)).tolist()

        _recall_shadow = recall_shadow.RecallShadow(
            embed=embed, resonate=_memory_retriever.resonate, prime=goal_priming.prime_goals,
            ready=lambda: shared_embedding.is_loaded() and shared_emotional.is_loaded())
    return _recall_shadow


def _context_texts(agent_id: str) -> list[str]:
    """Everything already in front of an NPC, as texts: its own history, the shared timeline, what it has not yet seen and its
    pending wakes. A memory whose words are among them is not a recollection (progeny/src/context_dedupe.py)."""
    texts: list[str] = []
    buf = _accumulator._agent_buffers.get(agent_id)
    if buf is not None:
        texts += [str(m.get("content", "")) for m in buf.memory.verbatim]
        texts += list(buf.memory.compressed) + list(buf.memory.keywords)
    group = _accumulator._group_memory
    texts += [str(m.get("content", "")) for m in group.verbatim[-10:]]
    texts += list(group.compressed[-10:]) + list(group.keywords[-10:])
    texts += _accumulator.unseen_events(agent_id)[0]
    texts += [w.text for w in _wake_board.pending(agent_id)]
    return texts


def _shadow_recall(package: TickPackage, turn_context: TurnContext | None) -> None:
    """Recall wakes in shadow mode: on a tick that carried something that happened and no player line, ask what it would remind
    each NPC in earshot of, and write the answer down (progeny/src/recall_shadow.py). Posts nothing and changes nothing; it runs
    as a task of its own, one at a time, so a slow search never delays the accept phase. Call under _pipeline_lock."""
    if turn_context is not None or _shadow_tasks:
        return
    shadow = _get_recall_shadow()
    if not shadow.enabled:
        return
    duplicates = _inferior_speech_duplicates(package.events)
    texts = []
    for e in package.events:
        if id(e) in duplicates or not event_kinds.is_narrative(e.event_type):
            continue
        text = event_kinds.clip(event_kinds.describe(e, _accumulator._is_non_agent))
        if text:
            texts.append(text)
    if not texts:
        return
    earshot = _accumulator.earshot_ids()
    present = list(_accumulator._active_npc_ids)
    views = []
    for agent_id in present:
        if earshot is not None and agent_id not in earshot:
            continue
        delta = _harmonic_state.get_delta(agent_id)
        views.append(recall_shadow.NpcView(
            agent_id=agent_id, emotional_query=_harmonic_state.get_deviation(agent_id),
            lambda_t=delta.lambda_t if delta is not None else 0.5, referents=present, context=_context_texts(agent_id)))
    if not views:
        return
    task = asyncio.get_running_loop().create_task(shadow.observe(" ".join(texts[-3:]), views, _game_clock.now()))
    _shadow_tasks.add(task)
    task.add_done_callback(_shadow_done)


def _shadow_done(task: "asyncio.Task") -> None:
    _shadow_tasks.discard(task)
    if not task.cancelled() and task.exception() is not None:
        logger.warning("Recall shadow failed (ignored): %s", task.exception())


def _line_key(speaker: str, text: str) -> tuple[str, str]:
    """A line's identity for telling the game's report of it from news: the speaker and its words, case and punctuation aside."""
    return speaker, " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())


def _is_own_recent_line(speaker: str, text: str) -> bool:
    """Is this line, reported by the game as spoken, one this server generated a moment ago? (The game reports ours too.) A peek: the
    entry is consumed later by _hear_game_line, which skips the report for the hearers."""
    said = _recent_spoken.get(_line_key(speaker, text))
    return said is not None and time.monotonic() - said < DIRECTED_DEDUPE_SECONDS


def _prune_recent(table: dict) -> None:
    """Forget the entries of a (who, what) -> time table that are older than the dedupe window; keeps it small."""
    now = time.monotonic()
    for key in [k for k, t in table.items() if now - t > DIRECTED_DEDUPE_SECONDS]:
        del table[key]


async def _remember_heard_line(speaker: str, text: str, hearers: list[str], game_ts: float, shown: str = "") -> None:
    """Put a line an NPC said to nobody in particular into each hearer's own memory and dialogue history (Ken, 2026-12-19).

    Until now only the speaker kept an NPC's line. The history entry is `Hulda said: ...`, private to the hearer, with how it
    landed for them (`record_heard_line`); the Qdrant memory is templated on the player's line (`_remember_player_line`):
    keyed by the hearer's own reaction, with who was there as referents, so a later retrieval can find it. `shown` is what the
    history gets when it differs from the memory (a line cut off ends in a dash). Non-fatal: without Qdrant only the history is written.
    """
    text = (text or "").strip()
    hearers = [h for h in hearers if h != speaker]
    if not text or not hearers:
        return
    _accumulator.record_heard_line(speaker, shown or text, hearers, harmonic_state=_harmonic_state)
    try:
        qdrant_cli = progeny_qdrant.get_client()
    except RuntimeError:
        return
    heard = f"{speaker} said: {text}"
    for agent_id in hearers:
        try:
            await qdrant_wrapper.ingest(
                client=qdrant_cli, text=heard, collection=COLLECTION_NPC_MEMORIES, agent_id=agent_id, game_ts=game_ts,
                event_type="heard_speech", emotional_override=_harmonic_state.get_deviation(agent_id),
                extra_payload={**_lineage.memory_stamp(game_ts), "referents": [speaker, *hearers]})
        except Exception as exc:
            logger.warning("Heard-line write failed for %s (non-fatal): %s", agent_id, exc)


async def _hear_game_line(heard: wakes.HeardLine) -> None:
    """An NPC line the game reported, said to no NPC: whoever is near hears it (wake, history, memory). Under _pipeline_lock.

    The hearers are the companions the game listed near the speaker; with none listed, the NPCs near it by the same rule as for a
    line generated here (idle.hearers_of). A line this server generated and handed to Falcon is skipped: it was heard when it was said.
    """
    if not idle.OVERHEAR:
        return
    said = _recent_spoken.pop(_line_key(heard.speaker, heard.text), None)
    if said is not None and time.monotonic() - said < DIRECTED_DEDUPE_SECONDS:
        logger.info("Game report of %s's own line skipped: already heard when it was generated", heard.speaker)
        return
    absent = _accumulator.absent_npcs()
    here = [n for n in _accumulator.present_npc_ids() if n != heard.speaker]
    if heard.companions:
        hearers = [n for n in here if n in heard.companions]
    else:
        hearers = idle.hearers_of(heard.speaker, here, _accumulator.is_far_away, _npc_distance)
    hearers = [n for n in hearers if n not in absent]
    if not hearers:
        return
    text = event_kinds.clip(f'{heard.speaker} said: "{heard.text}"')
    for hearer in hearers:
        _apply_posting(wakes.Posting(hearer, "heard", heard.speaker, text))
    await _remember_heard_line(heard.speaker, heard.text, hearers, heard.game_ts or _game_clock.now())


def _apply_posting(posting: wakes.Posting) -> None:
    global _idle_chain
    if posting.resolves:  # not a wake: only those still holding an earlier reason about the subject hear of it
        holders = _wake_board.resolve_all(posting.kind, posting.subject, posting.text, posting.resolves)
        if holders:
            logger.info("Wake resolved (%s %s) for %s", posting.kind, posting.subject, holders)
        return
    if posting.kind == "player_left":
        _presence.left(posting.agent_id, posting.subject)   # a standing state: it outlives the wake, which is shown once
    elif posting.kind == "player_entered":
        _presence.returned(posting.agent_id)
    if posting.kind == "spoken_to":
        # The game reports a line when it is played. If this server already woke the listener with the same line (it
        # was generated here and named the listener), that is the same news, not a second wake.
        asked = _recent_directed.pop((posting.subject, posting.agent_id), None)
        if asked is not None and time.monotonic() - asked < DIRECTED_DEDUPE_SECONDS:
            logger.info("Wake skipped: %s was already told of %s's line", posting.agent_id, posting.subject)
            return
    else:
        _idle_chain = 0  # something new happened in the world: NPCs may answer one another again
    _wake_board.post(posting.agent_id, posting.kind, posting.subject, posting.text, silent=posting.silent)
    logger.info("Wake: %s <- %s (%s): %s", posting.agent_id, posting.kind, posting.subject, posting.text)


async def _play_turn(turn_context: TurnContext, tick_id: Any, emit: FrameSink | None) -> TurnResponse:
    """Phases 2 and 3 of a player's turn (see ingest_tick). Runs under _round_lock."""
    async with _pipeline_lock:
        rnd = await _prepare_round(turn_context, tick_id)
    if rnd is None:
        empty = TurnResponse(tick_id=tick_id, processing_time_ms=0, model_used="none")
        await _send_frame(emit, empty)  # Falcon is holding the player's input for this tick: let it go
        return empty
    return await _fire_round(rnd, emit)


@dataclass
class _Round:
    """What one player round needs once its preamble is done (built by _prepare_round, used by _fire_round)."""
    tick_id: Any
    turn_context: TurnContext
    groups: list[DispatchGroup]            # in firing order: the addressee's group first
    emotional_deltas: dict
    memory_bundles: dict[str, MemoryBundle]
    stable_prefix: str                     # Layer 1a, serialized once so every NPC's prompt shares its bytes
    n_keep: int
    addressee_id: str | None               # None: nobody in particular
    start: float                           # monotonic, for processing_time_ms
    turn_id: UUID = field(default_factory=uuid4)  # Falcon names each line (turn_id, agent_id); one per round
    aborted: bool = False                  # the player spoke again: stop firing, drop what is in flight
    generating: "asyncio.Task | None" = None   # the model call in flight, so an abort can cancel it
    fired: set[str] = field(default_factory=set)  # NPCs whose result was applied
    # agent -> the narrative ledger position its prompt was built at; its cursor moves there once the prompt is answered
    shown_upto: dict[str, int] = field(default_factory=dict)
    shown_wakes: dict[str, list[int]] = field(default_factory=dict)  # agent -> the pending wakes its prompt held
    # Lines the NPCs fired earlier in this round have decided to say that Falcon has not settled yet ({"role", "content"}):
    # the NPCs fired after them hear them (prompt_formatter `just_said`). Not memory: that waits for the settlement.
    said: list[dict[str, str]] = field(default_factory=list)
    # An idle round (no player line; progeny/src/idle.py): idle prompt framing, one sentence each, speech gated by who is
    # listening, frames sent as `unsolicited`. `speech_allowed` is the floor's state when it began.
    idle: bool = False
    speech_allowed: bool = True
    # Where this round's frames go (None once the link failed) and how many it has sent; an NPC whose line went out EARLY (before its
    # reply was complete) is in `early`: agent -> the words said, or None when the line was gated away. Its final frame carries no words.
    sink: Any = None
    sent: int = 0
    early: dict[str, str | None] = field(default_factory=dict)


def _abort_active_round() -> None:
    """The player spoke: abort the round in flight, if there is one.

    Cancelling the model call closes the HTTP connection, which makes llama-server drop the request and free its
    slot (about 57 ms measured on 2026-12-05). A result that completes in the same instant is dropped too: an
    aborted generation records nothing. Safe to call from anywhere on the event loop; it never blocks.
    """
    rnd = _active_round
    if rnd is None or rnd.aborted:
        return
    rnd.aborted = True
    if rnd.generating is not None and not rnd.generating.done():
        rnd.generating.cancel()
    logger.info("Tick %s: round aborted, the player spoke again", rnd.tick_id)


async def _prepare_round(turn_context: TurnContext, tick_id: Any) -> _Round | None:
    """Phase 2, under _pipeline_lock: everything a player's turn changes before any NPC is asked.

    Returns None when there is nobody to schedule.
    """
    global _reminding_queue, _idle_chain
    start = time.monotonic()
    logger.info("Tick %s: turn trigger — player: %s", tick_id, turn_context.player_input[:80])

    # Consume last tick's remindings — these become this tick's memory context.
    # The one-tick delay is the anti-recursion guard: retrieval results from
    # tick N appear in the prompt on tick N+1, never on tick N itself.
    prior_remindings = _reminding_queue
    _reminding_queue = {}  # Clear for this tick's fresh retrieval
    if prior_remindings:
        logger.info(
            "Tick %s: injecting %d prior remindings into prompt",
            tick_id, len(prior_remindings),
        )

    # Remember the NPCs' last lines as far as they were spoken, BEFORE the player's words are recorded
    # (so the history stays in the order things were said) and before any prompt is built. Waits briefly
    # for Falcon's settlements: the player speaking is what cuts a line off.
    await _commit_lines(wait=True)

    # Who heard the player: only the NPCs in hearing range, whether or not they answer this turn. They get
    # the line in their dialogue history now and, below, as a memory.
    hearers = _accumulator.hearers_of_player(turn_context)
    # Hearing the player makes an NPC eligible even if this round does not fire it. The reason is silent: the words are
    # the turn's input and its history already, so it is cleared when the NPC fires but never shown as news.
    for hearer in hearers:
        _presence.returned(hearer)  # he is here and talking
        _wake_board.post(hearer, "player_spoke", _accumulator.player_name or "player", "", silent=True)
    _idle_chain = 0  # the player spoke: NPCs may answer one another again

    # Record player input in dialogue history for the NPCs who heard it.
    # Pass harmonic_state so each NPC's felt_at_receiving is captured.
    _accumulator.record_player_input(
        turn_context.player_input, harmonic_state=_harmonic_state,
        hearers=hearers, addressing_context=turn_context.addressing_context)

    # Temporal decay: cool all agent buffers proportional to elapsed time.
    # Agents that haven't received events since last turn settle naturally.
    # Must happen before emotional processing so the EMA update operates
    # on decayed (settled) traces, not stale frozen state.
    _harmonic_state.cool_all()

    # Apply dynamic modulators for newly registered NPCs.
    # Modulators shape how emotional signals propagate through the buffer —
    # aggression gain, confidence damping, mood pull, etc.
    # Currently uses defaults since addnpc doesn't carry the 5 actor values
    # (wire protocol gap — see Living Doc §Engine Preset Values). When the
    # Papyrus extension sends values, extract them from parsed_data here.
    _apply_modulators_for_new_npcs(turn_context)

    # Identity kernels for first-seen NPCs (Phase 6a) — pure ID fetch, cached.
    await _bootstrap_identities_for_new_npcs(turn_context)

    # Emotional pipeline: inbound text → 15d projection → update harmonic buffers
    emotional_delta.process_inbound(turn_context, _harmonic_state)

    # Scene-level compression — when group composition changes significantly,
    # generate an SVO scene-break marker in the group timeline. This captures
    # "what happened here" before the scene shifts. Triggers before recognition
    # retrieval so the marker is available for the next tick's prompt.
    if _scene_compressor.should_compress(turn_context.presence_changes):
        _scene_compressor.compress_scene(
            _accumulator._group_memory,
            _accumulator.current_location,
            turn_context.presence_changes,
        )

    # Recognition bootstrap — presence-change retrieval trigger.
    # When an NPC enters the scene, existing agents fire referent-filtered
    # retrieval against the newcomer's ID. "Walk into a room, see an old
    # friend, the last few times you were together pop into your head."
    # Results go to _reminding_queue (one-tick delay) — private, Layer 2.
    if turn_context.presence_changes.entered:
        await _fire_recognition_retrieval(
            turn_context.presence_changes.entered,
            turn_context.active_npc_ids,
        )
        # Phase 6c: valence-condition each existing agent's approach toward the
        # newcomers (warmth promotes, wariness suppresses) via affect + recall.
        await _condition_approach_by_valence(
            turn_context.presence_changes.entered,
            turn_context.active_npc_ids,
        )

    # Persist inbound events to Qdrant via enrichment wrapper (RAW writes).
    # Second-thought ritual: the emotional vector stored with each memory
    # is the NPC's REACTION (deviation from baseline), not the text's raw
    # emotional projection. The same text gets different emotional keys for
    # different NPCs — the prisoner's memory of "great day for a hanging"
    # is keyed by dread, not the guard's jovial tone. Semantic vector (384d)
    # is still computed from the text content (what was said).
    # Non-blocking: failures are logged but don't stop the turn.
    try:
        qdrant_cli = progeny_qdrant.get_client()
        for agent_id, buf in turn_context.agent_buffers.items():
            # Capture this NPC's emotional reaction for the second-thought key.
            # get_deviation() returns fast - slow: what's unusual for this NPC
            # right now, after processing all inbound events this tick.
            reaction_vec = _harmonic_state.get_deviation(agent_id)
            for event in buf.events:
                text = _event_memory_text(event, turn_context.active_npc_ids)
                if text:
                    await qdrant_wrapper.ingest(
                        client=qdrant_cli,
                        text=text,
                        collection=COLLECTION_NPC_MEMORIES,
                        agent_id=agent_id,
                        game_ts=event.game_ts,
                        event_type=event.event_type,
                        emotional_override=reaction_vec,
                        extra_payload=_lineage.memory_stamp(event.game_ts),
                    )
        # What the player said, in every hearer's memory (below), so it can come back later through retrieval.
        await _remember_player_line(turn_context, hearers, qdrant_cli)
    except Exception as exc:
        logger.warning("RAW write pass failed (non-fatal): %s", exc)

    # Goal resonance priming — BEFORE scheduling so the curiosity nudge can
    # raise curvature and promote an agent's attention this same turn. Applies
    # the emotional nudge + standing pull; returns recall hints to surface.
    goal_results = await _prime_goals_for_turn(turn_context)

    # Step 2: Schedule agents — build NpcScheduleInfo with curvature data.
    # Position data comes from util_location_npc events (when available).
    # Collaboration status comes from agent buffers (active_task, follower).
    npc_info = _build_schedule_info(turn_context)
    # Everyone present is a candidate (no cadence filter): the round policy below decides who fires and how
    # many; the tier only decides how detailed an NPC's prompt block is.
    roster = _scheduler.schedule(
        turn_context.active_npc_ids,
        npc_info=npc_info,
        player_position=None,  # TODO: extract from util_location_npc events
        apply_cadence=False,
    )
    if not roster:
        logger.warning("Tick %s: no agents to schedule", tick_id)
        return None

    all_agent_ids = [a.agent_id for a in roster]
    logger.info("Tick %s: %d agents present: %s", tick_id, len(roster), all_agent_ids)

    # Capture current emotional deltas for prompt building
    emotional_deltas = {
        a.agent_id: _harmonic_state.get_delta(a.agent_id)
        for a in roster
    }

    # Qdrant-backed memory retrieval — one-tick-delayed reminding protocol.
    #
    # Retrieval results go into _reminding_queue for the NEXT tick's prompt,
    # not this tick's. This tick's prompt uses prior_remindings (last tick's
    # retrieval). The one-tick delay prevents retrieval → prompt → retrieval
    # recursion: a memory in the prompt is in the current context and can
    # never be "re-remembered" because retrieval output is separated from
    # retrieval input by exactly one tick boundary.
    #
    # Semantic query: player's input embedding (what was said).
    # Emotional query (K/Q model): Q = fast - slow (deviation from
    # personality baseline). Retrieves memories whose emotional content
    # matches what's *unusual* for this NPC right now, not just what
    # they're feeling. A chronically fearful NPC doesn't retrieve fear-
    # memories every tick — only when fear exceeds their baseline.
    # When curvature is high (volatile), the delta (direction of change)
    # is blended in to capture shift-congruent memories.
    #
    # All NPCs are retrieved AT ONCE (asyncio.gather), not one after another. Measured against Falcon's Qdrant
    # (2026-12-18, 5 NPCs): one after another took 446 ms, all at once 91 ms (the same as a single NPC), and the
    # addressee alone first then the other four took 179 ms, so doing the addressee first buys nothing.
    try:
        if shared_embedding.is_loaded() and shared_emotional.is_loaded():
            player_emb = shared_embedding.embed_one(turn_context.player_input)
            semantic_query = player_emb.tolist()
            now_ts = _game_clock.now()
            queries = []
            for agent in roster:
                agent_id = agent.agent_id
                delta = emotional_deltas.get(agent_id)
                queries.append(dict(
                    agent_id=agent_id,
                    semantic_query=semantic_query,
                    # Q = fast - slow: deviation from personality baseline. What's unusual for this NPC now.
                    emotional_query=_harmonic_state.get_deviation(agent_id),
                    lambda_t=delta.lambda_t if delta else 0.5,
                    current_game_ts=now_ts,
                    referents=turn_context.active_npc_ids,
                ))
            t_retrieval = time.monotonic()
            bundles = await asyncio.gather(
                *(_memory_retriever.retrieve_for_agent(**kwargs) for kwargs in queries),
                return_exceptions=True)  # one NPC's failure must not cost the others their memories
            for kwargs, bundle in zip(queries, bundles):
                if isinstance(bundle, BaseException):
                    logger.warning("Memory retrieval failed for %s (non-fatal): %s", kwargs["agent_id"], bundle)
                    continue
                # Store in reminding queue for NEXT tick (not this prompt)
                _queue_bundle(_reminding_queue, kwargs["agent_id"], bundle)
            logger.info(
                "Tick %s: retrieved %d bundles in %dms → reminding queue (next tick)",
                tick_id, len(_reminding_queue), int((time.monotonic() - t_retrieval) * 1000),
            )
    except Exception as exc:
        logger.warning("Memory retrieval failed (non-fatal): %s", exc)

    # This tick's prompt uses PRIOR remindings (last tick's retrieval),
    # not the fresh retrieval we just stored in _reminding_queue.
    memory_bundles: dict[str, MemoryBundle] = prior_remindings

    # Surface resonant goals as recalled content (NOT an imperative block).
    # The goal arrives like any other remembered fact; recognition and binding
    # emerge in the LLM. Goal priming is percept-driven, so it carries no
    # retrieval-recursion risk and can surface this same tick.
    for agent_id, gres in goal_results.items():
        if not gres.recall:
            continue
        bundle = memory_bundles.get(agent_id)
        if bundle is None:
            bundle = MemoryBundle(agent_id=agent_id)
            memory_bundles[agent_id] = bundle
        for statement in gres.recall:
            bundle.summaries.append({"text": statement, "tier": "GOAL"})

    # Merge recognition remindings into memory_bundles if any exist.
    # Recognition retrieval fired earlier in this tick goes into
    # _reminding_queue. These will surface on the NEXT tick like all
    # other remindings. No special handling needed — the queue is unified.

    # Resolve the addressee ONCE against the whole roster, not per dispatch group: a group that
    # does not contain the addressee would otherwise build its NPCs as "group_addressed" (which
    # may speak) instead of "bystander".
    # The partner is sticky while in earshot: a follow-up with no name stays with them, unless an
    # attention cue ("excuse me", "hey you") or a description ("the innkeeper") turns to someone new.
    descriptors = {
        agent_id: kernel.reference_descriptor()
        for agent_id in all_agent_ids
        if (kernel := identity_kernel.get(agent_id)) is not None
    }
    earshot = _accumulator.earshot_ids()
    turn_addressee = conversation_partner.resolve_with_partner(
        _accumulator.partner,
        prompt_formatter.resolve_addressee_with_source(
            turn_context.player_input, all_agent_ids, turn_context.addressing_context,
            fuzzy_ids=[a for a in all_agent_ids if earshot is None or a in earshot]),
        all_agent_ids, turn_context.active_npc_ids,
        player_input=turn_context.player_input,
        earshot_ids=_accumulator.earshot_ids(),
        descriptors=descriptors)
    logger.info("Tick %s: addressee %s (partner %s)", tick_id, turn_addressee or "nobody in particular",
                _accumulator.partner.partner)

    # Who fires this round: the addressee first, then the highest priority, up to the round size. The rest stay
    # eligible (their staleness keeps growing) and keep what they have not been shown (the narrative ledger).
    signals = _npc_signals(turn_context, all_agent_ids)
    # Who is heard: the addressee always answers; the rest only when the player can hear them (idle.SPEAK_RANGE_UNITS). If nobody
    # in the room is that near and nobody was addressed, the one the policy ranks first still answers: a line to the room is not left hanging.
    heard = [s for s in signals if s.agent_id == turn_addressee or _speaks_in_range(s.agent_id)]
    if len(heard) < len(signals):
        logger.info("Tick %s: out of range of the player (not picked): %s", tick_id,
                    [s.agent_id for s in signals if s not in heard])
    chosen = round_policy.choose(heard or signals, turn_addressee)
    fire_roster = [next(a for a in roster if a.agent_id == agent_id) for agent_id in chosen]
    logger.info("Tick %s: round of %d from %d present: %s (waiting: %s)", tick_id, len(fire_roster),
                len(roster), chosen, [a for a in all_agent_ids if a not in chosen] or "none")

    # Step 3: Partition the chosen NPCs into dispatch groups, the addressee's first.
    groups = _addressee_group_first(_scheduler.plan_dispatch(fire_roster), turn_addressee)
    logger.info(
        "Tick %s: dispatching %d groups: %s",
        tick_id, len(groups), [g.label for g in groups],
    )

    # Pre-serialize the stable Layer 1a prefix ONCE before the dispatch loop.
    # All groups share identical Layer 1a bytes so the KV cache from group 1's
    # LLM call covers it for groups 2–N. Compute n_keep to pin the prefix.
    urg = prompt_formatter._urgency(emotional_deltas)
    stable_prefix = prompt_formatter.build_shared_prefix(
        turn_context, turn_context.active_npc_ids, _fact_pool, urg)
    # n_keep = system message + stable prefix (4 chars/token heuristic)
    _n_keep = (len(prompt_formatter.SYSTEM_PROMPT) + len(stable_prefix)) // 4
    logger.debug("Tick %s: stable_prefix=%d chars, n_keep=%d",
                 tick_id, len(stable_prefix), _n_keep)

    return _Round(
        tick_id=tick_id, turn_context=turn_context, groups=groups, emotional_deltas=emotional_deltas,
        memory_bundles=memory_bundles, stable_prefix=stable_prefix, n_keep=_n_keep,
        addressee_id=turn_addressee, start=start,
    )


def _queue_bundle(queue: dict[str, MemoryBundle], agent_id: str, bundle: MemoryBundle) -> None:
    """Put an NPC's retrieved memories in the reminding queue, keeping what is already queued for it.

    Recognition and valence conditioning queue remindings earlier in the same tick; a plain assignment here used
    to overwrite them, so an NPC that recognised a newcomer lost that recall whenever it was also retrieved for.
    """
    existing = queue.get(agent_id)
    if existing is None:
        queue[agent_id] = bundle
        return
    existing.recent.extend(bundle.recent)
    existing.summaries.extend(bundle.summaries)
    existing.expandable_refs.extend(bundle.expandable_refs)
    existing.lore_hits.extend(bundle.lore_hits)


def _event_memory_text(event: Any, active_npc_ids: list[str]) -> str:
    """What an NPC's memory of a perceived event says, or "" for none.

    A `_speech` event is stored as the line (event_kinds.describe: "Lydia said to Ken: ..."), not as the JSON
    envelope the game sent. The PLAYER's own `_speech` is skipped here: it is remembered once per hearer by
    _remember_player_line, so the addressee does not get it twice.
    """
    if event.event_type == "_speech" and event.parsed_data:
        if event_kinds.is_players_speech(event, active_npc_ids):
            return ""
        return event_kinds.describe(event, _accumulator._is_non_agent) or (event.raw_data or "")
    return event.raw_data or ""


async def _remember_player_line(turn_context: TurnContext, hearers: list[str], qdrant_cli: Any) -> None:
    """Write what the player said into the memory of every NPC who heard it, whether or not that NPC answers.

    The NPCs a round does not fire still heard the player, and this is what makes it recallable for them later
    (retrieval finds it when something similar comes up). Only NPCs in hearing range get it. The emotional key is
    each NPC's own reaction (its deviation from baseline after the line landed), like every memory it forms.
    """
    text = (turn_context.player_input or "").strip()
    if not text or not hearers:
        return
    speaker = _accumulator.player_name or "The player"
    ctx = turn_context.addressing_context
    faced = ctx.get("listener", "") if ctx is not None and ctx.get("speaker", "") not in turn_context.active_npc_ids else ""
    to = f" to {faced}" if faced and faced in hearers else ""
    heard = f"{speaker} said{to}: {text}"
    now = _game_clock.now()
    for agent_id in hearers:
        await qdrant_wrapper.ingest(
            client=qdrant_cli,
            text=heard,
            collection=COLLECTION_NPC_MEMORIES,
            agent_id=agent_id,
            game_ts=now,
            event_type="player_speech",
            emotional_override=_harmonic_state.get_deviation(agent_id),
            # Who was there, for retrieval's referent boost (memories of the people present rank higher).
            extra_payload={**_lineage.memory_stamp(now), "referents": [speaker, *hearers]},
        )


def _npc_signals(turn_context: TurnContext, agent_ids: list[str]) -> list[round_policy.NpcSignal]:
    """What the round policy ranks each NPC by: distance, how much its state is moving, how long it has been
    silent, and whether it is on a task. Reads live state: call under _pipeline_lock."""
    signals = []
    for agent_id in agent_ids:
        delta = _harmonic_state.get_delta(agent_id)
        buf = _accumulator._agent_buffers.get(agent_id)
        signals.append(round_policy.NpcSignal(
            agent_id=agent_id,
            distance=_accumulator.distance_to_player(agent_id),
            far_away=_accumulator.is_far_away(agent_id),
            curvature=delta.curvature if delta else 0.0,
            snap=delta.snap if delta else 0.0,
            staleness=_fire_log.staleness(agent_id),
            has_task=bool(buf and buf.active_task),
            has_wake=_wake_board.has(agent_id),
        ))
    return signals


def _addressee_group_first(groups: list[DispatchGroup], addressee_id: str | None) -> list[DispatchGroup]:
    """The groups in firing order: the one holding the addressee first, the rest in plan order (stable).

    Nobody is skipped: the others fire right after the addressee. With nobody in particular addressed the
    plan order stands.
    """
    if addressee_id is None:
        return groups
    return sorted(groups, key=lambda g: addressee_id not in g.agent_ids)


def _has_output(resp: AgentResponse) -> bool:
    """True when Falcon has something to deliver for this NPC: a line, a command, or a dial change."""
    if resp.utterance or resp.utterance_key or resp.acts or resp.actions:
        return True
    deltas = resp.actor_value_deltas
    return deltas is not None and any(v is not None for v in deltas.model_dump().values())


async def _send_frame(emit: FrameSink | None, frame: TurnResponse) -> FrameSink | None:
    """Hand a frame to the sink. Returns the sink to keep using, or None once it has failed."""
    if emit is None:
        return None
    try:
        await emit(frame)
        return emit
    except Exception as exc:  # the link is gone: the round still has to finish its bookkeeping
        logger.warning("Frame for tick %s could not be delivered (%s); the rest of the round is not sent",
                       frame.tick_id, exc)
        return None


async def _fire_round(rnd: _Round, emit: FrameSink | None) -> TurnResponse:
    """Phase 3: the NPCs fire one after another, the addressee first; each frame goes out as it is done.

    _pipeline_lock is taken to build a prompt (after remembering what Falcon has settled since) and to apply
    the result, and is free while the model generates.

    SPEECH FIRST: for a group of one NPC the reply is streamed, and the NPC's words go out in a frame of their own the moment they are
    complete (_deliver_early_speech), well before its dials, actions and memories are written; those follow in the usual frame.

    The player speaking again aborts the round (_abort_active_round): the generation in flight is cancelled,
    its result (if it completed in the same instant) and every NPC not yet fired are dropped, and nothing of
    an aborted generation is recorded, except a line that had already been SAID (_settle_early). The NPCs that did not fire keep what
    they had not been shown. A round that sent no frame still sends the one empty `final` frame, so Falcon lets go of the held input.
    """
    global _active_round
    ctx = rnd.turn_context
    all_responses: list[AgentResponse] = []
    gen_results: list[GenerateResult | None] = []
    rnd.sink, rnd.sent = emit, 0
    last_index = len(rnd.groups) - 1
    _active_round = rnd
    try:
        for index, group in enumerate(rnd.groups):
            if rnd.aborted:
                break
            async with _pipeline_lock:
                await _commit_lines(wait=False)  # what Falcon settled meanwhile belongs in this prompt
                messages, allowed, shown = _build_group_messages(
                    group, ctx, ctx.active_npc_ids, rnd.emotional_deltas, rnd.memory_bundles,
                    rnd.stable_prefix, rnd.addressee_id, round_lines=list(rnd.said), idle=rnd.idle)
                rnd.shown_upto.update(shown["upto"])
                rnd.shown_wakes.update(shown["wakes"])
            early_tasks: list[asyncio.Task] = []

            def on_speech(agent_id: str, words: str, _group: DispatchGroup = group) -> None:
                early_tasks.append(asyncio.create_task(_deliver_early_speech(rnd, _group, agent_id, words)))

            streaming = STREAM_SPEECH and rnd.sink is not None and len(group.agents) == 1 and group.agents[0].tier < 3
            # The model call runs as its own task so an abort can cancel exactly it (and so close the
            # connection to the model server) without cancelling this coroutine.
            rnd.generating = asyncio.create_task(_generate_group(
                group, messages, allowed, ctx, ctx.active_npc_ids, rnd.addressee_id, n_keep=rnd.n_keep,
                idle=rnd.idle, on_speech=on_speech if streaming else None))
            try:
                responses, result = await rnd.generating
            except asyncio.CancelledError:
                if not rnd.aborted:
                    raise  # this round itself was cancelled (shutdown), not aborted by the player
                if early_tasks:
                    await asyncio.gather(*early_tasks, return_exceptions=True)
                await _settle_early(rnd, group)
                break
            finally:
                rnd.generating = None
            if early_tasks:
                await asyncio.gather(*early_tasks, return_exceptions=True)   # the early frame is out before the rest follows
            if rnd.aborted:
                await _settle_early(rnd, group)
                break  # it finished in the instant the player spoke: an aborted generation records nothing more

            spoken_early = [a for a in group.agent_ids if a in rnd.early]
            for resp in responses:
                if resp.agent_id in rnd.early:      # what was said, said or gated, stands (the emotional adoption reads it)
                    resp.utterance, resp.utterance_key = rnd.early[resp.agent_id], None
            async with _pipeline_lock:
                if rnd.idle:
                    _gate_idle_speech(rnd, [r for r in responses if r.agent_id not in rnd.early])
                await _apply_group(rnd, group, responses, result)
                if result is not None or spoken_early:
                    rnd.fired.update(group.agent_ids)
                    for scheduled in group.agents:
                        _fire_log.mark(scheduled.agent_id)
                        # The NPC has now been shown what its prompt held. A Tier 3 stub shows no events at all, so it has
                        # seen none: they wait for a fuller turn. An aborted or failed generation never gets here.
                        if scheduled.tier < 3:
                            _accumulator.ledger.mark_seen(scheduled.agent_id, rnd.shown_upto[scheduled.agent_id])
                            # The wakes it was shown are answered; ones posted since (or a stub's) stay pending.
                            _wake_board.clear(scheduled.agent_id, rnd.shown_wakes.get(scheduled.agent_id, []))
            all_responses.extend(responses)
            gen_results.append(result)

            # Deliver now, so the next NPC's generation does not delay this one. A group with nothing to
            # deliver sends no frame: an empty frame after real ones is against Falcon's contract. A line already sent
            # early is not sent again: this frame is the rest of the reply.
            out = [r.model_copy(update={"utterance": None, "utterance_key": None}) if r.agent_id in rnd.early else r for r in responses]
            if rnd.sink is not None and any(_has_output(r) for r in out):
                rnd.sink = await _send_frame(rnd.sink, TurnResponse(
                    tick_id=rnd.tick_id, turn_id=rnd.turn_id, responses=out,
                    processing_time_ms=int((time.monotonic() - rnd.start) * 1000),
                    model_used=_model_used([result]), llm_timings=_aggregate_timings([result]),
                    final=index == last_index))
                rnd.sent += 1
                logger.info("Tick %s: sent frame %d/%d (%s)", rnd.tick_id, index + 1, len(rnd.groups),
                            group.label)
    finally:
        if _active_round is rnd:
            _active_round = None

    if emit is not None and rnd.sent == 0 and not rnd.idle:
        # Nobody had anything to deliver (or the round was aborted first): say so once, which also lets
        # Falcon release the held input. (An idle round holds no input: it says nothing when it has nothing.)
        await _send_frame(rnd.sink, TurnResponse(
            tick_id=rnd.tick_id, turn_id=rnd.turn_id, responses=[],
            processing_time_ms=int((time.monotonic() - rnd.start) * 1000),
            model_used=_model_used(gen_results), final=True))

    async with _pipeline_lock:
        return _finish_round(rnd, all_responses, gen_results)


def _model_used(results: list[GenerateResult | None]) -> str:
    """"error" when every call that was made failed; "none" when no call was made (an aborted round)."""
    if not results:
        return "none"
    return "error" if all(r is None for r in results) else "llama.cpp"


# ---------------------------------------------------------------------------
# Idle rounds: news and nobody has spoken (progeny/src/idle.py)
# ---------------------------------------------------------------------------

def _npc_distance(a: str, b: str) -> float | None:
    """Game units between two NPCs per the latest scene poll, or None (no poll, or one of them is not in it)."""
    scene = _accumulator.scene
    if scene is None:
        return None
    where = {n.name: (n.x, n.y, n.z) for n in scene.npcs}
    if a not in where or b not in where:
        return None
    return math.dist(where[a], where[b])


# News that still earns an NPC a turn when the player is out of its range: danger (it may act), a line another NPC said TO it (a
# conversation among NPCs goes on without the player: the answer is allowed, see _is_conversation) and the arrival of the one it is sent to.
UNHEARD_KEEP = closing_line.DANGER_KINDS | frozenset({"spoken_to", "errand_target_near"})


def _speaks_in_range(agent_id: str) -> bool:
    """May this NPC be heard speaking by the player: within idle.SPEAK_RANGE_UNITS by the scene poll? True with no limit or no poll."""
    if idle.SPEAK_RANGE_UNITS <= 0:
        return True
    near = _accumulator.within_range_of_player(agent_id, idle.SPEAK_RANGE_UNITS)
    return True if near is None else near


def _has_listener(agent_id: str, active: list[str]) -> bool:
    """Is the player or another NPC in earshot of this NPC? (progeny/src/idle.py has the rule.)"""
    return idle.has_listener(agent_id, active, _accumulator.is_far_away, _npc_distance)


def _is_conversation(rnd: _Round, resp: AgentResponse) -> bool:
    """Is this line NPC to NPC: said to one by name (or a `Talk` target) who is within earshot of the speaker, or the answer to a line
    one said to it? Such a line is delivered even when the player is out of range (Ken, 2026-12-25: NPCs may talk without him when they
    are actually communicating, not just muttering; "go and tell Hilde" has to work). Distances are the scene poll's; an unknown one is no."""
    speaker = resp.agent_id
    def near(other: str) -> bool:
        d = _npc_distance(speaker, other)
        return d is not None and d <= idle.EARSHOT_UNITS
    if any(near(listener) for listener in _addressed_listeners(rnd, resp)):
        return True
    return any(w.kind == "spoken_to" and near(w.subject) for w in _wake_board.pending(speaker))


def _gate_idle_speech(rnd: _Round, responses: list[AgentResponse]) -> None:
    """Drop the lines of an idle round nobody would hear or the floor does not allow. Runs under _pipeline_lock.

    Only SPEECH is gated (Ken, 2026-12-19): an NPC with nobody listening, or one in a round that began while the floor
    was not free, may still act and change its dials; what it would have said is dropped and logged. The floor is read
    once, when the round began: after that the round's own lines hold it, and the NPCs of one round answer one another.
    """
    for resp in responses:
        if not resp.utterance:
            continue
        if not rnd.speech_allowed:
            why = "the speech floor was not free"
        elif not _speaks_in_range(resp.agent_id) and not _is_conversation(rnd, resp):
            why = "beyond %d units of the player, and not said to an NPC in earshot" % idle.SPEAK_RANGE_UNITS
        elif not _has_listener(resp.agent_id, rnd.turn_context.active_npc_ids):
            why = "nobody is listening"
        else:
            continue
        logger.info("Idle line by %s dropped (%s): %.60s", resp.agent_id, why, resp.utterance)
        resp.utterance = None
        resp.utterance_key = None


def _addressed_listeners(rnd: _Round, resp: AgentResponse) -> list[str]:
    """The NPCs (present, not absent) the line is aimed at BY NAME: a `Talk` target, or a name as its vocative."""
    if not resp.utterance:
        return []
    talk_targets = [target for command, target in _effector_calls(resp) if command == "Talk"]
    absent = _accumulator.absent_npcs()
    here = [n for n in rnd.turn_context.active_npc_ids if n not in absent]
    return wakes.addressed_npcs(resp.utterance, talk_targets, resp.agent_id, here)


def _spontaneous_hearers(rnd: _Round, resp: AgentResponse, addressed: list[str]) -> list[str]:
    """Who hears a line nobody was addressed in (Ken, 2026-12-19: spontaneous speech is treated like a player's, so a group can
    carry a conversation). Only an IDLE round's line counts: an NPC's answer to the player in a player round wakes no one else.
    The hearers are the present NPCs near the speaker (idle.hearers_of); the speaker and the absent are never among them."""
    if not rnd.idle or not idle.OVERHEAR or not resp.utterance or addressed:
        return []
    here = [n for n in rnd.turn_context.active_npc_ids if n not in _accumulator.absent_npcs()]
    return idle.hearers_of(resp.agent_id, here, _accumulator.is_far_away, _npc_distance)


def _wake_hearers(rnd: _Round, resp: AgentResponse, hearers: list[str]) -> None:
    """Wake each hearer of a spontaneous line with the line, the speaker NAMED (\"Hulda said: ...\"): the idle framing plus a wake,
    not the player slot, which made NPCs answer the speaker as if she were the player (measured). It makes a hearer eligible for
    an idle round and owes it no answer (that is the named listener's wake). The line is remembered either way. Like the named
    hand-off it stops after idle.CHAIN_MAX in a row with no player line and no new event between."""
    global _idle_chain
    if not hearers:
        return
    if idle.CHAIN_MAX > 0 and _idle_chain >= idle.CHAIN_MAX:
        logger.info("Line by %s not passed to %s as a wake: %d idle hand-offs in a row", resp.agent_id, hearers, _idle_chain)
        return
    text = event_kinds.clip(f'{resp.agent_id} said: "{resp.utterance}"')
    for hearer in hearers:
        _wake_board.post(hearer, "heard", resp.agent_id, text)
        logger.info("Wake: %s <- heard (%s): %.80s", hearer, resp.agent_id, text)
    _idle_chain += 1


def _wake_named_listeners(rnd: _Round, resp: AgentResponse, listeners: list[str] | None = None) -> None:
    """An NPC's line aimed at another NPC BY NAME wakes that NPC with the line itself (Ken, 2026-12-19).

    The words are in the listener's own block as `wake` ("Hulda said to you: ..."), not only in the shared scene: with a
    player's line in the prompt the shared scene is easy to overlook (measured), and a wake is what an NPC is built to
    react to. If it fires later in this round it sees it; if not, it is eligible for the next idle round. In an idle round
    this stops after idle.CHAIN_MAX hand-offs in a row with no player line and no new event between (the line is still
    heard by whoever fires after it in the same round).
    """
    global _idle_chain
    if not resp.utterance:
        return
    if listeners is None:  # `_apply_group` finds them once and passes them in
        listeners = _addressed_listeners(rnd, resp)
    if not listeners:
        return
    if rnd.idle and idle.CHAIN_MAX > 0 and _idle_chain >= idle.CHAIN_MAX:
        logger.info("Named-listener hand-off from %s to %s not made: %d idle hand-offs in a row",
                    resp.agent_id, listeners, _idle_chain)
        return
    now = time.monotonic()
    _prune_recent(_recent_directed)  # keep the table small
    for listener in listeners:
        text = event_kinds.clip(f'{resp.agent_id} said to you: "{resp.utterance}"')
        _wake_board.post(listener, "spoken_to", resp.agent_id, text)
        _recent_directed[(resp.agent_id, listener)] = now
        logger.info("Wake: %s <- spoken_to (%s): %.80s", listener, resp.agent_id, text)
    if rnd.idle:
        _idle_chain += 1


def _note_npc_speech() -> None:
    """An NPC spoke (a line that was delivered, or one the game reported): the heartbeat's silence starts over."""
    global _last_npc_speech
    _last_npc_speech = time.monotonic()


def _reset_heartbeat() -> None:
    global _last_npc_speech, _last_heartbeat
    _last_npc_speech = _last_heartbeat = None


def _heartbeat_due() -> bool:
    """True when nobody has spoken for idle.HEARTBEAT_SECONDS and no heartbeat was given in that time.

    The first look starts the clock (it returns False once), so a session does not begin with one.
    """
    global _last_npc_speech
    if idle.HEARTBEAT_SECONDS <= 0 or not _accumulator.present_npc_ids():
        return False
    now = time.monotonic()
    if _last_npc_speech is None:
        _last_npc_speech = now
        return False
    return now - max(_last_npc_speech, _last_heartbeat or 0.0) >= idle.HEARTBEAT_SECONDS


def _is_answerer(agent_id: str) -> bool:
    """Has another NPC addressed this one (a `spoken_to` wake it would be shown)? It is owed an answer turn."""
    return any(w.kind == "spoken_to" and not w.silent and w.text for w in _wake_board.pending(agent_id))


def _idle_candidates() -> list[str]:
    """The NPCs an idle round could fire now: present, holding news they would be SHOWN, and not fired just now.

    An NPC another NPC has spoken to is owed an answer (Ken, 2026-12-19): it does not wait out its cooldown.
    """
    out = []
    for agent_id in _accumulator.present_npc_ids():          # an NPC the game no longer lists is not here to be woken
        if not _wake_board.has_news(agent_id):
            continue
        if not _speaks_in_range(agent_id):
            # The player cannot hear it, so its chatter is never delivered (2026-12-25: 96 of 119 idle calls were arrivals, departures and
            # overheard lines of NPCs out of range, all dropped after the model had been asked). Danger still earns a turn: it may act.
            _wake_board.discard_news_except(agent_id, UNHEARD_KEEP)
            if not _wake_board.has_news(agent_id):
                continue
        since = _fire_log.since(agent_id)
        if since is not None and since < idle.NPC_COOLDOWN_SECONDS and not _is_answerer(agent_id):
            continue
        out.append(agent_id)
    return out


def _kick_idle() -> None:
    """Start the idle worker if there is somewhere to send its lines, something to react to and no worker running."""
    global _idle_task
    if not idle.ENABLED or _idle_sink is None:
        return
    if _idle_task is not None and not _idle_task.done():
        return
    if not _idle_candidates() and not _heartbeat_due():
        return
    _idle_task = asyncio.get_running_loop().create_task(_idle_worker())


async def _idle_worker() -> None:
    """Fire idle rounds while there is news: a pause first (one event's reasons arrive together), then a round, then a
    cooldown. It ends when nobody is eligible; the next tick that finds someone starts it again."""
    global _idle_task
    try:
        pause = idle.ANSWER_PAUSE_SECONDS if any(_is_answerer(a) for a in _idle_candidates()) else idle.PAUSE_SECONDS
        while _idle_sink is not None:
            await asyncio.sleep(pause)
            async with _round_lock:
                await _play_idle_round()
            candidates = _idle_candidates()
            if not candidates and not _heartbeat_due():
                break
            # An NPC that was spoken to answers after a beat, not after the whole cooldown: it is a conversation.
            pause = idle.ANSWER_PAUSE_SECONDS if any(_is_answerer(a) for a in candidates) else idle.COOLDOWN_SECONDS
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Idle worker failed")
    finally:
        if _idle_task is asyncio.current_task():
            _idle_task = None


async def _play_idle_round() -> bool:
    """One idle round, under _round_lock. True when it fired anyone."""
    sink = _idle_sink
    if sink is None or _players_waiting:
        return False  # no link, or a player's line is next: its round answers the same NPCs
    async with _pipeline_lock:
        await _commit_lines(wait=False)
        rnd = _prepare_idle_round()
    if rnd is None:
        return False
    await _fire_round(rnd, sink)
    return True


def _idle_context() -> TurnContext:
    """The scene as an idle round's prompts need it: no player line, no tick of its own. Call under _pipeline_lock."""
    buffers: dict[str, AgentBuffer] = {}
    for agent_id, buf in _accumulator._agent_buffers.items():
        snap = AgentBuffer(agent_id=agent_id)
        snap.memory = buf.memory          # shared: its history persists across rounds
        snap.active_task = buf.active_task
        buffers[agent_id] = snap          # events stay empty: what an NPC has not seen comes from the narrative ledger
    return TurnContext(
        player_input="", agent_buffers=buffers, active_npc_ids=_accumulator.present_npc_ids(),
        world_events=[], session_events=[], group_memory=_accumulator._group_memory,
        situation=_accumulator.situation(), player=_accumulator.player_frame(),
        location=_accumulator.current_location)


def _prepare_idle_round() -> _Round | None:
    """Choose who fires and build the round, or None when nobody should. Call under _pipeline_lock.

    The same policy as a player's round picks among the NPCs holding news (no addressee): the best ROUND_SIZE by priority.
    An NPC with a reason to speak is not a stub: a Tier 3 block shows no wakes, so it is raised to Tier 2.
    """
    global _last_heartbeat
    candidates = _idle_candidates()
    if _own_lines.pending():
        # Lines this server handed to Falcon are still waiting or playing (Falcon calls the floor busy only once the GAME takes a
        # line, so it can read "free" meanwhile). A round about news or a heartbeat waits for them; an NPC that was spoken to may
        # still answer, as in any conversation, and its line queues behind.
        candidates = [a for a in candidates if _is_answerer(a)]
        if not candidates:
            return None
    heartbeat = not candidates
    if heartbeat and not _heartbeat_due():
        return None
    ctx = _idle_context()
    roster = _scheduler.schedule(ctx.active_npc_ids, npc_info=_build_schedule_info(ctx), player_position=None,
                                 apply_cadence=False)
    if heartbeat:
        # Nothing has happened and nobody has spoken for a while: one NPC, the best the policy ranks that is not just
        # off a turn, is asked whether anything moves it. No news; silence is the default.
        resting = []
        for a in roster:
            since = _fire_log.since(a.agent_id)
            if (since is None or since >= idle.NPC_COOLDOWN_SECONDS) and _speaks_in_range(a.agent_id):   # one who cannot be heard has no turn to spend
                resting.append(a.agent_id)
        by_id = {a.agent_id: a for a in roster if a.agent_id in resting}
        chosen = round_policy.choose(_npc_signals(ctx, list(by_id)), None, size=1)
        if not chosen:
            _last_heartbeat = time.monotonic()   # nobody can take it (all just fired, or out of the player's range): not again at once
            return None
        _last_heartbeat = time.monotonic()
    else:
        by_id = {a.agent_id: a for a in roster if a.agent_id in candidates}
        # Those another NPC spoke to fire first, whatever the round size: they are owed an answer. The rest fill the
        # places that are left, best first, as in a player's round.
        owed = round_policy.choose(_npc_signals(ctx, [a for a in by_id if _is_answerer(a)]), None, size=0)
        room = round_policy.ROUND_SIZE - len(owed)
        others = [a for a in by_id if a not in owed]
        rest = round_policy.choose(_npc_signals(ctx, others), None, size=room) if (room > 0 or round_policy.ROUND_SIZE <= 0) else []
        chosen = owed + rest
        if not chosen:
            return None
    fire_roster = [dc_replace(by_id[a], tier=min(by_id[a].tier, 2)) for a in chosen]
    groups = _scheduler.plan_dispatch(fire_roster)
    emotional_deltas = {a.agent_id: _harmonic_state.get_delta(a.agent_id) for a in fire_roster}
    stable_prefix = prompt_formatter.build_shared_prefix(
        ctx, ctx.active_npc_ids, _fact_pool, prompt_formatter._urgency(emotional_deltas))
    logger.info("Idle round of %d (%s): %s", len(chosen),
                "heartbeat: %.0f s of silence" % idle.HEARTBEAT_SECONDS if heartbeat else f"{len(candidates)} holding news", chosen)
    return _Round(
        tick_id=uuid4(), turn_context=ctx, groups=groups, emotional_deltas=emotional_deltas, memory_bundles={},
        stable_prefix=stable_prefix, n_keep=(len(prompt_formatter.SYSTEM_PROMPT) + len(stable_prefix)) // 4,
        addressee_id=None, start=time.monotonic(), idle=True, speech_allowed=_speech_floor.can_speak)


async def _apply_speech(rnd: _Round, resp: AgentResponse, deferred: bool, response_ts: float) -> None:
    """What one NPC's line changes (registered, remembered, heard, answered): the speech half of _apply_group, under _pipeline_lock.

    Run once per line: right after the generation, or, when the line went out EARLY (see _deliver_early_speech), at that moment.
    """
    ctx = rnd.turn_context
    # Said to an NPC by name, or to nobody in particular? An idle round's line of the second kind is heard by those near.
    addressed = _addressed_listeners(rnd, resp)
    heard_by = _spontaneous_hearers(rnd, resp, addressed)
    if deferred:
        _own_lines.register(
            rnd.turn_id, resp.agent_id, resp.utterance, game_ts=response_ts,
            listeners=tuple(ctx.active_npc_ids), heard_by=tuple(heard_by),
            felt=_felt_vector(_harmonic_state, resp.agent_id))
    else:
        _accumulator.record_agent_output(
            resp.agent_id, resp.utterance, harmonic_state=_harmonic_state)
        key = await _write_utterance_memory(resp.agent_id, resp.utterance, response_ts)
        if key:
            resp.utterance_key = key
        await _remember_heard_line(resp.agent_id, resp.utterance, heard_by, response_ts)
    # The NPCs fired after this one hear it now (Ken, 2026-12-19: a conversation, not serial monologues), whether or
    # not Falcon has settled it: a deferred line is not in the shared timeline yet, and a crisis hides the timeline.
    rnd.said.append({"role": resp.agent_id, "content": resp.utterance})
    _note_npc_speech()
    _recent_spoken[_line_key(resp.agent_id, resp.utterance)] = time.monotonic()
    _prune_recent(_recent_spoken)
    _wake_named_listeners(rnd, resp, addressed)
    _wake_hearers(rnd, resp, heard_by)


async def _deliver_early_speech(rnd: _Round, group: DispatchGroup, agent_id: str, text: str) -> None:
    """An NPC's words are complete while the rest of its reply is still being written: say them now (Ken, 2026-12-25).

    The same steps the line would take after the whole reply (the one-sentence cut, the idle gate, _apply_speech), then ONE frame
    with only the words and `final=False`; the reply's remainder (actions, dials, harmonics, memories) follows as an ordinary frame
    with no words in it, and the round's bookkeeping runs as before. A line the gate drops is dropped for good (recorded in
    `rnd.early` as None). Nothing here may fail the reply: whatever goes wrong, the reply is handled whole.
    """
    try:
        async with _pipeline_lock:
            if rnd.aborted or agent_id in rnd.early or rnd.sink is None:
                return
            words = text.strip()
            limited = (frozenset(group.agent_ids) if rnd.idle else
                       _one_sentence_ids(group, rnd.turn_context, rnd.addressee_id, rnd.turn_context.active_npc_ids))
            if agent_id in limited:
                words = response_expander.first_sentence(words)
            resp = AgentResponse(agent_id=agent_id, utterance=words or None)
            if rnd.idle:
                _gate_idle_speech(rnd, [resp])
            rnd.early[agent_id] = resp.utterance
            if not resp.utterance:
                return
            deferred = _speech_floor.link_up and _speech_floor.known
            await _apply_speech(rnd, resp, deferred, _game_clock.now())
            if not deferred:
                await _propagate_disclosures([resp], rnd.turn_context.active_npc_ids)
            rnd.sink = await _send_frame(rnd.sink, TurnResponse(
                tick_id=rnd.tick_id, turn_id=rnd.turn_id, responses=[resp],
                processing_time_ms=int((time.monotonic() - rnd.start) * 1000), model_used="llama.cpp", final=False))
            rnd.sent += 1
            logger.info("Tick %s: speech of %s sent early, before the rest of its reply (%s)", rnd.tick_id, agent_id, group.label)
    except Exception:
        logger.exception("Early speech of %s failed (ignored: the reply is handled whole)", agent_id)


async def _settle_early(rnd: _Round, group: DispatchGroup) -> None:
    """A round aborted after an NPC's line had gone out: that line WAS said, so the NPC has fired, was shown its prompt and has answered
    its wakes, exactly as if the reply had finished (what the aborted tail would have set is lost, as an aborted reply always is)."""
    async with _pipeline_lock:
        for scheduled in group.agents:
            if rnd.early.get(scheduled.agent_id) is None:
                continue
            rnd.fired.add(scheduled.agent_id)
            _fire_log.mark(scheduled.agent_id)
            if scheduled.tier < 3:
                _accumulator.ledger.mark_seen(scheduled.agent_id, rnd.shown_upto[scheduled.agent_id])
                _wake_board.clear(scheduled.agent_id, rnd.shown_wakes.get(scheduled.agent_id, []))


async def _apply_group(rnd: _Round, group: DispatchGroup, responses: list[AgentResponse],
                       gen_result: GenerateResult | None) -> None:
    """What one NPC's (or one batch's) result changes. Runs under _pipeline_lock, right after the generation."""
    ctx = rnd.turn_context

    # Per-agent certainty from the token logprobs: the model's genuine uncertainty about each NPC feeds
    # back into the harmonic buffer (residual axis modulation) and scales the LLM harmonics blend
    # (uncertain -> defer to the mechanical pipeline).
    group_certainty: dict[str, float] = {}
    if gen_result is not None:
        group_certainty = compute_certainty(gen_result.token_logprobs, group.agent_ids)
        for agent_id, cert in group_certainty.items():
            _harmonic_state.set_certainty(agent_id, cert)
            _event_log.log_certainty(agent_id, cert)
        if any(c < 0.9 for c in group_certainty.values()):
            logger.info(
                "Uncertainty feedback for group %s: %s",
                group.label, {k: round(v, 3) for k, v in group_certainty.items()},
            )

    # What the NPCs said. When Falcon is reporting (link up and the floor announced) a line is only INTENDED
    # here: it is registered, and remembered later as far as Falcon says it was spoken (see _commit_lines).
    # When nothing reports playback there is no one to settle it, and it is remembered now, as it always
    # was, with its Qdrant key for keys-over-wire.
    deferred = _speech_floor.link_up and _speech_floor.known

    # One game-clock reading stamps every response written for this group.
    response_ts = _game_clock.now()
    for resp in responses:
        if resp.utterance and resp.agent_id not in rnd.early:    # a line that went out early was applied then
            await _apply_speech(rnd, resp, deferred, response_ts)

        _scheduler.record_action(resp.agent_id)
        # Extract SetCurrentTask (from acts, or legacy actions) -> persist as active_task
        for command, target in _effector_calls(resp):
            if command == "SetCurrentTask":
                buf = _accumulator._agent_buffers.get(resp.agent_id)
                if buf:
                    buf.active_task = target
                    logger.info(
                        "Agent %s task: %s",
                        resp.agent_id,
                        buf.active_task or "(cleared)",
                    )

    # Phase 6e: propagate introductions — an NPC speaking to someone it has not
    # met reciprocally de-strangers them (hearsay + telling memories + a
    # symbolic identity fact), closing the acquaintance loop for both parties.
    # (A deferred line does this when it is committed, as far as it was spoken.)
    if not deferred:
        await _propagate_disclosures([r for r in responses if r.agent_id not in rnd.early], ctx.active_npc_ids)

    # Emotional adoption: agent's own words shift its state (bidirectional pipeline)
    outbound_deltas = emotional_delta.process_outbound(responses, _harmonic_state)

    # Two-pass emotional evaluation — Pass 2: LLM contextual correction.
    # The mechanical pipeline (Pass 1) captured the text projection — how
    # the words sounded. The LLM's updated_harmonics captures the agent's
    # contextual reaction — how those words FELT given identity, history,
    # and current state. This closes the prisoner/guard gap.
    # The LLM-evaluated vector is blended into the buffer (not replacing it).
    _apply_llm_harmonics(responses, certainty_map=group_certainty)

    # Arc compression: check snap threshold for each agent after emotional adoption.
    # If snap exceeds threshold, generate a MOD-tier arc summary from recent RAW points.
    for agent_id, delta in outbound_deltas.items():
        if _arc_compressor.should_generate_arc(delta.snap):
            try:
                await _arc_compressor.generate_arc_summary(
                    agent_id=agent_id,
                    arc_start_ts=0.0,  # TODO: track arc start per agent
                    arc_end_ts=delta.semagram[0] if delta.semagram else 0.0,
                    semantic_vector=delta.semagram,  # 15d used as placeholder
                    emotional_vector=delta.semagram,
                    game_ts=_game_clock.now(),
                )
            except Exception as exc:
                logger.warning("Arc compression failed for %s (non-fatal): %s", agent_id, exc)

    # Event log: record the behavioral output applied this turn.
    for resp in responses:
        _event_log.log_action(
            resp.agent_id, resp.actor_value_deltas, resp.actions,
            tick_id=str(rnd.tick_id),
        )


def _finish_round(rnd: _Round, all_responses: list[AgentResponse],
                  gen_results: list[GenerateResult | None]) -> TurnResponse:
    """The end of a round, under _pipeline_lock: slide the memory windows, checkpoint, and sum it up.

    The windows slide here and not after each NPC: sliding re-compresses the shared history, which is part
    of the stable prompt layer, and that layer must stay byte-identical across the round for prefix reuse.
    """
    ctx = rnd.turn_context

    # Slide memory windows — compress overflow after new entries recorded
    for agent_id in ctx.active_npc_ids:
        buf = _accumulator._agent_buffers.get(agent_id)
        if buf:
            slide_window(buf.memory)
    # Slide the group timeline through the same compression pipeline
    slide_window(_accumulator._group_memory)

    # Post-turn HarmonicState checkpoint — the exact-reconstruction anchor for replay (and the compaction
    # handle). Cadence via EVENT_LOG_CHECKPOINT_EVERY.
    global _turn_counter
    _turn_counter += 1
    every = settings.event_log.checkpoint_every_ticks
    if every > 0 and _turn_counter % every == 0:
        # Cool every buffer to a single instant so the snapshot is uniform in
        # time; log that instant as the checkpoint's `now` so replay cools idle
        # agents forward to exactly this point (deterministic reconstruction).
        ckpt_now = time.monotonic()
        _harmonic_state.cool_all(ckpt_now)
        _event_log.log_checkpoint(
            _harmonic_state.snapshot(), now=ckpt_now, tick_id=str(rnd.tick_id))

    elapsed_ms = int((time.monotonic() - rnd.start) * 1000)
    timings = _aggregate_timings(gen_results)

    # Advance the dopamine experience counter for all active goals.
    # Experience units = total tokens this tick; density = tokens/minute for this tick.
    _tick_units = float(timings.prompt_tokens + timings.generated_tokens)
    _tick_elapsed_min = max(elapsed_ms / 60000.0, 0.01)
    _tick_density = _tick_units / _tick_elapsed_min
    _goal_pool.accumulate_experience(units=_tick_units, density=_tick_density)

    logger.info(
        "Tick %s: turn complete in %dms, %d responses across %d groups "
        "(prompt: %d tok/%.0fms, gen: %d tok/%.0fms, cached: %d tok)",
        rnd.tick_id, elapsed_ms, len(all_responses), len(rnd.groups),
        timings.prompt_tokens, timings.prompt_ms,
        timings.generated_tokens, timings.generation_ms,
        timings.cache_tokens,
    )

    # The addressee first, as the groups already fired (the others keep their order).
    return TurnResponse(
        tick_id=rnd.tick_id,
        turn_id=rnd.turn_id,
        responses=_addressee_first(all_responses, rnd.addressee_id),
        processing_time_ms=elapsed_ms,
        model_used=_model_used(gen_results),
        llm_timings=timings,
    )


# ---------------------------------------------------------------------------
# The NPCs' own lines: remembered as far as they were spoken
# ---------------------------------------------------------------------------

async def _write_utterance_memory(agent_id: str, text: str, game_ts: float) -> str | None:
    """Write an NPC's utterance to the Qdrant memory collection. Returns its point id, or None.

    Non-fatal: without a Qdrant client or on an error the line is simply not stored.
    """
    try:
        qdrant_cli = progeny_qdrant.get_client()
    except RuntimeError:
        return None
    try:
        return await qdrant_wrapper.ingest(
            client=qdrant_cli,
            text=text,
            collection=COLLECTION_NPC_MEMORIES,
            agent_id=agent_id,
            # LLM output has no clock of its own: stamp it with the game
            # time of the turn that produced it (wall_ts is kept separately).
            game_ts=game_ts,
            event_type="response",
            extra_payload=_lineage.memory_stamp(game_ts),
        )
    except Exception as exc:
        logger.warning("Utterance write failed for %s (non-fatal): %s", agent_id, exc)
        return None


async def _commit_lines(wait: bool) -> None:
    """Remember the lines Falcon has settled, as far as they were spoken. Runs under the pipeline lock.

    A line that was played is remembered whole, a cut-off line only up to what was spoken, and a line that was
    never spoken, or whose fate is unknown, not at all: an NPC may then say it again, which is the way Ken wants
    an interruption to fail (2026-12-18). Commits happen in the order the lines were said and stop at the first
    one still waiting for its settlement.

    `wait` is True right before a turn's prompt is built. Anything still pending then is settled by the player
    speaking, whose settlement may trail the tick by up to Falcon's 0.2 s poll, so wait a moment for it; what is
    still pending after that is unknown. Without `wait` only lines long past their estimated end are given up.
    """
    if wait:
        if _own_lines.pending():
            if _speech_floor.link_up:
                await _own_lines.wait_resolved(SETTLE_WAIT_SECONDS)
            _own_lines.give_up("no settlement before the next turn")
    else:
        _own_lines.expire_stale()

    for line in _own_lines.take_committable():
        text = line.committed_text
        if not text:
            logger.info("Line by %s not remembered (%s): %.60s", line.agent_id, line.status, line.text)
            continue
        if line.status != "played":
            logger.info("Line by %s remembered only as far as it was spoken: %.60s", line.agent_id, text)
        # A cut-off line ends in a dash in the history and the shared timeline (everyone heard it stop), and its
        # speaker alone keeps a private note of what it had still to say. The Qdrant memory has the plain words.
        shown = text + CUT_OFF_MARK if line.status == "cut_off" else text
        _accumulator.record_agent_output(line.agent_id, shown, felt=line.felt, unsaid=line.unsaid)
        await _write_utterance_memory(line.agent_id, text, line.game_ts)
        # A line said to nobody in particular was heard by those near: they remember it as far as it was spoken (it cut off
        # ends in the dash for them too).
        await _remember_heard_line(line.agent_id, text, list(line.heard_by), line.game_ts, shown=shown)
        await _propagate_disclosures(
            [AgentResponse(agent_id=line.agent_id, utterance=text)], list(line.listeners))



# ---------------------------------------------------------------------------
# WebSocket channel — persistent Falcon↔Progeny link
# ---------------------------------------------------------------------------

@router.websocket("/ws")
async def ws_channel(websocket: WebSocket) -> None:
    """Persistent bidirectional channel for Falcon tick delivery and response return.

    Falcon sends tick frames, Progeny processes through the same ingest()
    pipeline and sends response frames back when ready. No HTTP round-trip
    per tick — events and responses flow independently.

    Frame format (JSON):
        Falcon→Progeny:  {"type": "tick", "data": <TickPackage>}
                          {"type": "floor", "data": <FloorState>}            (speech floor, on every change)
                          {"type": "settlement", "data": <LineSettlement>}   (what became of a line; an estimate)
        Progeny→Falcon:  {"type": "ack", "data": <AckResponse>}
                          {"type": "turn_response", "data": <TurnResponse>}  (`final=False` when more frames
                                                                         for the same tick follow)
                          {"type": "unsolicited", "data": <TurnResponse>}   (a line nobody asked for; it
                                                                         never releases a held input)
    """
    await websocket.accept()
    logger.info("Falcon WebSocket connected")
    # The speech floor is unknown until Falcon announces it (it does so once after every connect).
    _speech_floor.connected()

    async def _send_turn_frame(frame: TurnResponse) -> None:
        await websocket.send_text(json.dumps({
            "type": "turn_response",
            "data": frame.model_dump(mode="json"),
        }))
        logger.info("WS: sent turn_response (%d agents, final=%s)", len(frame.responses), frame.final)

    async def _send_unsolicited_frame(frame: TurnResponse) -> None:
        """An idle round's line: nobody asked for it, so it releases no held input and needs no tick to answer."""
        await websocket.send_text(json.dumps({
            "type": "unsolicited",
            "data": frame.model_dump(mode="json"),
        }))
        logger.info("WS: sent unsolicited (%d agents)", len(frame.responses))

    global _idle_sink
    _idle_sink = _send_unsolicited_frame  # idle rounds have somewhere to speak while the link is up

    async def _process_and_respond(pkg: TickPackage) -> None:
        """Process a tick in the background; send each result as soon as it is ready.

        Runs as a fire-and-forget task so the WebSocket receive loop
        stays responsive to pings during long LLM generation.
        A player's turn sends one `turn_response` frame per NPC while it is still working (see
        ingest_tick); a data-only tick just gets its ack.
        If Falcon disconnects while a task is in flight, the send
        raises RuntimeError — silently dropped since the client is gone.
        """
        try:
            result = await ingest_tick(pkg, emit=_send_turn_frame)
            if isinstance(result, AckResponse):
                await websocket.send_text(json.dumps({
                    "type": "ack",
                    "data": result.model_dump(mode="json"),
                }))
        except RuntimeError as exc:
            # WebSocket closed while this task was in flight — Falcon
            # disconnected during LLM generation. Response is lost but
            # Falcon will reconnect and the next turn starts fresh.
            if "websocket.close" in str(exc) or "already completed" in str(exc):
                logger.debug("WS: send dropped (socket closed) for tick %s", pkg.tick_id)
            else:
                logger.exception("WS: error processing tick %s", pkg.tick_id)
        except Exception:
            logger.exception("WS: error processing tick %s", pkg.tick_id)

    try:
        while True:
            raw = await websocket.receive_text()
            frame = json.loads(raw)

            if frame.get("type") == "heartbeat":
                await websocket.send_text(json.dumps({"type": "heartbeat"}))
                continue

            if frame.get("type") == "floor":
                _speech_floor.on_floor(frame.get("data") or {})
                continue

            if frame.get("type") == "settlement":
                settlement = _speech_floor.on_settlement(frame.get("data") or {})
                if settlement is not None:
                    _own_lines.on_settlement(settlement)
                continue

            if frame.get("type") != "tick":
                logger.warning("Unknown WS frame type: %s", frame.get("type"))
                continue

            package = TickPackage.model_validate(frame["data"])
            # Fire-and-forget: don't block the receive loop on LLM generation
            asyncio.create_task(_process_and_respond(package))
    except WebSocketDisconnect:
        logger.info("Falcon WebSocket disconnected")
    except Exception:
        logger.exception("WebSocket error")
    finally:
        # Whatever ends the link, the floor is no longer known to be current (the last report is kept).
        _speech_floor.disconnected()
        # ...and there is nowhere to send an idle line: stop the worker, and any idle round with it. (Only if this link's
        # sink is still the registered one: a newer connection has its own.)
        if _idle_sink is _send_unsolicited_frame:
            _idle_sink = None
            if _idle_task is not None and not _idle_task.done():
                _idle_task.cancel()
            _abort_active_round()


@router.get("/health")
async def health() -> dict:
    """Liveness check + LLM connectivity."""
    llm_ok = await llm_client.health_check()
    return {
        "status": "ok",
        "llm_connected": llm_ok,
        "turn_counter": _scheduler.turn_counter,
    }
