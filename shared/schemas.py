"""
Canonical data schemas for the Many-Mind Kernel.

THE CONTRACT — shared types between Falcon and Progeny.
Both services import from here. If it's not in this file,
it's not part of the interface.

Wire flow:
  SKSE → Falcon → Qdrant wrapper (write + auto-embed) → signal Progeny
  Progeny → Qdrant wrapper (write + auto-embed) → keys via HTTP → Falcon
  Falcon → Qdrant (key lookup for response text) → SKSE wire format

Both services write through the same Qdrant enrichment wrapper
(text in → auto-embed 384d semantic + 15d emotional → store → return key).
Progeny owns cognitive work: emotional deltas, retrieval, scheduling,
prompting, LLM interaction. Shared emotional projection in shared/emotional.py.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from shared.constants import EMOTIONAL_DIM


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    """
    SKSE event types from the wire protocol.

    See living doc §SKSE Wire Protocol for the full taxonomy with per-type
    data field formats. Several types are prefix-matched in HerikaServer
    (e.g. any type starting with "info" or "addnpc"); Falcon preserves the
    lowercased type verbatim and Progeny handles prefix semantics.
    """
    # --- Turn triggers (Progeny detects these in incoming TickPackage) ---
    INPUTTEXT = "inputtext"
    INPUTTEXT_S = "inputtext_s"

    # --- Response polling (Falcon-local, never reaches Progeny) ---
    REQUEST = "request"

    # --- Dialogue / speech context ---
    SPEECH = "_speech"
    CHAT = "chat"
    CHATNF = "chatnf"
    JUST_SAY = "just_say"
    FUNCRET = "funcret"

    # --- Session lifecycle ---
    INIT = "init"
    WIPE = "wipe"
    PLAYERDIED = "playerdied"
    GOODNIGHT = "goodnight"
    WAITSTART = "waitstart"
    WAITSTOP = "waitstop"

    # --- NPC registration and live stats ---
    ADDNPC = "addnpc"
    UPDATESTATS = "updatestats"
    ITEMTRANSFER = "itemtransfer"
    ENABLE_BG = "enable_bg"
    SWITCHRACE = "switchrace"

    # --- Quest events ---
    QUEST = "quest"
    QUEST_JSON = "_quest"
    UQUEST = "_uquest"
    QUESTDATA = "_questdata"
    QUESTRESET = "_questreset"

    # --- Info / world events (info* prefix in HerikaServer) ---
    INFO = "info"
    INFONPC = "infonpc"
    INFOLOC = "infoloc"
    INFOSAVE = "infosave"
    LOCATION = "location"
    DEATH = "death"
    BOOK = "book"
    CONTENTBOOK = "contentbook"

    # --- Diary ---
    DIARY = "diary"
    DIARY_NEARBY = "diary_nearby"

    # --- World data utilities (bulk /‑delimited topology loads) ---
    UTIL_LOCATION_NAME = "util_location_name"
    UTIL_FACTION_NAME = "util_faction_name"
    UTIL_LOCATION_NPC = "util_location_npc"
    NAMED_CELL = "named_cell"
    NAMED_CELL_STATIC = "named_cell_static"

    # --- Task management ---
    FORCE_CURRENT_TASK = "force_current_task"
    RECOVER_LAST_TASK = "recover_last_task"

    # --- Configuration / admin ---
    SETCONF = "setconf"
    TOGGLEMODEL = "togglemodel"

    # --- Dynamic profiles ---
    UPDATEPROFILE = "updateprofile"
    UPDATEPROFILES_BATCH_ASYNC = "updateprofiles_batch_async"
    CORE_PROFILE_ASSIGN = "core_profile_assign"

    # --- SNQE (Synthetic Narrative Quest Engine) ---
    SNQE = "snqe"

    # --- Deprecated (log + ignore) ---
    UPDATEEQUIPMENT = "updateequipment"
    UPDATEINVENTORY = "updateinventory"
    UPDATESKILLS = "updateskills"


class CompressionTier(str, Enum):
    """Memory compression tiers in Qdrant."""
    RAW = "RAW"
    MOD = "MOD"
    MAX = "MAX"
    RECON = "RECON"  # Sleep-time reconsolidated reinterpretation (derived, supersedable)


class ExtractionLevel(str, Enum):
    """How cleanly the LLM response parsed."""
    STRICT = "strict"
    REPAIRED = "repaired"
    REGEX = "regex"
    SALVAGED = "salvaged"   # truncated or malformed JSON: the complete leading fields were kept
    PLAINTEXT = "plaintext"


class PrivacyLevel(str, Enum):
    """Memory access control levels."""
    PRIVATE = "PRIVATE"
    SEMI_PRIVATE = "SEMI_PRIVATE"
    COLLECTIVE = "COLLECTIVE"
    ANONYMOUS = "ANONYMOUS"


# ---------------------------------------------------------------------------
# Structurally decoded event data models — output of event_parsers.py
# ---------------------------------------------------------------------------

class SpeechData(BaseModel):
    """
    Decoded _speech event data. JSON payload from SKSE.

    companions[] contains names of nearby NPCs — used by Progeny for
    Many-Mind scheduling (Chorus tier candidates).

    audios is the Bethesda voice file path SKSE just read for the canned
    line (e.g. `Data\\Sound\\Voice\\Dawnguard.esm\\MaleEvenToned\\...wav`).
    Present for vanilla / CHIM canned dialogue; None for LLM-mediated
    utterances and player input. Held as a typed field for future TTS
    delivery work — we'll need it to route synthesized audio at the path
    Skyrim is actually about to play.
    """
    listener: str
    speaker: str
    speech: str
    location: str
    companions: list[str] = Field(default_factory=list)
    distance: float = 0.0
    audios: Optional[str] = None


class NpcRegistration(BaseModel):
    """
    Decoded addnpc event data. @-delimited, 43+ fields.

    Sent when an NPC enters loaded cells. Contains skills (18), equipment
    (10 slots), stats (8), mods, factions, and class info.
    """
    name: str
    base: str = ""
    gender: str = ""
    race: str = ""
    refid: str = ""
    skills: dict[str, str] = Field(default_factory=dict)
    equipment: dict[str, str] = Field(default_factory=dict)
    stats: dict[str, float] = Field(default_factory=dict)
    mods: list[str] = Field(default_factory=list)
    factions: list[dict] = Field(default_factory=list)
    class_info: Optional[dict] = None


class NpcStats(BaseModel):
    """
    Decoded updatestats event data. @-delimited.

    Sent every ~3 seconds in combat or on hit.
    """
    npc_name: str
    level: int = 1
    health: float = 0.0
    health_max: float = 0.0
    magicka: float = 0.0
    magicka_max: float = 0.0
    stamina: float = 0.0
    stamina_max: float = 0.0
    scale: float = 1.0


class QuestData(BaseModel):
    """Decoded _quest event data. JSON payload."""
    form_id: str
    name: str = ""
    brief: str = ""
    stage: str = ""
    giver: str = ""
    status: str = ""


class QuestUpdate(BaseModel):
    """Decoded _uquest / _questdata event data. @-delimited."""
    form_id: str
    briefing: str = ""
    stage: str = ""


class ItemTransfer(BaseModel):
    """Decoded itemtransfer event data. Natural-language, regex-parsed."""
    source: str
    dest: str
    item_name: str
    count: int = 1


# ---------------------------------------------------------------------------
# Falcon → Progeny wire contract: TypedEvent and TickPackage
# ---------------------------------------------------------------------------

class TypedEvent(BaseModel):
    """
    A single SKSE event, structurally decoded by Falcon.

    raw_data is the verbatim data field from the wire. parsed_data is the
    structurally decoded form based on event_type (populated by
    event_parsers.py for known types; None for unrecognised types).
    Progeny does all semantic interpretation — Falcon only decodes structure.
    request_profile preserves CHIM's opaque `profile` query parameter
    (frequently an MD5-backed profile key rather than a display name).
    request_path preserves the original HTTP path (`/comm.php`,
    `/streamv2.php`, etc.) for transport compatibility and debugging.

    Turn-coupling removed: Falcon does not classify events as turn triggers.
    Progeny autonomously detects player input (inputtext/inputtext_s) among
    accumulated events and decides when to respond.
    """
    event_type: str          # Lowercased verbatim from wire
    local_ts: str
    game_ts: float
    raw_data: str
    parsed_data: Optional[dict] = None   # Type-specific structural decode
    request_profile: Optional[str] = None
    request_path: Optional[str] = None


class ScenePlayer(BaseModel):
    """The player as the in-game scene poller sees them (game units, degrees)."""
    x: float
    y: float
    z: float
    yaw: float = Field(0.0, description="Actor.GetAngleZ(), degrees. Which way zero points is unverified.")
    crosshair: Optional[str] = Field(
        None, description="Display name of the actor under the crosshair, if any (Game.GetCurrentCrosshairRef).")
    sex: Optional[str] = Field(
        None, description="`male` or `female` (ActorBase.GetSex of the player), when the poller reports it (version 2).")


class SceneNpc(BaseModel):
    """One CHIM agent near the player, from the scene poller. Names match `addnpc` names."""
    name: str
    x: float
    y: float
    z: float
    yaw: float = 0.0
    heading: Optional[float] = Field(
        None, description="NPC.GetHeadingAngle(player): degrees, -180..180, 0 = the NPC's body faces the player.")
    player_heading: Optional[float] = Field(
        None, description="Player.GetHeadingAngle(NPC): degrees, -180..180, 0 = the player's body faces the NPC.")
    distance: float = 0.0
    drawn: bool = Field(False, description="Weapon drawn (Actor.IsWeaponDrawn).")
    in_combat: bool = Field(False, description="Actor.IsInCombat.")
    in_scene: bool = Field(False, description="Actor.GetCurrentScene() is set.")
    follower: bool = Field(False, description="In vanilla CurrentFollowerFaction.")
    right_hand: str = Field("", description="Name of the weapon in the right hand, if any.")
    left_hand: str = Field("", description="Name of the weapon in the left hand, if any.")


class SceneHostile(BaseModel):
    """A hostile actor near the player that is not a CHIM agent (mostly creatures), from the scene poller (version 2).

    `infonpc` marks a creature `(hostile)` and never `(in combat)`; `in_combat` here is Actor.IsInCombat on it.
    """
    name: str
    x: float
    y: float
    z: float
    distance: float = 0.0
    in_combat: bool = Field(False, description="Actor.IsInCombat on the hostile.")
    player_sees: bool = Field(False, description="The player has line of sight to it (Actor.HasLOS).")
    targets_player: bool = Field(False, description="Its combat target is the player.")
    target: str = Field("", description="Display name of its combat target, if it has one.")


class SceneSnapshot(BaseModel):
    """Falcon → Progeny: the latest `mmk_scene` poll (papyrus/MMKSetBehavior.psc), stamped on ticks.

    Data, not text: it never becomes an event or prompt text. `age_ms` is how old the poll was when
    the tick left Falcon. Positions are game units (about 1.43 cm per unit, from memory).
    """
    version: int = 1
    radius: float = 0.0
    game_ts: float = 0.0
    age_ms: int = 0
    player: ScenePlayer
    npcs: list[SceneNpc] = Field(default_factory=list)
    hostiles: list[SceneHostile] = Field(default_factory=list, description="Hostile non-agents, nearest first (version 2).")


class ActorDataUpdate(BaseModel):
    """Falcon -> Progeny: one piece of structured actor state the CHIM plugin POSTs to `/gamedata.php`.

    DATA, never prompt text: it arrives in `TickPackage.actor_data`, not as an event. `kind` is `equipment`,
    `stats`, `inventory`, `spells` or `furniture` (a key the plugin adds later is passed through under its own
    name). `data` is the plugin's JSON for that kind, unchanged except that an inventory is cut to its first
    300 entries. Falcon sends the latest of each (actor, kind) when it changes, and everything again after
    Progeny reconnects.
    """
    actor_name: str
    actor_type: str = Field("npc", description="`npc` or `player`, as the plugin says.")
    kind: str
    game_ts: float = 0.0
    data: Any = None


class TickPackage(BaseModel):
    """
    Falcon → Progeny: one tick window of typed SKSE events.

    Falcon ships this on its tick cadence (~1-3 seconds, configurable).
    Contains every SKSE event accumulated since the last tick, in arrival
    order. The tick is pure data transport — Progeny autonomously detects
    player input and decides when to respond.

    active_npc_ids is populated from Falcon's addnpc-derived NPC registry
    (the set of NPCs currently in loaded cells).
    """
    tick_id: UUID = Field(default_factory=uuid4)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    events: list[TypedEvent] = Field(default_factory=list)
    tick_interval_ms: int = 0
    active_npc_ids: list[str] = Field(
        default_factory=list,
        description="NPC IDs currently in loaded cells, from accumulated addnpc events.",
    )
    player_name: Optional[str] = Field(
        default=None,
        description="The player character's own name in this game (it changes per game), as read in "
                    "game by Falcon. Progeny never treats it as an NPC.",
    )
    scene: Optional[SceneSnapshot] = Field(
        default=None,
        description="The latest in-game scene poll (positions, headings, weapon and combat flags), at "
                    "most about a minute old; None when the poller is not running.",
    )
    actor_data: list[ActorDataUpdate] = Field(
        default_factory=list,
        description="Equipment, stats, inventory, spells and furniture the plugin reported since the last "
                    "tick (latest per actor and kind), and all of it again after a reconnect.",
    )


# ---------------------------------------------------------------------------
# Cognitive / context sub-models — used internally by Progeny
# ---------------------------------------------------------------------------

class EmotionalState(BaseModel):
    """Per-agent emotional state snapshot, computed by Progeny."""
    base_vector: list[float] = Field(..., min_length=EMOTIONAL_DIM, max_length=EMOTIONAL_DIM,
                                     description="Current 15d semagram")
    delta: list[float] = Field(..., min_length=EMOTIONAL_DIM, max_length=EMOTIONAL_DIM,
                               description="Change this tick")
    curvature: float = Field(0.0, description="1st derivative — priority gradient")
    snap: float = Field(0.0, description="2nd derivative — event boundary detector")


class MemorySummary(BaseModel):
    """A memory summary from retrieval."""
    text: str
    tier: CompressionTier
    arc_id: Optional[str] = None


class LoreHit(BaseModel):
    """A lore entry from Oghma retrieval."""
    topic: str
    content: str


class AgentMemoryContext(BaseModel):
    """Retrieved memory context for one agent."""
    retrieved_keys: list[str] = Field(default_factory=list)
    summaries: list[MemorySummary] = Field(default_factory=list)
    lore_hits: list[LoreHit] = Field(default_factory=list)


class ActorValues(BaseModel):
    """Current Creation Engine actor values for an NPC."""
    Aggression: int = Field(0, ge=0, le=3)
    Confidence: int = Field(2, ge=0, le=4)
    Morality: int = Field(3, ge=0, le=3)
    Mood: int = Field(0, ge=0, le=7)
    Assistance: int = Field(0, ge=0, le=2)


class NpcMetadata(BaseModel):
    """Per-NPC metadata from SKSE."""
    position: list[float] = Field(..., min_length=3, max_length=3)
    cell: str
    in_scene: bool = False
    level: int = 1
    hp: float = 100.0
    mp: float = 100.0
    sp: float = 100.0
    equipment: list[str] = Field(default_factory=list)
    actor_values: ActorValues = Field(default_factory=ActorValues)
    is_follower: bool = False
    active_task: Optional[str] = None


class PlayerState(BaseModel):
    """Current player state."""
    position: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0],
                                  min_length=3, max_length=3)
    cell: str = "Unknown"
    input_text: Optional[str] = None


class WorldState(BaseModel):
    """World state delta."""
    weather: str = "clear"
    time_of_day: float = 12.0
    cell_transition: bool = False
    reset: bool = False


# ---------------------------------------------------------------------------
# LLM response models — Progeny → Falcon contract
# ---------------------------------------------------------------------------

class Act(BaseModel):
    """A single act — what the agent does to/with its environment.

    Unifies effector (physical), perceptual (sensor/attention), and cognitive
    (memory/reasoning) actions under one schema. No distinction is made
    between internal and external acts for execution purposes: both externalize
    the agent's intent into its environment (physical or mental).

    group: Parallel execution group. Acts with the same group value run
    concurrently via asyncio.gather(); different group values run in ascending
    sequential order. Within a group, no act's output feeds another's input.
    The LLM is responsible for grouping based on data dependency.

    Examples:
      # Parallel perceptual gather (group 0), then commit effector (group 1):
      Act(name='SearchMemory', category='cognitive',
          arguments={'query': 'Dragonborn'}, group=0)
      Act(name='InspectSurroundings', category='perceptual',
          arguments={'radius': 20.0}, group=0)
      Act(name='Talk', category='effector',
          arguments={'target': 'Dragonborn'}, group=1)
    """
    name: str
    category: Literal["effector", "perceptual", "cognitive"] = "effector"
    arguments: dict[str, Any] = Field(default_factory=dict)
    group: int = Field(
        0, ge=0,
        description="Parallel execution group. Same = parallel, ascending = sequential."
    )


class ActionCommand(BaseModel):
    """Deprecated: use Act instead. Kept for backward compatibility."""
    command: str
    target: Optional[str] = None
    item: Optional[str] = None


class ActorValueDeltas(BaseModel):
    """LLM-proposed changes to Creation Engine actor values."""
    Aggression: Optional[int] = Field(None, ge=0, le=3)
    Confidence: Optional[int] = Field(None, ge=0, le=4)
    Morality: Optional[int] = Field(None, ge=0, le=3)
    Mood: Optional[int] = Field(None, ge=0, le=7)
    Assistance: Optional[int] = Field(None, ge=0, le=2)


class UpdatedHarmonics(BaseModel):
    """LLM-proposed emotional state update (proposed by LLM, validated by Progeny)."""
    base_vector: list[float] = Field(..., min_length=EMOTIONAL_DIM, max_length=EMOTIONAL_DIM)


class NewMemory(BaseModel):
    """A memory the LLM wants to store."""
    text: str


class AgentResponse(BaseModel):
    """Response for a single agent from the LLM turn.

    acts: primary action output. Ordered parallel groups — acts with the same
    group value execute concurrently; groups run in ascending sequential order.
    Replaces the flat actions list with a unified effector/perceptual/cognitive
    schema.

    utterance_key: if set, the utterance text was written to Qdrant via
    the enrichment wrapper and this is the point ID. Falcon reads the
    text by key for wire formatting. Falls back to inline utterance if
    utterance_key is None (backward compat, tests, stub mode).
    """
    agent_id: str
    utterance: Optional[str] = None
    utterance_key: Optional[str] = None
    actor_value_deltas: Optional[ActorValueDeltas] = None
    acts: list[Act] = Field(default_factory=list)
    actions: list[ActionCommand] = Field(
        default_factory=list,
        description="Deprecated: use acts instead."
    )
    updated_harmonics: Optional[UpdatedHarmonics] = None
    new_memories: list[NewMemory] = Field(default_factory=list)
    extraction_level: ExtractionLevel = ExtractionLevel.STRICT


class LLMTimings(BaseModel):
    """Token-level timing breakdown from the LLM backend."""
    prompt_tokens: int = 0
    prompt_ms: float = 0.0
    prompt_tokens_per_sec: float = 0.0
    generated_tokens: int = 0
    generation_ms: float = 0.0
    generation_tokens_per_sec: float = 0.0
    cache_tokens: int = 0  # Tokens served from KV cache (skipped prompt eval)


class TurnResponse(BaseModel):
    """
    Progeny → Falcon: per-turn response bundle.

    Returned as the HTTP response body when the TickPackage contained
    a turn trigger (inputtext / inputtext_s). tick_id echoes the
    TickPackage.tick_id for correlation.
    """
    tick_id: UUID
    turn_id: UUID = Field(default_factory=uuid4)
    responses: list[AgentResponse] = Field(default_factory=list)
    processing_time_ms: int = 0
    model_used: str = "stub"
    llm_timings: Optional[LLMTimings] = None
    final: bool = Field(
        True,
        description="False when more frames for the same tick_id follow. Falcon releases the game's held "
                    "input stream on the first frame that has a line, or on a final frame; an empty "
                    "frame with final=False never releases it. The default (True) is the old "
                    "one-frame-per-turn behaviour.",
    )


class AckResponse(BaseModel):
    """
    Progeny → Falcon: ack for data-only tick packages.

    Returned immediately — Progeny accumulated the events.
    tick_id echoes the TickPackage.tick_id for correlation.
    """
    tick_id: UUID
    status: str = "accumulated"


# ---------------------------------------------------------------------------
# Falcon -> Progeny speech-floor frames (Falcon's estimate; see falcon/src/speech_ledger.py)
# ---------------------------------------------------------------------------

class LineSettlement(BaseModel):
    """Falcon -> Progeny, frame type `settlement`: what became of one generated line.

    Mostly an ESTIMATE from delivery time, the line's length (the WAV's duration once synthesis has
    finished, else characters at a fixed speaking rate) and whether the player spoke in between.
    Two things the game does show: it asks Falcon for the line's audio when it starts to speak it
    (a line it never asks for was skipped: `never_spoken`), and it reports a line it has spoken as
    a `_speech` event about 0.15 s after the audio ends (`played`, `basis` `echo`). `cut_off` is
    still a heuristic.
    `(turn_id, agent_id)` identifies the line (one utterance per agent per turn).
    """
    turn_id: UUID
    agent_id: str
    utterance_key: Optional[str] = None
    status: Literal["played", "cut_off", "never_spoken"]
    fraction: float = Field(1.0, ge=0.0, le=1.0, description="Share of the line estimated to have been spoken.")
    spoken_text: str = Field("", description="The estimated-spoken part of the text (cut at a word boundary).")
    basis: Literal["wav", "text", "echo"] = Field(
        "text",
        description="What the verdict came from: `text` = length in characters at a fixed rate, `wav` = the "
                    "synthesized audio's duration (the game fetched it), `echo` = the game itself reported the "
                    "line as spoken (a `_speech` event by the NPC), which is the one non-estimate.",
    )
    delivered_at: datetime
    settled_at: datetime


class FloorState(BaseModel):
    """Falcon -> Progeny, frame type `floor`: who holds the speech floor, sent on every change.

    `free` is False from the moment a generated line is handed to the game until its estimated end
    (or until the player speaks over it), True otherwise. Also sent once after each (re)connect.
    Canned NPC dialogue is not tracked (the game does not say when it starts or ends).
    """
    free: bool
    since: datetime
    reason: str = ""
