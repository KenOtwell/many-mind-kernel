"""
Constants for the Many-Mind Kernel.

Emotional axes, actor values, command vocabulary, collection names.
"""

# ---------------------------------------------------------------------------
# 15d Emotional Semagram — cognitive constants, owned by mindcore.
# Re-exported so existing `from shared.constants import ...` keeps working.
# Never hardcode the dimension or the residual position: use EMOTIONAL_DIM and
# RESIDUAL_INDEX (the residual moved from index 8 to 14 in schema version 2).
# ---------------------------------------------------------------------------
from mindcore.constants import (  # noqa: F401
    EMOTIONAL_AXES,
    EMOTIONAL_DIM,
    MOOD_AXIS_SCHEMA_VERSION,
    RESIDUAL_INDEX,
    SEMANTIC_DIM,
    ZERO_SEMAGRAM,
)


# ---------------------------------------------------------------------------
# Creation Engine Actor Values
# ---------------------------------------------------------------------------

# { name: (min, max, description) }
ACTOR_VALUE_RANGES: dict[str, tuple[int, int, str]] = {
    "Aggression": (0, 3, "0=Unaggressive 1=Aggressive 2=Very Aggressive 3=Frenzied"),
    "Confidence": (0, 4, "0=Cowardly 1=Cautious 2=Average 3=Brave 4=Foolhardy"),
    "Morality":   (0, 3, "0=Any crime 1=Violence against enemies 2=Property crime 3=No crime"),
    "Mood":       (0, 7, "0=Neutral 1=Anger 2=Fear 3=Happy 4=Sad 5=Surprised 6=Puzzled 7=Disgusted"),
    "Assistance": (0, 2, "0=Nobody 1=Allies 2=Friends and allies"),
}

# MOOD_TO_AXIS: Creation Engine mood enum integer → EMOTIONAL_AXES index.
# Lives here (not in mindcore) because the integer codes are Skyrim-specific.
# See mindcore/ARCHITECTURE.md.
MOOD_TO_AXIS: dict[int, int | None] = {
    0: None,   # Neutral — no axis bias
    1: 1,      # Anger → anger axis
    2: 0,      # Fear → fear axis
    3: 6,      # Happy → joy axis
    4: 5,      # Sad → sadness axis
    5: 4,      # Surprised → excitement axis
    6: RESIDUAL_INDEX,  # Puzzled → residual axis
    7: 3,      # Disgusted → disgust axis
}


# ---------------------------------------------------------------------------
# SKSE Event Types
# ---------------------------------------------------------------------------

# Player input event types — Progeny uses these to identify player speech
# among accumulated events and decide when to respond. This is a semantic
# label for event classification, not a flow-control gate.
# ginputtext = voice-transcribed input from CHIM open mic (STT result).
# ginputtext_s = what the CHIM 2.5 plugin really sends for an open-mic STT result (seen 2026-12-23: the
# data is "Ken:going hunting."). Until it was listed here every spoken line was transcribed and then
# treated as an ordinary event: no turn, no held stream, no purge of stale speech.
PLAYER_INPUT_TYPES: frozenset[str] = frozenset({"inputtext", "inputtext_s", "ginputtext", "ginputtext_s"})

# Events handled locally by Falcon
# request  : SKSE polls for queued responses — dequeue from local response queue.
# chatnf   : Chat target not found — log and return empty.
# just_say : Direct output passthrough — queue data text directly for SKSE.
FALCON_LOCAL_TYPES: frozenset[str] = frozenset({"request", "chatnf", "just_say"})

# Session lifecycle events (carry session semantics; forwarded to Progeny in tick).
# init / wipe also trigger an NPC registry clear on Falcon.
SESSION_TYPES: frozenset[str] = frozenset({
    "init", "wipe", "playerdied", "goodnight", "waitstart", "waitstop",
})

# NPC registration and live stats events.
NPC_DATA_TYPES: frozenset[str] = frozenset({
    "addnpc", "updatestats", "itemtransfer", "enable_bg", "switchrace",
})

# Quest management events.
QUEST_TYPES: frozenset[str] = frozenset({
    "_quest", "_uquest", "_questdata", "_questreset", "quest",
})

# World data utility events — bulk /‑delimited topology/location loads.
WORLD_DATA_TYPES: frozenset[str] = frozenset({
    "util_location_name", "util_faction_name", "util_location_npc",
    "named_cell", "named_cell_static",
})

# NOTE: Several event types in HerikaServer use prefix matching (strpos),
# e.g. any type starting with "info" or "addnpc". Falcon lowercases the type
# and ships it verbatim in TypedEvent.event_type; Progeny handles prefix
# semantics if needed.


# ---------------------------------------------------------------------------
# HerikaServer Command Vocabulary (+ MMK extensions: SetBehavior, PlaySong, StopSong)
# ---------------------------------------------------------------------------

COMMAND_VOCABULARY: frozenset[str] = frozenset({
    # Combat
    "Attack", "AttackHunt", "Brawl", "SheatheWeapon", "CastSpell", "Surrender",
    # Movement
    "MoveTo", "TravelTo", "Follow", "FollowPlayer", "ComeCloser",
    "ReturnBackHome", "StopWalk", "IncreaseWalkSpeed", "DecreaseWalkSpeed",
    # Items/Economy
    "GiveItemTo", "GiveItemToPlayer", "GiveGoldTo", "PickupItem",
    "OpenInventory", "OpenInventory2", "CheckInventory",
    # Intelligence
    "Inspect", "LookAt", "InspectSurroundings", "SearchMemory",
    "SearchDiary", "ReadDiaryPage", "ReadQuestJournal", "GetDateTime",
    # Social/State
    "Talk", "SetCurrentTask", "MakeFollower", "EndConversation",
    "Relax", "TakeASeat", "GoToSleep", "WaitHere",
    # Ceremonial/Special
    "Toast", "Drink", "StartRitualCeremony", "EndRitualCeremony",
    "Training", "UseSoulGaze",
    # MMK extension — actor value dial-tuning
    # Wire format: NPCName|command|SetBehavior@Aggression@2
    # Handled by MMKSetBehavior.psc (CHIM_CommandReceived ModEvent)
    "SetBehavior",
    # MMK extension — music performance (an affordance: only offered to NPCs who
    # can perform, see progeny/src/affordances.py).
    # Wire format: NPCName|command|PlaySong@<song title | Lute | Flute | Drum | Any>
    #              NPCName|command|StopSong
    # Game side: vanilla BardSongsScript (quest 0x00074A55) — PlaySongRequest /
    # StopAllSongs, driven by papyrus/MMKSetBehavior.psc (must be deployed to the
    # game; until it is, the engine ignores these lines).
    "PlaySong", "StopSong",
    # MMK extension — end a Follow or WaitHere and go back to free movement. Wire format:
    #              NPCName|command|FreeRoam
    # Game side: NOT written yet (needs a handler in papyrus/MMKSetBehavior.psc that removes the
    # follow/wait package); until it exists the engine ignores the line, like PlaySong before deploy.
    "FreeRoam",
})


# ---------------------------------------------------------------------------
# Qdrant Collection Names
# ---------------------------------------------------------------------------

COLLECTION_NPC_MEMORIES: str = "skyrim_npc_memories"
COLLECTION_WORLD_EVENTS: str = "skyrim_world_events"
COLLECTION_SESSION_CONTEXT: str = "skyrim_session_context"
COLLECTION_AGENT_STATE: str = "skyrim_agent_state"
COLLECTION_LORE: str = "skyrim_lore"
COLLECTION_NPC_PROFILES: str = "skyrim_npc_profiles"
COLLECTION_GOALS: str = "skyrim_goals"

# ---------------------------------------------------------------------------
# Lineage payload fields — which playthrough / save-tree chunk a memory belongs to
# (see progeny/src/lineage.py). Indexed on the memory collections.
# ---------------------------------------------------------------------------
PAYLOAD_PLAYTHROUGH_ID: str = "playthrough_id"
PAYLOAD_CHUNK_ID: str = "chunk_id"
# Stamped when no playthrough identity is known (pre-lineage data, or the game
# side is not reporting one yet).
LEGACY_PLAYTHROUGH_ID: str = "legacy"
DEFAULT_CHUNK_ID: str = "c0"


# ---------------------------------------------------------------------------
# CHIM Wire Protocol Constants
# ---------------------------------------------------------------------------

WIRE_DELIMITER: str = "|"
WIRE_LINE_ENDING: str = "\r\n"
WIRE_ACTION_PARAM_SEPARATOR: str = "@"
