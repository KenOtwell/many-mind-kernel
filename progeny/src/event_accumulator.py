"""
Event accumulator for Progeny.

Ingests TypedEvents from Falcon's TickPackages, maintains per-agent event
buffers across turns, detects player input (inputtext/inputtext_s),
and flushes accumulated context for prompt building.

Player input detection is Progeny's autonomous cognitive concern —
Falcon ships all events as pure data with no turn-coupling flags.
Progeny decides when to respond based on accumulated state.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from shared.constants import PLAYER_INPUT_TYPES, SESSION_TYPES
from shared.schemas import ActorDataUpdate, SceneSnapshot, TickPackage, TypedEvent
from progeny.src.conversation_partner import (
    Being, ConversationPartner, parse_being_list, parse_participants,
)
from progeny.src import event_kinds
from progeny.src.hostile_track import CLOSING_UNITS_PER_SECOND, MAX_SCENE_AGE_MS, HostileTracker, key_of
from progeny.src.loadout import LoadoutBoard
from progeny.src.wakes import HostileFact, SceneView
from progeny.src.fact_pool import NpcBitIndex
from progeny.src.narrative_ledger import NarrativeLedger

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from progeny.src.fact_pool import FactPool
    from mindcore.harmonic_buffer import HarmonicState

# Dialogue event types eligible for behaviour adoption
_DIALOGUE_TYPES: frozenset[str] = frozenset({"chat", "_speech"})

# IDs that are never NPC agents — skip buffer creation and adoption
_NON_AGENT_IDS: frozenset[str] = frozenset({"Player", ""})

# Events that are data about the game, not things that happened in the scene. They are never routed to an
# agent, never become a fact, and never reach the prompt as a `shared_events` line.
#   playerinfo  the player character ({name, race, level}), sent once per load; Falcon also stamps the name
#               on every tick as TickPackage.player_name.
#   mmk_scene   the scene poll. Falcon puts it in TickPackage.scene and does not send it as an event; this
#               is the guard if one ever arrives as an event.
_DATA_ONLY_TYPES: frozenset[str] = frozenset({"playerinfo", "mmk_scene"})


# What the NPCs are told about the player's sex when the game has not reported one. The game's `playerinfo` event has only
# been seen carrying level, name and race (2026-06-09 session), so today this is what every prompt says. Override with
# MMK_PLAYER_SEX (male or female).
DEFAULT_PLAYER_SEX = "male"
# Falcon's NPC registry only grows within a session (an NPC stays registered after the player leaves its cell), so the game's own
# `infonpc` list is what says who is still here. An NPC that was missing from this many lists in a row (they arrive every ~6 s)
# is ABSENT: still registered, not present. It is present again the moment a list shows it.
ABSENT_AFTER_LISTS = int(os.environ.get("MMK_ABSENT_AFTER_LISTS", "3") or 3)
# `nearby` shows at most this many beings (agents first, then the hostile and fighting, then the rest).
NEARBY_MAX = 12
# An NPC's own health is shown only while its last `updatestats` is this fresh (they arrive every ~3 s in combat, so older means no fight).
HEALTH_FRESH_SECONDS = 10.0
_SEX_WORDS = {"male": "male", "m": "male", "female": "female", "f": "female"}


def normalize_sex(value: object) -> Optional[str]:
    """"male" or "female" for a sex or gender value the game or the operator gave, else None."""
    return _SEX_WORDS.get(str(value or "").strip().lower())


def _is_placeholder_name(name: object) -> bool:
    """CHIM placeholder such as "#HERIKA_NPC1#": a stand-in for a name the engine did not resolve."""
    return isinstance(name, str) and len(name) > 2 and name.startswith("#") and name.endswith("#")


def _is_non_agent(name: object) -> bool:
    """True for names that must never become an agent buffer, addressee or companion."""
    return name in _NON_AGENT_IDS or _is_placeholder_name(name)


# A leading "Speaker:" label, as the CHIM plugin puts it on every player input ("Ken:going hunting."): at most three words, no digits.
_SPEAKER_LABEL = re.compile(r"^\s*([^\W\d_][^:\n\d]{0,38}?)\s*:\s*")


def strip_speaker_label(text: str, player_name: Optional[str] = None) -> str:
    """The player's words without the plugin's "Name:" label (2026-12-24: NPCs were shown `Ken:the game around here.`).

    With the player's name known only that label goes (the player's own); typed text that merely has a colon in it ("Remember: bring
    it") is left alone. Without the name, a short capitalised label of at most three words goes. Only the first label is taken:
    "Ken:note: this" is "note: this". Text with no label comes back as it was.
    """
    match = _SPEAKER_LABEL.match(text or "")
    if match is None:
        return text
    label = match.group(1).strip()
    if player_name and player_name.strip():
        if label.casefold() != player_name.strip().casefold():
            return text
    elif not label[:1].isupper() or len(label.split()) > 3:
        return text
    return text[match.end():]


def _speech_context_quality(ctx: dict) -> int:
    """How informative a _speech context is: a real listener counts most, then a distance."""
    score = 0
    listener = ctx.get("listener", "")
    if listener and not _is_non_agent(listener):
        score += 2
    if ctx.get("distance") is not None:
        score += 1
    return score


def _speech_key(event: TypedEvent) -> tuple:
    """Identity of a spoken line: the game sends one utterance more than once with the same three."""
    pd = event.parsed_data or {}
    return (event.game_ts, pd.get("speaker", ""), pd.get("speech", event.raw_data))


def _inferior_speech_duplicates(events: list[TypedEvent]) -> set[int]:
    """`id()`s of `_speech` events that duplicate a better event in the same tick.

    CHIM sends each player utterance twice (same game_ts, speaker and text): once with the real
    listener and a distance, once with a placeholder listener such as "#HERIKA_NPC1#". Only the best
    of each group is routed, so the other never becomes a second fact, buffer event or Qdrant write.
    Falcon is expected to drop it first; this is the Progeny-side guard if one sneaks through.
    """
    best: dict[tuple, tuple[int, int]] = {}
    speech = [e for e in events if e.event_type == "_speech" and e.parsed_data]
    for e in speech:
        key, quality = _speech_key(e), _speech_context_quality(e.parsed_data)
        if key not in best or quality > best[key][0]:
            best[key] = (quality, id(e))
    return {id(e) for e in speech if best[_speech_key(e)][1] != id(e)}

logger = logging.getLogger(__name__)


def _felt_vector(
    harmonic_state: "HarmonicState",
    agent_id: str,
) -> list[float] | None:
    """Extract the agent's current fast-buffer as a compact felt vector.

    Returns None if the agent has no state yet or is at zero (avoids
    polluting entries with uninformative all-zero vectors).
    """
    fast = harmonic_state.get_semagram(agent_id)
    if not any(abs(v) > 1e-6 for v in fast):
        return None
    return [round(v, 3) for v in fast]


@dataclass
class TieredMemory:
    """Three-tier sliding window for agent memory.

    Verbatim  (newest): full dialogue entries, perfect recall.
    Compressed (middle): one-line structural summaries.
    Keywords   (oldest): pipe-delimited semantic tags, retrieval anchors.
    """
    verbatim: list[dict] = field(default_factory=list)    # max 8
    compressed: list[str] = field(default_factory=list)    # max 10
    keywords: list[str] = field(default_factory=list)      # max 10


@dataclass
class AgentBuffer:
    """Per-agent event buffer across turns.

    `events` are the ones that arrived since the last flush (each is processed once: emotions, memory writes). What
    an NPC has not yet been SHOWN is a different question, answered by the narrative ledger (EventAccumulator.ledger).
    """
    agent_id: str
    events: list[TypedEvent] = field(default_factory=list)
    memory: TieredMemory = field(default_factory=TieredMemory)
    active_task: str = ""
    earshot_bits: int = 0  # Bitvector: which other agents are within hearing range

    @property
    def dialogue_history(self) -> list[dict]:
        """Backward-compatible access — reads from memory.verbatim."""
        return self.memory.verbatim

    @dialogue_history.setter
    def dialogue_history(self, value: list[dict]) -> None:
        """Backward-compatible setter — writes to memory.verbatim."""
        self.memory.verbatim = value

    def append(self, event: TypedEvent) -> None:
        self.events.append(event)

    def clear(self) -> None:
        self.events.clear()


@dataclass
class PresenceChanges:
    """NPCs who entered or exited the scene since the last tick.

    Used by the recognition bootstrap: when an NPC enters, existing
    agents fire referent-filtered retrieval against the newcomer's ID.
    Results queue as one-tick-delayed remindings (private, Layer 2).
    """
    entered: list[str] = field(default_factory=list)
    exited: list[str] = field(default_factory=list)


@dataclass
class TurnContext:
    """Accumulated context for one turn, ready for prompt building."""
    player_input: str
    agent_buffers: dict[str, AgentBuffer]
    active_npc_ids: list[str]
    world_events: list[TypedEvent]
    session_events: list[TypedEvent]
    group_memory: TieredMemory = field(default_factory=TieredMemory)
    presence_changes: PresenceChanges = field(default_factory=PresenceChanges)
    # The _speech context that says who the player is addressing for THIS turn (see
    # EventAccumulator._addressing_context); None when there is none.
    addressing_context: dict | None = None
    # Who is fighting and what is hostile right now (EventAccumulator.situation()): {"in_combat": [names],
    # "hostile": [names]}, a key present only when it has someone. Shown to every NPC in the shared scene.
    situation: dict[str, list[str]] = field(default_factory=dict)
    # Who the player is (EventAccumulator.player_frame()): {"name": ..., "sex": ...}, "name" only once the game has reported
    # it. Shown in the stable scene layer; empty for callers that never set it.
    player: dict[str, str] = field(default_factory=dict)
    # Where the player is (EventAccumulator.current_location): the fallback for a turn whose own tick carried no `location`
    # event. Empty for callers that never set it.
    location: str = ""
    # One sentence saying the player is GONE (progeny/src/closing_line.py presence_sentence), set by the caller for the NPCs a call is for; shown in
    # the tick-fresh layer as `player_status`. "" when the player is here (the frame in `player` says who he is).
    player_status: str = ""
    # Who is in range and not far away right now, from the game's own `infonpc` list (EventAccumulator.nearby()); set per call by
    # the caller and shown in the tick-fresh layer as `nearby`. Empty before the game has sent a list.
    nearby: list[dict] = field(default_factory=list)
    # What the player holds (EventAccumulator.player_gear()): {"equipped", "style", "drawn", "last_known"}; set per call by the caller,
    # shown in the tick-fresh layer as `player_gear`. Empty when not known.
    player_gear: dict = field(default_factory=dict)


class EventAccumulator:
    """
    Accumulates typed events from Falcon's TickPackages.

    Maintains per-agent buffers, tracks world state, and detects player
    input. When player input arrives, flush_turn() returns a TurnContext
    with everything the prompt builder needs.
    """

    def __init__(self, fact_pool: "FactPool | None" = None) -> None:
        # Per-agent event buffers — persist across ticks until flushed on turn
        self._agent_buffers: dict[str, AgentBuffer] = {}
        # World/info events accumulated between turns
        self._world_events: list[TypedEvent] = []
        # Session lifecycle events
        self._session_events: list[TypedEvent] = []
        # Current location (updated from location events)
        self.current_location: str = "Unknown"
        # Last player input (from most recent player input event)
        self._pending_player_input: Optional[str] = None
        # Active NPC IDs from latest tick
        self._active_npc_ids: list[str] = []
        # Previous tick's active NPCs — for presence-change detection
        self._prev_active_npc_ids: set[str] = set()
        # Earshot context from the most recent _speech event — who can hear
        # the player when inputtext arrives. None = no speech context yet.
        self._speech_earshot: Optional[dict] = None
        # game_ts of the event that set _speech_earshot (the pair shares one game_ts)
        self._speech_earshot_ts: Optional[float] = None
        # True once the player's own _speech has arrived since the last turn was flushed
        self._player_speech_since_turn = False
        # Who the player is talking to between turns (sticky; see conversation_partner.py)
        self.partner = ConversationPartner()
        # The player's own name, as Falcon reports it per tick (TickPackage.player_name). It is never an
        # agent: no buffer, no addressee, no companion. None until Falcon sends it.
        self.player_name: Optional[str] = None
        # The player's sex as the game's `playerinfo` reported it ("male" or "female"); None when it never has (see
        # DEFAULT_PLAYER_SEX). Like the name, it survives init and wipe: it arrives just before `init`.
        self.player_sex: Optional[str] = None
        # The latest in-game scene poll Falcon stamped on a tick (positions, headings, weapon-drawn,
        # combat and scene flags, crosshair target), with `age_ms` as of that tick. DATA, never prompt
        # text: it arrives as TickPackage.scene, not as an event. None when the poller is not running
        # or its last report was stale. Nothing reads it yet (partner stage 2 and the goal check will).
        self.scene: Optional[SceneSnapshot] = None
        # Structured actor state the plugin reported (equipment, stats, inventory, spells, furniture), latest per
        # actor and kind: {actor name: {kind: ActorDataUpdate}}. DATA, never prompt text; it arrives as
        # TickPackage.actor_data. Not cleared by init or wipe (Falcon keeps it and sends it again after a
        # reconnect). Nothing reads it yet.
        self.actor_data: dict[str, dict[str, ActorDataUpdate]] = {}
        # What each actor (NPC or player) has in hand, wears and can cast: the most recently known, built from the scene poll, `actor_data`
        # and the registration (progeny/src/loadout.py). Kept across init and wipe like `actor_data`: Falcon sends equipment about once.
        self.loadouts = LoadoutBoard(clock=lambda: time.monotonic())
        # A few positions per hostile creature from the scene poll (Falcon sends only the latest): the closing speed (progeny/src/hostile_track.py).
        self._hostile_track = HostileTracker()
        # Everyone the game lists as in range (latest `infonpc`), with far-away and status; None = never
        # seen one. `_earshot_beings` is the same list as {name: far_away}.
        self._beings: Optional[list[Being]] = None
        self._earshot_beings: Optional[dict[str, bool]] = None
        # Names the game has marked "(dead)". They are taken out of the active agent list (no turns, no
        # prompt presence) until a later `infonpc` lists them without the mark, or the session resets.
        # Kept across ticks: a body that drops out of range stays dead.
        self._dead: set[str] = set()
        # How many `infonpc` lists have been read this session (0 = none): the wake detector uses it to tell a list that
        # shows what was already there from one that shows a change.
        self._list_version = 0
        # Latest `updatestats` per NPC: name -> (health fraction, time it arrived). State, never shown as an event.
        self._health: dict[str, tuple[float, float]] = {}
        # How many `infonpc` lists in a row have not shown each registered NPC (see ABSENT_AFTER_LISTS).
        self._unlisted: dict[str, int] = {}
        # Latest `addnpc` registration per NPC (gender, race, equipment, skills, ...): the inputs to the
        # NPC's affordance properties (progeny/src/affordances.py). Cleared with the session.
        self._registrations: dict[str, dict] = {}
        # Narrative events cached per NPC until it next fires, with a cursor per NPC (progeny/src/narrative_ledger.py).
        self.ledger = NarrativeLedger()
        # ATMS fact pool — bitvector-tagged world knowledge
        self._fact_pool = fact_pool
        # Group-level shared timeline — the canonical record of "what happened"
        # that all present participants share. Condenses through the same
        # TieredMemory pipeline as personal history. Individual NPCs carry
        # their own emotional signatures; the group memory carries the facts.
        self._group_memory = TieredMemory()
        # Earshot proximity tracking — per-session, cleared on init/wipe
        self._earshot_index = NpcBitIndex()

    def ingest(self, package: TickPackage,
               is_own_line: Optional[Callable[[str, str], bool]] = None) -> Optional[TurnContext]:
        """
        Ingest a TickPackage from Falcon.

        Routes each event to the appropriate buffer based on type.
        Tracks presence changes (entered/exited NPCs) for the recognition
        bootstrap. Returns a TurnContext if player input was detected.

        is_own_line(speaker, text): true when the line is one this server generated and handed to the game. The game reports every
        line it speaks as a `_speech` event, ours included, and that report must not be recorded as a second line: the line is already
        in the speaker's history and the shared timeline (at generation, or once Falcon has settled it).
        """
        # The dead (marked by earlier `infonpc` lists) are not agents: take them out of the active list
        # before anything reads it. An `infonpc` in THIS tick can add more; that is applied after the loop.
        active_ids = [n for n in package.active_npc_ids if n not in self._dead]

        # Detect presence changes before updating active IDs
        current_set = set(active_ids)
        self._presence_entered = sorted(current_set - self._prev_active_npc_ids)
        self._presence_exited = sorted(self._prev_active_npc_ids - current_set)
        self._prev_active_npc_ids = current_set

        self._active_npc_ids = active_ids
        for npc_id in active_ids:
            self.ledger.watch(npc_id)  # an NPC starts at the end of the stream: it did not see what came before
        has_player_input = False
        if package.player_name and package.player_name.strip():
            self.player_name = package.player_name.strip()
        self.scene = package.scene  # replaced every tick: a missing scene means "no fresh poll"
        for update in package.actor_data:
            self.actor_data.setdefault(update.actor_name, {})[update.kind] = update
            self.loadouts.observe_actor_data(update)
        self._hostile_track.observe(self.scene, time.monotonic())
        self.loadouts.observe_scene(self.scene)

        # Coarse earshot: all active NPCs in loaded cells can hear each other
        self._update_coarse_earshot(active_ids)

        # Present NPCs for fact propagation (player + all active)
        present_ids = ["Player"] + list(active_ids)

        # Register new NPCs in fact pool and give them lore
        if self._fact_pool is not None:
            for npc_id in active_ids:
                if self._fact_pool.bit_index.get(npc_id) is None:
                    self._fact_pool.bit_index.get_or_assign(npc_id)
                    self._fact_pool.ensure_lore_bits(npc_id)

        duplicates = _inferior_speech_duplicates(package.events)
        if duplicates:
            logger.debug("Dropping %d duplicate _speech event(s) (placeholder or less informative)", len(duplicates))

        for event in package.events:
            if id(event) in duplicates:
                continue

            if event.event_type in _DATA_ONLY_TYPES:
                if event.event_type == "playerinfo":
                    info = event.parsed_data or {}
                    name = str(info.get("name") or "").strip()
                    if name:  # the game's own report of the player's name
                        self.player_name = name
                    self._read_player_sex(info)
                continue

            # The game closes a conversation: forget the partner if it was one of the participants.
            if event.event_type == "infonpc_close":
                self.partner.end_conversation(parse_participants(event.raw_data, event.parsed_data))
            # The game lists who is in range, and who is dead, hostile or fighting. It is data about the
            # scene, read here and shown to the NPCs through situation(), not a line of text of its own
            # (it arrives every few seconds and would drown the real events).
            if event.event_type == "infonpc":
                self._read_infonpc(event)
                continue
            event_type = event.event_type
            if event_type.startswith("addnpc") and event.parsed_data and event.parsed_data.get("name"):
                self._registrations[event.parsed_data["name"]] = event.parsed_data
                self.loadouts.observe_registration(event.parsed_data["name"], event.parsed_data)
            if event_type == "updatestats" and event.parsed_data:
                self._read_stats(event.parsed_data)

            # Player input detection (Progeny's autonomous decision)
            if event_type in PLAYER_INPUT_TYPES:
                has_player_input = True
                self._pending_player_input = strip_speaker_label(event.raw_data, self.player_name)
                continue

            # Stash _speech earshot context for gating record_player_input
            if event_type == "_speech" and event.parsed_data:
                # CHIM sends each player utterance twice with the same game_ts: once with the real
                # listener (and distance), once with a placeholder listener. Keep the more
                # informative one, whichever arrives last.
                keep_prior = (
                    self._speech_earshot is not None
                    and self._speech_earshot_ts == event.game_ts
                    and _speech_context_quality(self._speech_earshot)
                    > _speech_context_quality(event.parsed_data)
                )
                if not keep_prior:
                    self._speech_earshot = event.parsed_data
                    self._speech_earshot_ts = event.game_ts
                if event.parsed_data.get("speaker", "") not in self._active_npc_ids:
                    self._player_speech_since_turn = True  # the player talked (not an NPC line)

            # Session lifecycle
            if event_type in SESSION_TYPES:
                self._session_events.append(event)
                if event_type in ("init", "wipe"):
                    self._handle_reset()
                continue

            # Location tracking
            if event_type == "location":
                self.current_location = event.raw_data
                self._world_events.append(event)
                self._cache_narrative(event, [])
                self._record_fact(event, present_ids)
                continue

            # The game reports every line it speaks, ours included: that report is not news and not a second line (see is_own_line).
            ours = False
            if is_own_line is not None and event.event_type == "_speech" and event.parsed_data:
                said_by = event.parsed_data.get("speaker", "")
                said = (event.parsed_data.get("speech") or "").strip()
                ours = bool(said_by and said and is_own_line(said_by, said))
            # Route to agent buffer(s) based on event type
            agent_roles = self._extract_agent_ids(event)
            routed = False
            for agent_id, role in agent_roles:
                if not self._is_non_agent(agent_id):
                    self._get_or_create_buffer(agent_id).append(event)
                    self._adopt_dialogue(event, agent_id, role)
                    routed = True
            if not routed:
                # World/info events without a clear agent owner
                self._world_events.append(event)
            if not ours:
                self._cache_narrative(event, [a for a, _ in agent_roles if not self._is_non_agent(a)])

            # Update earshot bitvectors from _speech companion data
            self._update_earshot(event)

            # Behavior adoption: canned NPC _speech is recorded into the
            # speaker's dialogue history the same way LLM-generated output
            # is, so on the next turn the agent sees "I said this" instead
            # of having a silent gap where vanilla dialogue happened. Only
            # fires when the speaker is an active NPC (player speech goes
            # through record_player_input from inputtext events).
            if event.event_type == "_speech" and event.parsed_data:
                speaker = event.parsed_data.get("speaker", "")
                if speaker and not self._is_non_agent(speaker) and speaker in self._active_npc_ids:
                    speech_text = (event.parsed_data.get("speech") or "").strip()
                    if speech_text and not ours:
                        self.record_npc_speech(speaker, speech_text)

            # Record fact for all significant events
            self._record_fact(event, present_ids)

        # Anyone an `infonpc` in this tick marked dead leaves the active list now.
        self._active_npc_ids = [n for n in self._active_npc_ids if n not in self._dead]

        # If player input detected, flush and return context
        if has_player_input and self._pending_player_input is not None:
            return self.flush_turn()
        return None

    def _read_player_sex(self, info: dict) -> None:
        """Take the player's sex from a parsed `playerinfo` if it carries one (Falcon keeps keys it does not know)."""
        for key in ("sex", "gender"):
            if key in info:
                sex = normalize_sex(info[key])
                if sex:
                    self.player_sex = sex
                else:
                    logger.warning("playerinfo %s=%r is not male or female; ignored", key, info[key])
                return

    def _read_stats(self, stats: dict) -> None:
        """Keep an NPC's health as a fraction of its maximum (an `updatestats` with no maximum says nothing)."""
        name = str(stats.get("npc_name") or "").strip()
        if name:
            self.loadouts.observe_stats(name, stats)         # magicka and stamina for the loadout
        try:
            hp, hp_max = float(stats.get("health", 0.0)), float(stats.get("health_max", 0.0))
        except (TypeError, ValueError):
            return
        if name and hp_max > 0:
            self._health[name] = (max(0.0, min(1.0, hp / hp_max)), time.monotonic())

    def recent_health(self, name: str, max_age: float = HEALTH_FRESH_SECONDS) -> Optional[float]:
        """This NPC's health as a fraction (0 to 1) when the game reported it within `max_age` seconds, else None."""
        seen = self._health.get(name)
        if seen is None or time.monotonic() - seen[1] > max_age:
            return None
        return seen[0]

    def hostile_facts(self) -> dict[str, HostileFact]:
        """What the scene poll says about each hostile creature (by name, case-folded; the nearest of a name), or {} without a fresh poll.

        The poller writes `wolf` where `infonpc` writes `Wolf`, so names are matched without case, and the `infonpc` spelling is kept when
        it lists the name. A poll older than MAX_SCENE_AGE_MS is not used: positions are stale in seconds. `closing` is the track
        progeny/src/hostile_track.py keeps (None until it has enough to say).
        """
        scene = self.scene
        if scene is None or not scene.hostiles or scene.age_ms > MAX_SCENE_AGE_MS:
            return {}
        display = {key_of(b.name): b.name for b in (self._beings or [])}
        dead = {key_of(n) for n in self._dead}
        groups: dict[str, list] = {}
        for hostile in scene.hostiles:
            if key_of(hostile.name) not in dead:
                groups.setdefault(key_of(hostile.name), []).append(hostile)
        facts: dict[str, HostileFact] = {}
        for key, hostiles in groups.items():
            fighting = [h for h in hostiles if h.in_combat]
            facts[key] = HostileFact(
                name=display.get(key, hostiles[0].name), distance=min(h.distance for h in hostiles), in_combat=bool(fighting),
                target=next((h.target for h in fighting if h.target), ""), targets_player=any(h.targets_player for h in fighting),
                sees_player=any(h.player_sees for h in hostiles), closing=self._hostile_track.closing_speed(key))
        return facts

    def nearby(self) -> list[dict]:
        """Who is in range and not far away (the game's own `infonpc` list), for the shared scene.

        An entry: {"name", "npc": true (another agent), "count" (several of one name), "status": ["hostile", "in combat"]
        (the game's marks, nothing inferred), "distance_from_player" (game units, only when a scene poll has the name)}. A hostile
        creature the scene poll also reports gets what it says: "in combat" (the game never marks a creature so in `infonpc`),
        "fighting" (its combat target), "in_player_sight" (the player has line of sight to it), and "closing_on_player": true when
        its distance to the player has been falling at a run (progeny/src/hostile_track.py).
        The dead, the far away, the player and anything unlisted are left out. Agents come first, then the hostile and fighting,
        then the rest, at most NEARBY_MAX. Empty when the game has sent no list.
        """
        if not self._beings:
            return []
        fighting = set(self.situation().get("in_combat", []))
        registered = set(self._active_npc_ids)
        facts = self.hostile_facts()
        player = self.player_name or "the player"
        rows: dict[str, dict] = {}
        for being in self._beings:
            name = being.name
            if being.far_away or name in self._dead or "dead" in being.status or name == self.player_name:
                continue
            row = rows.setdefault(name, {"count": 0, "status": set()})
            row["count"] += 1
            row["status"] |= being.status & {"hostile", "in combat"}
        out: list[tuple[int, dict]] = []
        for name, row in rows.items():
            status = [m for m in ("hostile", "in combat") if m in row["status"] or (m == "in combat" and name in fighting)]
            entry: dict = {"name": name}
            if name in registered:
                entry["npc"] = True
            if row["count"] > 1:
                entry["count"] = row["count"]
            if status:
                entry["status"] = status
            distance = self.distance_to_player(name)
            fact = facts.get(key_of(name))
            if fact is not None:
                distance = fact.distance
                if fact.in_combat and "in combat" not in status:
                    status.append("in combat")
                    entry["status"] = status
                if fact.in_combat and (fact.targets_player or fact.target):
                    entry["fighting"] = player if fact.targets_player else fact.target
                entry["in_player_sight"] = fact.sees_player
                if fact.closing is not None and fact.closing >= CLOSING_UNITS_PER_SECOND:
                    entry["closing_on_player"] = True
            if distance is not None:
                entry["distance_from_player"] = round(distance)
            if name in registered:
                gear = self.loadouts.public(name)
                if gear:
                    entry["gear"] = gear
            out.append((0 if name in registered else 1 if status else 2, entry))
        out.sort(key=lambda pair: pair[0])   # stable: the game's order within a group
        return [entry for _, entry in out[:NEARBY_MAX]]

    def player_gear(self) -> dict:
        """What the player holds, for the shared scene (see progeny/src/loadout.py); {} when not known."""
        return self.loadouts.player_gear(self.player_name)

    def own_loadout(self, name: str) -> dict:
        """What this NPC knows of its own kit: hands, worn, castable spells, magicka, stamina, arrows; {} when not known."""
        return self.loadouts.own(name)

    def player_frame(self) -> dict[str, str]:
        """Who the player is, for the scene: the name Falcon reports (left out until it has) and the sex.

        Sex is the game's if `playerinfo` carried one, else MMK_PLAYER_SEX, else DEFAULT_PLAYER_SEX.
        """
        frame: dict[str, str] = {}
        if self.player_name:
            frame["name"] = self.player_name
        frame["sex"] = (self.player_sex or normalize_sex(os.environ.get("MMK_PLAYER_SEX")) or DEFAULT_PLAYER_SEX)
        return frame

    def _read_infonpc(self, event: TypedEvent) -> None:
        """Apply one `infonpc` list: who is in earshot, who is dead, and who may stay a conversation partner.

        The partner is released when they are far away, no longer listed, or dead. A name marked dead stays
        dead (and out of the active list) until a later list shows it without the mark.
        """
        beings = parse_being_list(event.raw_data, event.parsed_data)
        if beings is None:
            return
        self._beings = beings
        self._list_version += 1
        in_range: dict[str, bool] = {}
        all_dead: dict[str, bool] = {}  # two of one name (creatures): dead only if every one is
        for being in beings:
            in_range[being.name] = in_range.get(being.name, True) and being.far_away
            all_dead[being.name] = all_dead.get(being.name, True) and "dead" in being.status
        for name, dead in all_dead.items():
            if dead:
                if name not in self._dead:
                    logger.info("%s is dead: removed from the active agents", name)
                self._dead.add(name)
            else:
                self._dead.discard(name)
        self._earshot_beings = in_range
        for name in set(self._active_npc_ids) | set(self._unlisted):
            self._unlisted[name] = 0 if name in in_range else self._unlisted.get(name, 0) + 1
        held = self.partner.partner
        if held is not None and (held not in in_range or in_range[held] or held in self._dead):
            self.partner.clear()

    def situation(self) -> dict[str, list[str]]:
        """Who is fighting and what is hostile, for the shared scene in the prompt.

        in_combat: anyone the game lists as "(in combat)", plus any NPC the scene poll flags in combat.
        hostile: the beings the game lists as "(hostile)" (a creature or a person), a repeated name shown
        once with a count ("Bear x2"). The dead are never listed. A key is present only when it has someone.
        Everything here is the game's own flag; nothing is inferred.
        """
        fighting: list[str] = []
        hostile: dict[str, int] = {}
        for being in self._beings or []:
            if being.name in self._dead or "dead" in being.status:
                continue
            if "in combat" in being.status and being.name not in fighting:
                fighting.append(being.name)
            if "hostile" in being.status:
                hostile[being.name] = hostile.get(being.name, 0) + 1
        if self.scene is not None:
            known = {key_of(n): n for n in [*self._active_npc_ids, *(b.name for b in (self._beings or []))]}
            for npc in self.scene.npcs:
                name = known.get(key_of(npc.name), npc.name)     # the poller says `delphine`, the game's lists say Delphine
                if npc.in_combat and name not in self._dead and name not in fighting:
                    fighting.append(name)
        out: dict[str, list[str]] = {}
        if fighting:
            out["in_combat"] = fighting
        if hostile:
            out["hostile"] = [f"{name} x{n}" if n > 1 else name for name, n in hostile.items()]
        return out

    def _cache_narrative(self, event: TypedEvent, routed_agents: list[str]) -> None:
        """Cache an event for the NPCs who perceived it, if it is something that happened.

        State events (`infonpc`, stats, registrations) are not cached. The player's own speech is not either: it is
        the turn's `player_input`, each hearer's dialogue history and a memory. A line an NPC said is perceived by
        its listener and the companions the game lists as near (its speaker has it in her own history); an item transfer by both parties; any
        other event by the NPC(s) it was routed to, or by everyone present when it has no owner.
        """
        if not event_kinds.is_narrative(event.event_type):
            return
        if event_kinds.is_players_speech(event, self._active_npc_ids):
            return
        text = event_kinds.clip(event_kinds.describe(event, self._is_non_agent))
        if not text:
            return
        pd = event.parsed_data or {}
        audience: set[str] | None = set(routed_agents) if routed_agents else None
        if audience is not None and event.event_type == "_speech":
            audience |= {c for c in pd.get("companions", []) if c and not self._is_non_agent(c)}
            audience.discard(pd.get("speaker", ""))  # she knows what she said: it is in her own history (record_npc_speech), not news
        elif event.event_type == "itemtransfer":
            audience = (audience or set()) | {str(pd[k]) for k in ("source", "dest") if pd.get(k)}
        if audience is not None:
            audience = {a for a in audience if not self._is_non_agent(a)}
            if not audience:
                return
        self.ledger.append(event, text, audience)

    def unseen_events(self, agent_id: str, exclude: "set[int] | frozenset[int]" = frozenset()) -> tuple[list[str], int]:
        """(what this NPC has not seen, oldest first, as sentences; the ledger position they were read at).

        `exclude` is a set of `id(event)` already shown another way (the group's shared events). The position is
        what to hand to `ledger.mark_seen` once a prompt showing these has actually been answered.
        """
        upto = self.ledger.last_seq()
        return [e.text for e in self.ledger.unseen(agent_id, exclude)], upto

    def scene_view(self) -> SceneView:
        """This tick's view of the scene for the wake detector (progeny/src/wakes.py): where the player is, who the game
        lists (and who is far away), who is hostile or fighting, and which NPCs are present. The dead are in none of it."""
        listed: dict[str, bool] = {}
        hostile: dict[str, int] = {}
        hostile_near: set[str] = set()
        for being in self._beings or []:
            if being.name in self._dead or "dead" in being.status:
                continue
            listed[being.name] = listed.get(being.name, True) and being.far_away  # far only if every one is
            if "hostile" in being.status:
                hostile[being.name] = hostile.get(being.name, 0) + 1
                if not being.far_away:
                    hostile_near.add(being.name)
        return SceneView(
            location=self.current_location, list_version=self._list_version, listed=listed, hostile=hostile,
            hostile_near=frozenset(hostile_near), in_combat=frozenset(self.situation().get("in_combat", [])),
            registered=frozenset(n for n in self._active_npc_ids if n not in self._dead),
            hostile_facts=self.hostile_facts())

    def _is_non_agent(self, name: object) -> bool:
        """True for names that must never become an agent: the built-in set, placeholders, the player's name."""
        return _is_non_agent(name) or (self.player_name is not None and name == self.player_name)

    def registration(self, name: str) -> Optional[dict]:
        """The latest `addnpc` registration seen for this NPC (parsed), or None."""
        return self._registrations.get(name)

    def absent_npcs(self) -> frozenset[str]:
        """Registered NPCs the game's lists have stopped showing: missing from ABSENT_AFTER_LISTS lists in a row.

        Falcon never removes an NPC from its registry until the session resets, so `active_npc_ids` holds NPCs the player left
        behind. Nothing is removed here: this says who is not actually around, for the parts that should not wake or address
        someone who is not (the idle worker and the heartbeat). Empty until the game has sent a list.
        """
        if self._earshot_beings is None or ABSENT_AFTER_LISTS <= 0:
            return frozenset()
        return frozenset(name for name, missed in self._unlisted.items()
                         if missed >= ABSENT_AFTER_LISTS and name in self._active_npc_ids)

    def present_npc_ids(self) -> list[str]:
        """The registered NPCs that are not absent, in registry order."""
        absent = self.absent_npcs()
        return [n for n in self._active_npc_ids if n not in absent]

    def earshot_ids(self) -> Optional[frozenset[str]]:
        """NPCs within earshot per the latest `infonpc` (in range and not far away); None if never seen one.

        Falcon sends `infonpc` as the game's list of beings in range, each possibly marked far away. The
        reading that "in range and not far away" means "can hear the player" is an inference.
        """
        if self._earshot_beings is None:
            return None
        return frozenset(name for name, far in self._earshot_beings.items()
                         if not far and name not in self._dead)

    def hearers_of_player(self, turn_context: TurnContext) -> list[str]:
        """The NPCs who heard the player's line: only those in hearing range, in the active order.

        Everything the game says about hearing is used: the NPC the player faced (`listener`) and the
        `companions` of the player's own `_speech` (the DLL's list of who was near), plus everyone the latest
        `infonpc` lists in range and not far away. The dead are not active and never hear. With neither source
        (a typed line, or no `infonpc` yet) everyone present is taken to have heard, as before.
        """
        active = turn_context.active_npc_ids
        heard: set[str] = set()
        ctx = turn_context.addressing_context
        if ctx is not None and ctx.get("speaker", "") not in active:  # the player's own speech, not an NPC's line
            for name in [ctx.get("listener", ""), *ctx.get("companions", [])]:
                if name in active:
                    heard.add(name)
        earshot = self.earshot_ids()
        if earshot is not None:
            heard |= {name for name in active if name in earshot}
        elif not heard:
            heard = set(active)
        return [name for name in active if name in heard]

    def _addressing_context(self) -> dict | None:
        """The _speech context to resolve this turn's addressee from, or None.

        A context from the player's own speech counts only if it arrived since the previous turn;
        otherwise a typed line would inherit the listener of an utterance from several turns ago.
        A context whose speaker is an NPC (canned dialogue) is kept: "the last NPC who spoke to the
        player" stays meaningful for a reply that follows it.
        """
        ctx = self._speech_earshot
        if ctx is None:
            return None
        if self._player_speech_since_turn:
            return ctx
        return ctx if ctx.get("speaker", "") in self._active_npc_ids else None

    def flush_turn(self) -> TurnContext:
        """
        Flush accumulated state and return a TurnContext for prompt building.

        Snapshots per-agent event buffers (copies event lists) so the returned
        TurnContext is independent of live state. Dialogue history and group
        memory persist across turns (they're the cross-turn timeline).
        """
        player_input = self._pending_player_input or ""
        # Snapshot: copy each buffer's events so clearing doesn't affect the context
        snapshot_buffers: dict[str, AgentBuffer] = {}
        for agent_id, buf in self._agent_buffers.items():
            snap = AgentBuffer(agent_id=agent_id)
            snap.events = list(buf.events)
            snap.dialogue_history = buf.dialogue_history  # Shared ref is OK — persists
            snapshot_buffers[agent_id] = snap

        addressing_context = self._addressing_context()
        self._player_speech_since_turn = False
        context = TurnContext(
            player_input=player_input,
            agent_buffers=snapshot_buffers,
            active_npc_ids=list(self._active_npc_ids),
            world_events=list(self._world_events),
            session_events=list(self._session_events),
            group_memory=self._group_memory,  # Shared ref — persists across turns
            presence_changes=PresenceChanges(
                entered=self._presence_entered,
                exited=self._presence_exited,
            ),
            addressing_context=addressing_context,
            situation=self.situation(),
            player=self.player_frame(),
            location=self.current_location,
        )
        # Clear tick-level buffers; agent buffers persist structure but clear events
        for buf in self._agent_buffers.values():
            buf.clear()
        self._world_events.clear()
        self._session_events.clear()
        self._pending_player_input = None
        return context

    def distance_to_player(self, name: str) -> Optional[float]:
        """Game units from the player to this NPC per the latest scene poll, or None (no poll, or not in it).

        The poller writes some names in lower case (`delphine` for Delphine), so names are matched without case.
        """
        if self.scene is None:
            return None
        key = key_of(name)
        for npc in self.scene.npcs:
            if key_of(npc.name) == key:
                return npc.distance
        return None

    def within_range_of_player(self, name: str, units: float) -> Optional[bool]:
        """Is this NPC within `units` of the player, by the latest scene poll? None when there is no poll.

        The poll lists the nearest agents; one it does not list is farther than the nearest it does (or beyond its radius), so with a
        poll an NPC that is not in it is out of range, not unknown.
        """
        if self.scene is None:
            return None
        distance = self.distance_to_player(name)
        return False if distance is None else distance <= units

    def is_far_away(self, name: str) -> Optional[bool]:
        """True when the latest `infonpc` list marks this NPC "(far away)" OR does not list it at all (out of range).

        None only before the game has sent any list. An NPC that is registered but not listed has left the
        player's range, so it counts as far (Ken, 2026-12-19); the list arrives every few seconds, so a newcomer
        counts as far until the next one.
        """
        if self._earshot_beings is None:
            return None
        return self._earshot_beings.get(name, True)

    def record_agent_output(
        self,
        agent_id: str,
        utterance: str,
        harmonic_state: "HarmonicState | None" = None,
        felt: "list[float] | None" = None,
        unsaid: str = "",
    ) -> None:
        """Record LLM-generated output into agent's dialogue history and
        the shared group timeline.

        `unsaid` is a cut-off line's private note of what it had still to say: it is added to the speaker's
        own history entry only (marked `interrupted`), never to the shared timeline. What the NPC does about
        it is its own choice. It ages out with the entry when the verbatim window slides.

        Behavior adoption: adopted as the agent's own output (role=assistant).
        felt_at_speaking carries the speaker's 15d fast buffer at output time,
        encoding the emotional state from which the utterance emerged. This
        is the self-perspective: how it felt to say this. `felt` is that vector
        when it was captured earlier (a line remembered only after Falcon has
        settled it, progeny/src/line_ledger.py); otherwise it is read from
        `harmonic_state` now.
        """
        buf = self._get_or_create_buffer(agent_id)
        entry: dict = {"role": "assistant", "content": utterance}
        if felt is None and harmonic_state is not None:
            felt = _felt_vector(harmonic_state, agent_id)
        if felt:
            entry["felt_at_speaking"] = felt
        if unsaid:
            entry["interrupted"] = True
            entry["unsaid"] = unsaid
        buf.dialogue_history.append(entry)
        # Group timeline — everyone present heard this NPC speak.
        # No felt state here: this is the objective record, not the
        # speaker's subjective experience.
        self._group_memory.verbatim.append(
            {"role": agent_id, "content": utterance}
        )

    def record_npc_speech(
        self,
        agent_id: str,
        text: str,
        harmonic_state: "HarmonicState | None" = None,
    ) -> None:
        """Record canned NPC speech (from _speech events) into dialogue history.

        Behavior adoption: externally-generated NPC dialogue is adopted as
        the agent's own output. felt_at_speaking is included when harmonic_state
        is available, giving the canned line an emotional fingerprint.
        """
        buf = self._get_or_create_buffer(agent_id)
        entry: dict = {"role": "assistant", "content": text}
        if harmonic_state is not None:
            felt = _felt_vector(harmonic_state, agent_id)
            if felt:
                entry["felt_at_speaking"] = felt
        buf.dialogue_history.append(entry)
        self._group_memory.verbatim.append(
            {"role": agent_id, "content": text}
        )

    def record_heard_line(
        self,
        speaker: str,
        text: str,
        hearers: "list[str]",
        harmonic_state: "HarmonicState | None" = None,
    ) -> None:
        """Record a line an NPC said to nobody in particular into the dialogue history of each NPC that heard it.

        The same shape as a player's overheard line (`record_player_input`): a private `user` entry, attributed, with
        felt_at_receiving (how it landed for THAT hearer). The shared timeline is not touched: the speaker's own record
        of the line (`record_agent_output` / `record_npc_speech`) already put it there. The speaker never hears itself.
        """
        for name in hearers:
            if name == speaker or self._is_non_agent(name):
                continue
            entry: dict = {"role": "user", "content": f"{speaker} said: {text}"}
            if harmonic_state is not None:
                felt = _felt_vector(harmonic_state, name)
                if felt:
                    entry["felt_at_receiving"] = felt
            self._get_or_create_buffer(name).dialogue_history.append(entry)

    def record_player_input(
        self,
        text: str,
        harmonic_state: "HarmonicState | None" = None,
        hearers: "list[str] | None" = None,
        addressing_context: "dict | None" = None,
    ) -> None:
        """Record player input into dialogue history for NPCs in earshot.

        `hearers` (from hearers_of_player) is the set that heard it this turn; the NPC the game says the player
        faced (`addressing_context['listener']`) gets the plain line and the other hearers see it as overheard.
        Without it the old rule applies: the long-lived `_speech_earshot`, or everyone present for typed input.

        Each NPC that heard the player gets a private entry with felt_at_receiving
        — how it landed for THEM specifically (the other-perspective). NPCs outside
        earshot get nothing.

        Player input is NOT recorded in _group_memory.verbatim: it already appears
        verbatim in the payload's player_input field, and per-NPC framing belongs
        in private Layer 2, not the shared objective record. Keeping group_memory
        as NPC-speech-only makes shared_recent grow more slowly and more cacheable.
        """

        if hearers is not None:
            # The hearing set for THIS turn (hearers_of_player), not the long-lived `_speech_earshot`.
            # An NPC's canned line (its `speaker` is an active NPC) is not the player's own speech.
            player_ctx = (addressing_context if addressing_context is not None
                          and addressing_context.get("speaker", "") not in self._active_npc_ids else None)
            faced = (player_ctx or {}).get("listener", "")
            addressee = faced if faced in hearers else ""
            for name in hearers:
                if self._is_non_agent(name):
                    continue
                if player_ctx is not None and name != addressee:
                    content = f"Player [to {addressee or 'someone'}]: {text}"  # overheard
                else:
                    content = text
                entry = {"role": "user", "content": content}
                if harmonic_state is not None:
                    felt = _felt_vector(harmonic_state, name)
                    if felt:
                        entry["felt_at_receiving"] = felt
                self._get_or_create_buffer(name).dialogue_history.append(entry)
            return

        # Per-NPC dialogue history — earshot-filtered (experience layer).
        # Each entry carries felt_at_receiving: how the player's words landed
        # for that specific NPC (their harmonic state at reception time).
        ctx = self._speech_earshot
        if ctx is not None:
            addressee = ctx.get("listener", "")
            companions = ctx.get("companions", [])

            # Addressee hears the player directly.
            if addressee and not self._is_non_agent(addressee):
                buf = self._get_or_create_buffer(addressee)
                entry: dict = {"role": "user", "content": text}
                if harmonic_state is not None:
                    felt = _felt_vector(harmonic_state, addressee)
                    if felt:
                        entry["felt_at_receiving"] = felt
                buf.dialogue_history.append(entry)

            # Companions in earshot overheard it.
            for comp in companions:
                if comp and not self._is_non_agent(comp) and comp != addressee:
                    buf = self._get_or_create_buffer(comp)
                    target = addressee or "someone"
                    entry = {"role": "user",
                             "content": f"Player [to {target}]: {text}"}
                    if harmonic_state is not None:
                        felt = _felt_vector(harmonic_state, comp)
                        if felt:
                            entry["felt_at_receiving"] = felt
                    buf.dialogue_history.append(entry)
        else:
            # No speech context — fallback to all active NPCs (typed input).
            for agent_id in self._active_npc_ids:
                if not self._is_non_agent(agent_id):
                    buf = self._get_or_create_buffer(agent_id)
                    entry = {"role": "user", "content": text}
                    if harmonic_state is not None:
                        felt = _felt_vector(harmonic_state, agent_id)
                        if felt:
                            entry["felt_at_receiving"] = felt
                    buf.dialogue_history.append(entry)

    def _extract_agent_ids(self, event: TypedEvent) -> list[tuple[str, str]]:
        """
        Extract agents involved in this event with their perspective role.

        Returns list of (agent_id, role) tuples. Role is one of:
          "speaker"  — agent produced this dialogue (adoption: role=assistant)
          "listener" — dialogue was directed at this agent (adoption: role=user)
          "owner"    — non-dialogue event about this agent (no adoption)

        Uses structural data from Falcon's parsers — no semantic interpretation.
        """
        parsed = event.parsed_data
        if parsed is None:
            return []

        event_type = event.event_type
        results: list[tuple[str, str]] = []

        # Speech events — speaker + listener
        if event_type == "_speech":
            speaker = parsed.get("speaker", "")
            if speaker:
                results.append((speaker, "speaker"))
            listener = parsed.get("listener", "")
            if listener:
                results.append((listener, "listener"))
            return results

        # Chat events — speaker + listener
        if event_type == "chat":
            speaker = parsed.get("speaker", "")
            if speaker:
                results.append((speaker, "speaker"))
            listener = parsed.get("listener", "")
            if listener:
                results.append((listener, "listener"))
            return results

        # NPC registration (prefix match — DLL may send addnpc variants)
        if event_type.startswith("addnpc") and "name" in parsed:
            return [(parsed["name"], "owner")]

        # Stats update
        if event_type == "updatestats" and "npc_name" in parsed:
            return [(parsed["npc_name"], "owner")]

        # Item transfer — source is the acting agent
        if event_type == "itemtransfer" and "source" in parsed:
            return [(parsed["source"], "owner")]

        return []

    def _adopt_dialogue(self, event: TypedEvent, agent_id: str, role: str) -> None:
        """Adopt dialogue into an agent's history based on perspective.

        Speaker: role=assistant — the agent said this (behaviour adoption).
        Listener: role=user with speaker attribution — directed speech received.
        Owner: no adoption (non-dialogue events).

        _speech events are handled separately by record_npc_speech() which
        uses the clean parsed speech text instead of the raw JSON envelope.
        This method only handles chat events for speaker/listener adoption.
        """
        if role == "owner" or event.event_type not in _DIALOGUE_TYPES:
            return
        # _speech adoption is handled by record_npc_speech() — skip here
        # to avoid double-recording and to use clean parsed text.
        if event.event_type == "_speech":
            return
        parsed = event.parsed_data
        if parsed is None:
            return
        speech = parsed.get("speech", "")
        if not speech:
            return

        buf = self._get_or_create_buffer(agent_id)
        if role == "speaker":
            buf.dialogue_history.append({"role": "assistant", "content": speech})
        elif role == "listener":
            speaker_name = parsed.get("speaker", "Unknown")
            buf.dialogue_history.append(
                {"role": "user", "content": f"{speaker_name} [to you]: {speech}"}
            )

    # ------------------------------------------------------------------
    # Earshot proximity tracking
    # ------------------------------------------------------------------

    def _update_earshot(self, event: TypedEvent) -> None:
        """Update earshot bitvectors from _speech companion data.

        The SKSE _speech event carries companions[] — the NPCs within
        hearing distance. Set reciprocal earshot bits for the speaker
        and all companions so each knows who else was present.
        """
        if event.event_type != "_speech" or event.parsed_data is None:
            return
        parsed = event.parsed_data
        speaker = parsed.get("speaker", "")
        companions = parsed.get("companions", [])

        # Build earshot group: speaker + companions, excluding non-agents
        earshot_group: list[str] = []
        if speaker and not self._is_non_agent(speaker):
            earshot_group.append(speaker)
        for comp in companions:
            if comp and not self._is_non_agent(comp):
                earshot_group.append(comp)
        if not earshot_group:
            return

        group_mask = self._earshot_index.mask_for_all(earshot_group)
        for name in earshot_group:
            buf = self._get_or_create_buffer(name)
            buf.earshot_bits |= group_mask

    def _update_coarse_earshot(self, active_npc_ids: list[str]) -> None:
        """Set coarse earshot bits from loaded-cell proximity.

        All active NPCs in the same loaded cells are potential earshot
        candidates. Only updates agents that already have buffers to
        avoid creating empty ones from bulk NPC lists.
        """
        npc_ids = [nid for nid in active_npc_ids if not self._is_non_agent(nid)]
        if not npc_ids:
            return
        group_mask = self._earshot_index.mask_for_all(npc_ids)
        for name in npc_ids:
            if name in self._agent_buffers:
                self._agent_buffers[name].earshot_bits |= group_mask

    def _get_or_create_buffer(self, agent_id: str) -> AgentBuffer:
        """Get or create an agent buffer."""
        if agent_id not in self._agent_buffers:
            self._agent_buffers[agent_id] = AgentBuffer(agent_id=agent_id)
        return self._agent_buffers[agent_id]

    def _record_fact(self, event: TypedEvent, present_ids: list[str]) -> None:
        """Create a fact from an event and set knowledge bits for present NPCs.

        Speech events additionally propagate to companions in earshot.
        Location events supersede the previous location fact.
        """
        if self._fact_pool is None:
            return

        # For _speech, prefer the parsed speech text — storing the raw
        # JSON envelope (audios path, companions list, etc.) as a fact
        # would pollute retrieval with non-utterance noise.
        if event.event_type == "_speech" and event.parsed_data:
            content = (event.parsed_data.get("speech") or "").strip()
            if not content:
                content = event.raw_data
        else:
            content = event.raw_data

        if not content:
            return

        category = "event"
        if event.event_type == "location":
            category = "location"
        elif event.event_type == "_speech":
            category = "speech"
        elif event.event_type in ("_quest", "_uquest", "quest"):
            category = "quest"

        fact = self._fact_pool.add_fact(
            content=content,
            category=category,
            game_ts=event.game_ts,
            knower_ids=present_ids,
        )

        # Speech: also propagate to companions in earshot
        if event.event_type == "_speech" and event.parsed_data:
            companions = [c for c in event.parsed_data.get("companions", []) if not self._is_non_agent(c)]
            if companions:
                self._fact_pool.propagate_earshot(fact.fact_id, companions)

    def _handle_reset(self) -> None:
        """Handle init/wipe — clear all agent buffers, world state, and group memory."""
        logger.info("Session reset — clearing all agent buffers and group memory")
        self._agent_buffers.clear()
        self._world_events.clear()
        self._group_memory = TieredMemory()
        self._prev_active_npc_ids = set()
        self.current_location = "Unknown"
        self._earshot_index = NpcBitIndex()
        self._speech_earshot = None
        self._speech_earshot_ts = None
        self._player_speech_since_turn = False
        self._beings = None
        self._earshot_beings = None
        self._list_version = 0
        self._health.clear()
        self._unlisted.clear()
        self._dead.clear()
        self._registrations.clear()
        self.scene = None
        self._hostile_track.reset()
        self.partner.clear()
        self.ledger.reset()
