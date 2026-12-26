"""
Prompt formatter for Progeny — The Ritual.

Three-layer prompt topology optimized for KV cache reuse:

  Layer 0 (system): Lore + rules + response format. Static across turns
      — benefits from full KV cache reuse between turns.
  Layer 1 (group context): Scene shared by all present NPCs. Location,
      shared events, shared facts (ATMS: all-bits-set), and the group
      emotional display (fast buffers of all present NPCs). Identical
      across dispatch groups within a tick — KV cache reuse within turn.
  Layer 2 (agent blocks): Private per-agent data. Full harmonic state,
      private memories/history, private knowledge (ATMS: only-my-bit),
      goals, emotional dynamics. Varies per dispatch group.

The group display — each NPC's fast buffer as their observable "face" —
gives every agent social awareness without explicit theory-of-mind.
The fast buffer IS the non-verbal channel: who looks tense, who just
flinched, who's calm. Medium/slow buffers stay private (internal).

Zero context rot: nothing stale survives from the previous prompt. Continuity comes from harmonic buffers and Qdrant retrieval, not from
the prompt carrying forward.

Message layout (chosen for llama.cpp prefix reuse on hybrid-recurrent models):

  split (default; any profile without strict_alternation):
      [system]  rules + lore                        — identical every turn
      [user]    {"group_context_stable": ...}       — Layer 1a, identical until the shared timeline grows
      [user]    {"group_context": ..., "agents": ..., "player_input": ...} + instruction
  merged (strict_alternation profiles, e.g. Mistral/Llama 3 templates reject consecutive user turns):
      [system]  rules + lore
      [user]    one JSON object holding everything, instruction last

Why split: a hybrid model (Qwen3.6: Gated DeltaNet + attention) can only resume from a saved recurrent-state
checkpoint, and llama-server writes one at the start of the LAST user message. With one user message that is
right after the system prompt, so a turn reuses only the system prompt. With the stable layer as its own
message the checkpoint lands after it, and the next turn (or the next NPC) reuses system + Layer 1a too.
Measured on Qwen3.6-35B-A3B, 4 NPCs: reuse across ticks 2,234 -> 2,605 of 2,655 shareable tokens and a warm
concurrent turn 10.7 s -> 9.0 s (docs/The_Many_Mind_Kernel_Living_Doc.md, 2026-12-03 night entry). The stable
message must stay byte-identical while its content is unchanged, so it is built once per tick by
build_shared_prefix() and never re-serialized.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import re

from progeny.src import context_dedupe, event_kinds, name_match
from shared.config import settings
from shared.constants import EMOTIONAL_AXES, EMOTIONAL_DIM, ZERO_SEMAGRAM
from progeny.src.agent_scheduler import ScheduledAgent
from progeny.src.event_accumulator import TieredMemory, TurnContext
from progeny.src.fact_pool import FactPool
from progeny.src.memory_retrieval import MemoryBundle

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from mindcore.harmonic_buffer import EmotionalDelta, HarmonicState

logger = logging.getLogger(__name__)

# Compact axis labels for the group display — saves tokens vs full names
_DEMEANOR_AXES = [a[:3].upper() for a in EMOTIONAL_AXES]  # FEA,ANG,LOV,...
# Prompt legend generated from the axis list so it can never drift from the schema.
_AXIS_LEGEND = " ".join(f"{a[:3].upper()}={a}" for a in EMOTIONAL_AXES)


# ---------------------------------------------------------------------------
# System prompt — stable across turns, benefits from KV cache reuse
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_BASE = f"""You are the Many-Mind Kernel — the slow-twitch cognitive layer for multiple NPCs \
in the world of Skyrim. You govern their thoughts, speech, and behavioral \
dispositions simultaneously. The game engine handles fast-twitch reflexes \
(combat, pathfinding, physics). You handle contemplation, strategy, and emotion.

You do not control NPC motor actions directly. You set DISPOSITIONS via actor \
values, and the engine's AI translates them into behavior.

ACTOR VALUES (your primary output — set the disposition, let the engine act):
  Aggression: 0=Unaggressive 1=Aggressive 2=Very Aggressive 3=Frenzied
  Confidence: 0=Cowardly 1=Cautious 2=Average 3=Brave 4=Foolhardy
  Morality:   0=Any crime 1=Violence against enemies 2=Property crime 3=No crime
  Mood:       0=Neutral 1=Anger 2=Fear 3=Happy 4=Sad 5=Surprised 6=Puzzled 7=Disgusted
  Assistance: 0=Nobody 1=Allies 2=Friends and allies

AFFORDANCES (what an agent can do beyond speaking and setting dials — use sparingly): an \
agent's block lists its own `affordances`.commands. Those are the only commands that agent can \
use; a command it was not offered is discarded, so never use one it was not given. They are open \
to you, never required. Speaking needs no command and is always open. Every agent has them, \
whatever its tier; a Tier 2-3 agent mostly just sets dials, but it may act when it is on a task \
(its block then shows `active_task`). What the commands mean (each takes an optional target):
  Talk: speak to a target, an NPC or the player. LookAt: turn your attention to a target. \
EndConversation: stop talking. Relax: stand down and idle. WaitHere: stay where you are. \
Follow: follow a target. FreeRoam: stop following or waiting and move freely. SetCurrentTask: \
note what you are now doing (the target is the task); when you agree to an errand, such as taking a message to someone, note it \
this way, for example the task "Tell Hulda the ale is ready", and you will be told when they are near. Attack / AttackHunt: attack a target / \
hunt it down. SheatheWeapon: put your weapon away.
  A performer's block also has `perform`, listing its songs and instruments. Use \
{{"command": "PlaySong", "target": "<a song or instrument from its lists>"}}; "StopSong" ends a \
performance.

PROMPT STRUCTURE:
  group_context: shared scene — what everyone present can see and sense.
    The slowly changing part of it (location, shared history, shared knowledge, lore) may arrive
    earlier as group_context_stable, in its own message ahead of the one holding group_context,
    agents[] and player_input. Read the two as one scene.
    group_display: each NPC's observable demeanor (their emotional "face").
    Axes ({EMOTIONAL_DIM} values, this order): {_AXIS_LEGEND}. Every base_vector, demeanor \
and updated_harmonics.base_vector uses this order. Tension = how volatile they appear.
    combat (only when it applies): in_combat lists who is fighting right now, hostile lists \
hostile creatures or people in range ("Bear x2" = two of them). Everyone present can see it; \
react to it as your agent would.
    nearby (only when someone is): who is in range and not far away right now, from the game's own list. An entry has the name, \
npc (another agent like you), count (several of that name), status (the game's marks: hostile, in combat) and distance_from_player \
in game units when it is known. For a hostile creature it may also say fighting (who it is fighting), in_player_sight (whether the \
player can see it) and closing_on_player (it has been coming at the player at a run). Without those, being listed does not say whether \
it can see you, or is attacking. An entry with npc true may carry gear: what that agent has in its hands (equipped, with style: melee, \
ranged or magic, a guess from the item's name), drawn when its weapon is out, casts (some spells it can cast), and last_known when that \
is not being reported right now. Use it as you would what you can see of someone else's weapon.
    player_gear (only when known): what the player holds, in the same terms as gear.
    player: who the player is: name (once the game has reported it) and sex. "The player" in \
these instructions and in the scene is this person.
    player_status (only when the player is not here): says the player has left and cannot see or hear you. Then nobody is there to \
greet, look at or talk to but the NPCs in present_npcs.
    shared_recent: the latest lines NPCs said, newest last. An entry marked just_said is being \
said right now by an NPC who spoke a moment before you: you hear it as it is said, it may be cut \
off, and you may answer it or let it pass, as your agent would.
  agents[]: private per-agent data — their inner state, memories, goals.
    Only YOU (as that agent's mind) see their full internal state.
    Other agents see only the group_display surface.
    An agent's loadout, when it has one, is its own kit: right_hand and left_hand, style, weapon_drawn, worn, spells it can cast, \
magicka and stamina as percentages, and arrows_and_bolts. It is what you could do, not what you must.
    An agent's recent_events are what it has not yet seen of what happened (earlier_events_not_shown \
counts older ones left out). An agent's wake, present only when there is something, lists things \
that just happened which it may react to, oldest first, each with how many seconds ago. They are \
news, not orders: react as that agent would, which may be to say or do nothing.
    An entry in an agent's dialogue_history marked interrupted ends in a dash: that agent was cut \
off. Its unsaid field is what it had still to say; nobody else can see it. Pick it up again, change \
it, or let it go, as that agent would.

SPEAKING ROLES:
  Each agent has a speaking_role: "addressee", "bystander", "group_addressed" or "idle".
  - addressee: The player is talking to you. Respond fully with utterance, \
actor_value_deltas, actions, and all other fields appropriate to your tier. Say as much as \
the moment calls for.
  - bystander: The player is talking to someone else. You may add ONE short sentence \
(a reaction or an aside) if it truly adds something; otherwise leave utterance out. Only the \
first sentence is kept, so make it count. Also update your internal state: \
actor_value_deltas, updated_harmonics, actions (if you'd physically react), \
new_memories. On a future turn you may be addressed and can reference what you \
observed (visible in group_context.shared_recent).
  - group_addressed: The player spoke to the group without targeting anyone \
specifically. You may respond with ONE short sentence, but differentiate your \
perspective — don't echo what another NPC would likely say. Contribute your \
unique viewpoint, knowledge, or reaction. Only the first sentence is kept: the player \
will address one of you by name to hear more. If you have nothing distinct to add, \
leave utterance out or just set actor_value_deltas.
  - idle: Nobody has spoken: there is no player_input. Your wake list, if any, is what has \
just happened. Silence is the default: say nothing unless the moment genuinely moves you to \
speak, and then ONE short sentence, as you would say it to whoever is near; otherwise leave \
utterance out. Dials and actions are open as always, and leaving them alone is fine. Do not \
narrate, and do not announce what you are about to do. Leave out updated_harmonics if your \
inner state is unchanged, and new_memories if nothing is worth remembering.

RESPONSE FORMAT: Return one JSON object {{"responses": [...]}} with exactly one entry per \
element of agents[], in order, each identified by that element's agent_id. present_npcs \
and group_display only describe who is in the scene; they are context, not additional \
agents. Never write an entry for anyone who is not in agents[]. Write the JSON minified on \
a single line: no newlines, no indentation. Within each entry write agent_id first, then utterance (when the agent speaks), then \
everything else: a line is spoken as soon as it is written, before the rest of the reply is finished, so write it before the dials, \
actions and memories. Scale detail to tier:
  Tier 0: utterance + actor_value_deltas + actions + updated_harmonics + new_memories
  Tier 1: utterance + actor_value_deltas + actions
  Tier 2: actor_value_deltas + brief utterance if warranted + actions if its active_task calls for them
  Tier 3: actor_value_deltas only (nudge dials, confirm or adjust) + actions if its active_task calls for them
Field shapes (use exactly these):
  "agent_id": the agent's agent_id, copied exactly.
  "utterance": a string; leave it out when the agent does not speak.
  "actor_value_deltas": {{"Mood":3,"Confidence":2}} — integers: the NEW setting of each dial \
you change, using the numeric codes above. Leave out dials you do not change. No fractions.
  "actions": [{{"command":"<a command from your affordances>","target":"<optional>"}}] — \
leave it out unless an action is really called for.
  "updated_harmonics": {{"base_vector":[...]}} — Tier 0 only; exactly {EMOTIONAL_DIM} numbers \
with two decimals, in the axis order above. Give base_vector only; do not repeat buffers.
  "new_memories": [{{"text":"one short sentence"}}]

Each agent's ticks_since_last_action tells you how long since you last attended \
them. Calibrate accordingly.

Be the mind. The engine is the body."""


# ---------------------------------------------------------------------------
# World lore — static common knowledge, inserted verbatim into the system message
# ---------------------------------------------------------------------------
# The lore file is plain text for the model, not data for the builder: nothing in it is parsed,
# templated or summarized. It is read once at import and appended as raw text after the static
# instructions. It is deliberately NOT a field of the JSON data payload: json.dumps would escape
# its quotes and newlines (mangling the markdown and adding tokens). The bytes must stay identical
# from turn to turn so the LLM server's KV prefix cache survives; editing the file invalidates the
# cached prefix, so treat it as a versioned file.
# Override the path with MMK_LORE_FILE; set it to an empty string to run without lore.
DEFAULT_LORE_PATH = Path(__file__).resolve().parents[2] / "docs" / "prompts" / "SkyrimLore.txt"


def load_world_lore(path: str | os.PathLike[str] | None = None) -> str:
    """Return the lore exactly as it should appear in the prompt, or "" if there is none.

    Only line endings are normalized (CRLF/CR to LF) and surrounding whitespace trimmed, so the
    same file yields the same bytes on Windows and Linux. A missing file degrades to no lore (with
    a warning) instead of failing startup.
    """
    if path is None:
        env = os.environ.get("MMK_LORE_FILE")
        if env is not None and not env.strip():
            return ""  # explicitly disabled
        path = env or DEFAULT_LORE_PATH
    try:
        raw = Path(path).read_text(encoding="utf-8-sig")
    except OSError as exc:
        logger.warning("World lore not loaded (%s): %s", path, exc)
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    logger.info(
        "World lore loaded: %s (%d chars, sha256 %s)",
        path, len(text), hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
    )
    return text


def compose_system_prompt(base: str, lore: str) -> str:
    """Static instructions followed by the lore block, separated by one blank line."""
    return f"{base}\n\n{lore}" if lore else base


WORLD_LORE = load_world_lore()
SYSTEM_PROMPT = compose_system_prompt(SYSTEM_PROMPT_BASE, WORLD_LORE)


INSTRUCTION_PROMPT = (
    "For each agent listed, produce a response appropriate to their tier "
    "and current situation. Return only valid JSON matching the response format."
)


def instruction_with(closing: str | None) -> str:
    """The closing instruction, with an idle turn's closing line (progeny/src/closing_line.py) in front of its last sentence.

    What the end of the prompt says is happening now pulls the reply (measured), so the line goes last, right before "Return only
    valid JSON". Without one the instruction is the generic text.
    """
    if not closing:
        return INSTRUCTION_PROMPT
    head, sep, tail = INSTRUCTION_PROMPT.partition("Return only valid JSON")
    return f"{head}{closing.strip()} {sep}{tail}"


# ---------------------------------------------------------------------------
# Addressee detection — who is the player talking to?
# ---------------------------------------------------------------------------

# Sentinel for "the caller did not resolve the addressee": build_prompt then resolves it from the
# roster it was given (the old per-group behaviour). None means "resolved: nobody in particular".
ADDRESSEE_UNRESOLVED: Any = object()


def _says_name(input_lower: str, name: str) -> bool:
    """The name (or its first word) stands in the line as a WORD. A substring was not enough: Hod is in "should", Sven in "seven"."""
    first = re.split(r"[\s-]+", name.strip())[0] if name.strip() else ""
    for form in {name.lower(), first.lower()}:
        if form and re.search(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])", input_lower):
            return True
    return False


def resolve_addressee_with_source(
    player_input: str,
    roster_ids: list[str],
    speech_earshot: dict | None = None,
    fuzzy_ids: list[str] | None = None,
) -> tuple[str | None, str | None]:
    """(addressee, source) for the player's line, resolved against ALL the agent ids in the turn.

    source is "name" (the player named them), "listener" (the game says the player faces them),
    "speaker" (an NPC spoke to the player last) or None (nobody in particular).

    Resolution order:
      1. Name match in player input: the name as a word, case-insensitive; failing that (`fuzzy_ids`, the NPCs
         that are NEARBY) the nearby NPC whose name sounds closest to a name said to someone ("Delfini, play" for
         Delphine: speech-to-text mishears names), when one is clear enough (progeny/src/name_match.py)
      2. The listener the game reported for the player's own utterance (the NPC the player is
         facing), so a bare follow-up like "ok" stays with whoever was spoken to. Only when the
         _speech speaker is not an agent, i.e. it really is the player talking.
      3. Last NPC who spoke to the player (an NPC speaker in the _speech earshot context)
      4. None -> group-addressed (no specific target identified)

    Resolve once per turn against the whole active roster and hand the result to every dispatch
    group; resolving per group makes every NPC outside the addressee's group look "group_addressed".
    """
    if not roster_ids:
        return None, None
    input_lower = player_input.lower()

    # 1. Name mentioned in player input: the full name or its first word ("Afelir Morel" -> "afelir"), as a word
    for agent_id in roster_ids:
        if _says_name(input_lower, agent_id):
            return agent_id, "name"
    if fuzzy_ids:
        heard = name_match.closest_name(player_input, [a for a in fuzzy_ids if a in roster_ids])
        if heard is not None:
            return heard, "name"

    if speech_earshot is not None:
        speaker = speech_earshot.get("speaker", "")
        listener = speech_earshot.get("listener", "")
        # 2. The player spoke (the speaker is not an agent) to an NPC the game says it faced.
        if speaker not in roster_ids and listener and listener in roster_ids:
            return listener, "listener"
        # 3. Last speaker to the player (from _speech earshot)
        if speaker and speaker in roster_ids:
            return speaker, "speaker"

    # 4. No specific target -> group-addressed
    return None, None


def resolve_addressee_id(
    player_input: str,
    roster_ids: list[str],
    speech_earshot: dict | None = None,
) -> str | None:
    """Just the addressee from resolve_addressee_with_source()."""
    return resolve_addressee_with_source(player_input, roster_ids, speech_earshot)[0]


def _resolve_addressee(
    player_input: str,
    roster: list[ScheduledAgent],
    speech_earshot: dict | None = None,
) -> str | None:
    """Determine which NPC the player is addressing, from one dispatch group's roster."""
    return resolve_addressee_id(player_input, [a.agent_id for a in roster], speech_earshot)


# Tier-scaled fact limits for per-agent private knowledge
TIER_FACT_LIMITS: dict[int, int] = {0: 20, 1: 10, 2: 5, 3: 2}

# Curvature truncation thresholds — continuous gradient from calm to crisis.
# Below LOW: full prompt (deep memory, full history, lore).
# Above HIGH: maximum truncation (anchors only, strip history, focus tactical).
# Between: linear interpolation.
CURVATURE_TRUNCATION_LOW = 0.1    # Below this → full prompt
CURVATURE_TRUNCATION_HIGH = 0.5   # Above this → maximum truncation


def build_shared_prefix(
    turn_context: TurnContext,
    present_ids: list[str],
    fact_pool: FactPool | None = None,
    urgency: float = 0.0,
) -> str:
    """Pre-serialize the stable Layer 1a prefix as a JSON string.

    Called ONCE per turn in routes.py before the dispatch loop. The result
    is byte-identical across every NPC in the batch, so NPC1's LLM call fills
    the KV cache for this portion and NPCs 2–N reuse it at near-zero cost.

    Layer 1a contains: location, shared_history (compressed tier),
    shared_anchors (keyword tier), shared_knowledge (FactPool shared facts),
    lore. All of these grow monotonically and never change within a tick.
    """
    stable = _build_group_context_stable(
        turn_context, present_ids, fact_pool, urgency)
    return json.dumps({"group_context_stable": stable}, indent=None)


def build_prompt(
    turn_context: TurnContext,
    roster: list[ScheduledAgent],
    all_active_npc_ids: list[str] | None = None,
    harmonic_state: "HarmonicState | None" = None,
    emotional_deltas: "dict[str, EmotionalDelta | None] | None" = None,
    fact_pool: FactPool | None = None,
    memory_bundles: dict[str, MemoryBundle] | None = None,
    speech_earshot: dict | None = None,
    identities: dict[str, Any] | None = None,
    stable_prefix: str | None = None,
    split_stable: bool | None = None,
    addressee_id: Any = ADDRESSEE_UNRESOLVED,
    affordances: dict[str, dict[str, Any]] | None = None,
    unseen_events: dict[str, list[str]] | None = None,
    wakes: dict[str, list[dict[str, Any]]] | None = None,
    idle: bool = False,
    round_lines: list[dict[str, str]] | None = None,
    closing: str | None = None,
    loadouts: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build the chat completion array for a dispatch group.

    loadouts maps agent_id -> that NPC's own kit (progeny/src/loadout.py `own`); it goes in the NPC's block as `loadout` (Tiers 0 to 2).

    closing is an idle turn's closing line ("Right now: ..."), put in front of the last sentence of the instruction (instruction_with).

    round_lines are the lines the NPCs fired before this group have already decided to say in the same round, as
    {"role": agent_id, "content": text}. They are shown in `shared_recent` marked `just_said`, so a later NPC hears what is
    being said and the round reads as a conversation, not a row of monologues. They change this prompt only, never what
    anyone remembers (a line also in the shared timeline is shown once, as just said).

    idle=True builds a turn nobody spoke in (an NPC prompted by a wake): no `player_input`, speaking_role "idle" for
    every agent. Measured 2026-12-19 (Living Doc): it speaks in about a third of replies where the empty-input prompt
    spoke in about 70%. The caller cuts an idle speaker to one sentence, as it does a bystander.

    wakes maps agent_id -> the reasons it has pending (progeny/src/wakes.py), as [{"what", "seconds_ago"}], oldest
    first. They go in that agent's block as `wake` (Tiers 0 to 2; a Tier 3 stub shows no events and no wakes).

    unseen_events maps agent_id -> the narrative events that NPC has not been shown yet, oldest first, as sentences
    (progeny/src/narrative_ledger.py). Given, it is the source of each agent's `recent_events`; left out, they
    come from the turn context's own event buffers, as they did before the ledger.

    affordances maps agent_id -> that NPC's affordance block (progeny.src.affordances);
    it is shown only in the NPC's own agent block, at every tier.

    If stable_prefix is provided (pre-serialized Layer 1a from
    build_shared_prefix()), Layer 1a is not rebuilt. This enables KV prefix
    cache reuse across NPCs in the same dispatch batch.

    split_stable selects the message layout (see the module docstring):
      True  -> [system, user(stable layer), user(rest + instruction)]
      False -> [system, user(everything + instruction)]
      None  -> split unless the active model profile needs strict role
               alternation (settings.model.strict_alternation).

    addressee_id: the turn's addressee, resolved once against the whole active roster with
    resolve_addressee_id() (None = nobody in particular). Left unresolved, it is resolved from
    this group's own roster, which mislabels every NPC outside the addressee's group.
    """
    if split_stable is None:
        split_stable = not settings.model.strict_alternation

    if split_stable:
        if stable_prefix is None:
            present_ids = (all_active_npc_ids if all_active_npc_ids is not None
                           else [a.agent_id for a in roster])
            stable_prefix = build_shared_prefix(
                turn_context, present_ids, fact_pool, _urgency(emotional_deltas))
        data_payload = _build_data_payload(
            turn_context, roster, all_active_npc_ids, harmonic_state, emotional_deltas,
            fact_pool, memory_bundles, speech_earshot, identities,
            skip_stable=True, addressee_id=addressee_id, affordances=affordances,
            unseen_events=unseen_events, wakes=wakes, idle=idle, round_lines=round_lines, loadouts=loadouts,
        )
        rest = json.dumps(data_payload, indent=None) + "\n\n" + instruction_with(closing)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": stable_prefix},
            {"role": "user", "content": rest},
        ]

    data_payload = _build_data_payload(
        turn_context, roster, all_active_npc_ids, harmonic_state, emotional_deltas,
        fact_pool, memory_bundles, speech_earshot, identities,
        skip_stable=(stable_prefix is not None), addressee_id=addressee_id,
        affordances=affordances, unseen_events=unseen_events, wakes=wakes, idle=idle, round_lines=round_lines, loadouts=loadouts,
    )

    if stable_prefix:
        # Merge stable (pre-serialized) back into the payload dict so the
        # combined output is a single valid JSON object. This keeps the LLM
        # prefix identical across all NPCs in the batch (same stable bytes)
        # while producing parseable output for tests and logging.
        try:
            stable_data = json.loads(stable_prefix)
            # Merge stable group_context_stable into group_context
            if "group_context_stable" in stable_data and "group_context" in data_payload:
                merged_gc = {**stable_data["group_context_stable"], **data_payload["group_context"]}
                data_payload = {**data_payload, "group_context": merged_gc}
        except (json.JSONDecodeError, TypeError):
            pass  # Fall back to separate if parsing fails
    user_content = json.dumps(data_payload, indent=None) + "\n\n" + instruction_with(closing)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _urgency(emotional_deltas: "dict[str, EmotionalDelta | None] | None") -> float:
    """Compute the scene urgency from max curvature across all agents.

    Returns a value in [0, 1]: 0 = calm, 1 = crisis.
    Used by both Layer 1 and Layer 2 to scale prompt depth.
    """
    if not emotional_deltas:
        return 0.0
    max_curv = max(
        (d.curvature for d in emotional_deltas.values() if d is not None),
        default=0.0,
    )
    # Map to [0, 1] via the truncation thresholds
    if max_curv <= CURVATURE_TRUNCATION_LOW:
        return 0.0
    if max_curv >= CURVATURE_TRUNCATION_HIGH:
        return 1.0
    return (max_curv - CURVATURE_TRUNCATION_LOW) / (
        CURVATURE_TRUNCATION_HIGH - CURVATURE_TRUNCATION_LOW
    )


def _build_data_payload(
    ctx: TurnContext,
    roster: list[ScheduledAgent],
    all_active_npc_ids: list[str] | None = None,
    harmonic_state: "HarmonicState | None" = None,
    emotional_deltas: "dict[str, EmotionalDelta | None] | None" = None,
    fact_pool: FactPool | None = None,
    memory_bundles: dict[str, MemoryBundle] | None = None,
    speech_earshot: dict | None = None,
    identities: dict[str, Any] | None = None,
    skip_stable: bool = False,
    addressee_id: Any = ADDRESSEE_UNRESOLVED,
    affordances: dict[str, dict[str, Any]] | None = None,
    unseen_events: dict[str, list[str]] | None = None,
    wakes: dict[str, list[dict[str, Any]]] | None = None,
    idle: bool = False,
    round_lines: list[dict[str, str]] | None = None,
    loadouts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the JSON data payload for message 2.

    idle=True is a turn nobody spoke in (a wake): no `player_input` key, and every agent's speaking_role is "idle".

    When skip_stable=True, Layer 1a (stable history) is omitted from the
    returned dict because it has already been serialized as the shared prefix
    by build_shared_prefix(). Only Layer 1b (tick-fresh) + agents + player_input
    are included, keeping each NPC's per-dispatch payload minimal.
    """
    roster_ids = [a.agent_id for a in roster]
    present_ids = all_active_npc_ids if all_active_npc_ids is not None else roster_ids

    urg = _urgency(emotional_deltas)
    if addressee_id is ADDRESSEE_UNRESOLVED and not idle:
        addressee_id = _resolve_addressee(ctx.player_input, roster, speech_earshot)

    # --- Layer 1: Group context ---
    # 1a (stable) is skipped when pre-serialized as shared prefix.
    # 1b (tick-fresh) is always included — it changes each turn.
    group_context = _build_group_context_fresh(
        ctx, present_ids, harmonic_state, emotional_deltas, urgency=urg, round_lines=round_lines,
    )
    if not skip_stable:
        # Inline stable layer when no shared prefix provided (single-NPC or fallback)
        stable = _build_group_context_stable(ctx, present_ids, fact_pool, urg)
        group_context = {**stable, **group_context}

    # --- Layer 2: Private agent blocks ---
    agents = []
    for scheduled in roster:
        bundle = (memory_bundles or {}).get(scheduled.agent_id)
        agent_block = _build_agent_block(
            scheduled, ctx, present_ids, harmonic_state, emotional_deltas,
            fact_pool, bundle, urg,
            identity_clause=(identities or {}).get(scheduled.agent_id),
            affordance=(affordances or {}).get(scheduled.agent_id),
            unseen=(unseen_events.get(scheduled.agent_id, []) if unseen_events is not None else None),
            wake=(wakes or {}).get(scheduled.agent_id),
            loadout=(loadouts or {}).get(scheduled.agent_id),
        )
        # Speaking role: addressee responds fully, bystanders stay quiet,
        # group_addressed means everyone can speak but should differentiate.
        if idle:
            agent_block["speaking_role"] = "idle"
        elif addressee_id is None:
            agent_block["speaking_role"] = "group_addressed"
        elif scheduled.agent_id == addressee_id:
            agent_block["speaking_role"] = "addressee"
        else:
            agent_block["speaking_role"] = "bystander"
        agents.append(agent_block)

    _drop_memories_in_context(ctx, group_context, agents, round_lines)

    payload: dict[str, Any] = {
        "group_context": group_context,
        "agents": agents,
    }
    if not idle:
        payload["player_input"] = {
            "type": "inputtext",
            "text": ctx.player_input,
        }

    return payload


def _block_texts(block: dict[str, Any]) -> list[str]:
    """The texts an agent's block already shows besides recalled memories."""
    texts: list[str] = [str(m.get("content", "")) for m in block.get("dialogue_history", [])]
    for key in ("compressed_history", "distant_memories", "recent_events", "private_knowledge"):
        texts += [str(t) for t in block.get(key, [])]
    texts += [str(w.get("what", "")) for w in block.get("wake", [])]
    return texts


def _drop_memories_in_context(ctx: TurnContext, group_context: dict[str, Any], agents: list[dict[str, Any]],
                              round_lines: list[dict[str, str]] | None) -> None:
    """Leave a recalled memory out of an agent's `state_history` when its words are already in the prompt (Ken, 2026-12-19).

    "In the prompt" is the agent's own history, events and wakes, the shared scene as built, and the shared timeline (its
    stable layer may be a separate message, so it is read from the turn context rather than from `group_context`). Retrieval
    stores events and lines as memories, so the same thing can come back from the past while it is still on screen. Memories
    only: nothing else is removed, and expandable references stay.
    """
    gm = ctx.group_memory
    shared: list[str] = [str(m.get("content", "")) for m in gm.verbatim[-10:]]
    shared += list(gm.compressed[-10:]) + list(gm.keywords[-10:])
    shared += [str(m.get("content", "")) for m in group_context.get("shared_recent", [])]
    shared += [str(t) for t in group_context.get("shared_events", [])]
    shared += [str(m.get("content", "")) for m in (round_lines or [])]
    for block in agents:
        history = block.get("state_history")
        if not history:
            continue
        on_screen = shared + _block_texts(block)
        dropped = 0
        for key in ("recent", "summaries"):
            kept = [m for m in history.get(key, []) if not context_dedupe.in_context(str(m.get("text", "")), on_screen)]
            dropped += len(history.get(key, [])) - len(kept)
            if kept:
                history[key] = kept
            else:
                history.pop(key, None)
        if dropped:
            logger.debug("Left %d recalled memories out of %s's prompt: already in context", dropped, block.get("agent_id"))
        if not history:
            block.pop("state_history", None)


# ---------------------------------------------------------------------------
# Layer 1: Group context — split into stable (1a) and tick-fresh (1b)
# ---------------------------------------------------------------------------

def _build_group_context_stable(
    ctx: TurnContext,
    present_ids: list[str],
    fact_pool: FactPool | None = None,
    urgency: float = 0.0,
) -> dict[str, Any]:
    """Layer 1a — stable prefix, identical for every NPC this tick and
    often identical to the previous tick.

    Fields: location, shared_history (compressed tier), shared_anchors
    (keyword tier), shared_knowledge (FactPool shared facts), lore.
    Grows monotonically; never changes within a tick. Pre-serialized once
    and shared across all NPCs in the dispatch batch via build_shared_prefix().

    The player entry (name, sex) is NOT here: what an NPC is told the player is called depends on whether it has been introduced
    (progeny/src/player_name.py), so it lives in the per-call layer, and this layer says "the player" wherever the player is narrated.
    """
    group: dict[str, Any] = {"location": _get_location(ctx)}

    gm = ctx.group_memory
    if urgency < 0.5 and gm.compressed:
        group["shared_history"] = gm.compressed[-10:]
    if gm.keywords:
        group["shared_anchors"] = gm.keywords[-10:]

    if urgency < 0.7 and fact_pool is not None:
        all_present = ["Player"] + list(present_ids)
        shared_facts = fact_pool.query_shared(all_present, limit=15)
        if shared_facts:
            group["shared_knowledge"] = [f.content for f in shared_facts]
        if urgency < 0.3:
            lore_facts = fact_pool.query("Player", category="lore", limit=10)
            if lore_facts:
                group["lore"] = [f.content for f in lore_facts]

    return group


SHARED_EVENTS_SHOWN = 10


def shared_world_events(ctx: TurnContext) -> list:
    """The world events the shared scene shows: the newest few that are something that happened (not state)."""
    shown = [e for e in ctx.world_events
             if event_kinds.is_narrative(e.event_type) and event_kinds.describe(e)]
    return shown[-SHARED_EVENTS_SHOWN:]


# How many of an NPC's unseen events its block shows, by tier; the rest are counted (`earlier_events_not_shown`).
RECENT_EVENTS_SHOWN: dict[int, int] = {0: 20, 1: 5, 2: 2}


def _recent_events(buf, unseen: list[str] | None, limit: int) -> tuple[list[str], int]:
    """(the newest `limit` events the NPC has not seen, how many older ones are not shown).

    With a ledger's `unseen` list that is what the NPC has not been shown; without one (callers that never had a
    ledger) it is the turn context's own events for the NPC.
    """
    texts = list(unseen) if unseen is not None else [e.raw_data for e in (buf.events if buf else [])]
    shown = texts[-limit:]
    return shown, len(texts) - len(shown)


def _build_group_context_fresh(
    ctx: TurnContext,
    present_ids: list[str],
    harmonic_state: "HarmonicState | None" = None,
    emotional_deltas: "dict[str, EmotionalDelta | None] | None" = None,
    urgency: float = 0.0,
    round_lines: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Layer 1b — tick-fresh shared block, identical for all NPCs in the
    same dispatch batch but different each tick.

    round_lines (see build_prompt) are appended to shared_recent marked `just_said`. They are this moment's speech, so
    the crisis gate that drops older history does not drop them.

    Fields: present_npcs, shared_recent (verbatim tier — NPC speech only,
    player input excluded), shared_events (world events this tick),
    group_display (harmonic fast buffers of all present NPCs), combat
    (who is fighting and what is hostile; present only when someone is).
    shared_recent is urgency-gated: stripped under crisis so agents focus
    on the immediate tactical situation, not conversation history.
    """
    group: dict[str, Any] = {"present_npcs": present_ids}
    # Who the player is, to THIS call's NPC: the name when it has been given, else a stranger (progeny/src/player_name.py).
    if ctx.player:
        group["player"] = dict(ctx.player)

    gm = ctx.group_memory
    # Verbatim history dropped under high urgency (crisis = tactical focus).
    recent: list[dict[str, Any]] = list(gm.verbatim[-10:]) if urgency < 0.5 else []
    if round_lines:
        # A line already in the timeline (recorded at once, with no Falcon reporting) is shown once, as just said.
        heard = {(line.get("role"), line.get("content")) for line in round_lines}
        recent = [e for e in recent if (e.get("role"), e.get("content")) not in heard]
        recent = (recent + [{**line, "just_said": True} for line in round_lines])[-10:]
    if recent:
        group["shared_recent"] = recent

    shared_events = [event_kinds.clip(event_kinds.describe(e)) for e in shared_world_events(ctx)]
    if shared_events:
        group["shared_events"] = shared_events

    group_display = _build_group_display(present_ids, harmonic_state, emotional_deltas)
    if group_display:
        group["group_display"] = group_display

    # Who is fighting and what is hostile: the game's own flags, in the tick-fresh layer because they
    # change from tick to tick (the stable layer must stay byte-identical for prefix reuse).
    if ctx.situation:
        group["combat"] = dict(ctx.situation)

    # Who is in range, from the game's own list (set per call by the caller from live state, so the stable layer never moves).
    if ctx.nearby:
        group["nearby"] = [dict(n) for n in ctx.nearby]

    # What the player holds (set per call by the caller from live state, like `nearby`).
    if ctx.player_gear:
        group["player_gear"] = dict(ctx.player_gear)

    # The player is gone (a standing state, set per call by the caller): in the fresh layer, next to the turn, where it was measured to work.
    if ctx.player_status:
        group["player_status"] = ctx.player_status

    return group


def _build_group_display(
    present_ids: list[str],
    harmonic_state: "HarmonicState | None" = None,
    emotional_deltas: "dict[str, EmotionalDelta | None] | None" = None,
) -> list[dict[str, Any]]:
    """Build the group emotional display — each NPC's observable "face".

    The fast buffer is what you'd see on someone's expression and body
    language. Compact: name + 15d demeanor vector + tension scalar.
    """
    if harmonic_state is None:
        return []

    display: list[dict[str, Any]] = []
    for npc_id in present_ids:
        fast = harmonic_state.get_semagram(npc_id)
        # Skip NPCs with no emotional state yet (just registered)
        if fast == list(ZERO_SEMAGRAM):
            continue
        entry: dict[str, Any] = {
            "name": npc_id,
            "demeanor": [round(v, 3) for v in fast],
        }
        # Add tension (1 - coherence) if available — how volatile they appear
        if emotional_deltas is not None:
            delta = emotional_deltas.get(npc_id)
            if delta is not None:
                entry["tension"] = round(1.0 - delta.coherence, 3)
        display.append(entry)

    return display


# ---------------------------------------------------------------------------
# Layer 2: Private agent blocks
# ---------------------------------------------------------------------------

def _build_agent_block(
    scheduled: ScheduledAgent,
    ctx: TurnContext,
    present_ids: list[str],
    harmonic_state: "HarmonicState | None" = None,
    emotional_deltas: "dict[str, EmotionalDelta | None] | None" = None,
    fact_pool: FactPool | None = None,
    memory_bundle: MemoryBundle | None = None,
    urgency: float = 0.0,
    identity_clause: dict[str, Any] | None = None,
    affordance: dict[str, Any] | None = None,
    unseen: list[str] | None = None,
    wake: list[dict[str, Any]] | None = None,
    loadout: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a single agent block (Layer 2) scaled by tier AND urgency.

    `loadout` is this NPC's own kit (progeny/src/loadout.py): shown at Tiers 0 to 2, with its affordances.

    `wake` is what has just happened that this NPC may react to (progeny/src/wakes.py); shown at Tiers 0 to 2.

    `unseen` is what this NPC has not been shown yet (see _recent_events). A Tier 3 stub shows no events at all, so
    the caller must not count them as seen.

    `affordance` (the commands this NPC may use) rides in every tier's block, with the NPC's
    active task when it has one: Tiers 2-3 mostly nudge dials, but they can be on an errand.

    Tier scaling (Living Doc §Agent Priority Paging):
      Tier 0 (Full): all fields — identity, full buffers, full history,
          private knowledge, emotional dynamics, state_history, task.
      Tier 1 (Abbreviated): base_vector + curvature (no buffer traces),
          recent events (last 5), dialogue_history (last 3), task.
      Tier 2 (Minimal): base_vector, recent events (last 2), affordances, active task.
      Tier 3+ (Stub): base_vector, affordances, active task. Nothing else.

    Curvature-driven truncation (urgency gradient) applies ON TOP of tier
    scaling for Tiers 0-1. Under crisis, even Tier 0 drops deep memory.
    Tiers 2-3 are already sparse enough that urgency has no further effect.
    """
    agent_id = scheduled.agent_id
    tier = scheduled.tier
    buf = ctx.agent_buffers.get(agent_id)

    # --- Tier 3+: stub block (minimal token cost) ---
    # It still carries its affordances and any task it is on: a background NPC can be on an errand.
    if tier >= 3:
        block: dict[str, Any] = {
            "agent_id": agent_id,
            "tier": tier,
            "ticks_since_last_action": scheduled.ticks_since_last_action,
            "harmonic_state": _build_harmonic_data(agent_id, harmonic_state, tier),
        }
        if affordance:
            block["affordances"] = affordance
        if buf and buf.active_task:
            block["active_task"] = buf.active_task
        return block

    # --- Tier 2: minimal block ---
    if tier == 2:
        recent_events, not_shown = _recent_events(buf, unseen, RECENT_EVENTS_SHOWN[2])
        block = {
            "agent_id": agent_id,
            "tier": tier,
            "ticks_since_last_action": scheduled.ticks_since_last_action,
            "harmonic_state": _build_harmonic_data(agent_id, harmonic_state, tier),
        }
        if affordance:
            block["affordances"] = affordance
        if loadout:
            block["loadout"] = loadout
        if buf and buf.active_task:
            block["active_task"] = buf.active_task
        if recent_events:
            block["recent_events"] = recent_events
        if not_shown:
            block["earlier_events_not_shown"] = not_shown
        if wake:
            block["wake"] = wake
        return block

    # --- Tier 1: abbreviated block ---
    if tier == 1:
        recent_events, not_shown = _recent_events(buf, unseen, RECENT_EVENTS_SHOWN[1])
        memory = buf.memory if buf else TieredMemory()

        block = {
            "agent_id": agent_id,
            "tier": tier,
            "ticks_since_last_action": scheduled.ticks_since_last_action,
            "harmonic_state": _build_harmonic_data(agent_id, harmonic_state, tier),
        }
        if identity_clause:
            block["identity"] = identity_clause
        if affordance:
            block["affordances"] = affordance
        if loadout:
            block["loadout"] = loadout
        if recent_events:
            block["recent_events"] = recent_events
        if not_shown:
            block["earlier_events_not_shown"] = not_shown
        if wake:
            block["wake"] = wake

        # Dialogue history — abbreviated: last 3 entries, trimmed by urgency
        if urgency < 0.7 and memory.verbatim:
            depth = max(1, min(3, int(len(memory.verbatim) * (1.0 - urgency))))
            block["dialogue_history"] = memory.verbatim[-depth:]

        # Active task survives at T1
        if buf and buf.active_task:
            block["active_task"] = buf.active_task

        # Emotional dynamics at T1 (curvature is useful for LLM calibration)
        if emotional_deltas is not None:
            delta = emotional_deltas.get(agent_id)
            if delta is not None:
                block["emotional_dynamics"] = {
                    "curvature": round(delta.curvature, 4),
                }

        return block

    # --- Tier 0: full block (with curvature-driven truncation) ---
    recent_events, not_shown = _recent_events(buf, unseen, RECENT_EVENTS_SHOWN[0])

    memory = buf.memory if buf else TieredMemory()
    harmonic_data = _build_harmonic_data(agent_id, harmonic_state, tier)

    block = {
        "agent_id": agent_id,
        "tier": tier,
        "ticks_since_last_action": scheduled.ticks_since_last_action,
        "harmonic_state": harmonic_data,
        "recent_events": recent_events,
    }
    if not_shown:
        block["earlier_events_not_shown"] = not_shown
    if wake:
        block["wake"] = wake
    if identity_clause:
        block["identity"] = identity_clause
    if affordance:
        block["affordances"] = affordance
    if loadout:
        block["loadout"] = loadout

    # --- Curvature-driven truncation gradient (Tier 0 only) ---
    if urgency < 0.7:
        history_depth = max(1, int(len(memory.verbatim) * (1.0 - urgency)))
        if memory.verbatim:
            block["dialogue_history"] = memory.verbatim[-history_depth:]

    if urgency < 0.5:
        if memory.compressed:
            block["compressed_history"] = memory.compressed
        if memory.keywords:
            block["distant_memories"] = memory.keywords

    if urgency < 0.7:
        if fact_pool is not None:
            fact_limit = TIER_FACT_LIMITS.get(tier, 2)
            all_present = ["Player"] + list(present_ids)
            private_facts = fact_pool.query_private(
                agent_id, all_present, limit=fact_limit,
            )
            if private_facts:
                block["private_knowledge"] = [f.content for f in private_facts]

    # State history from Qdrant (Tier 0 only)
    if memory_bundle is not None:
        state_history: dict[str, Any] = {}
        if memory_bundle.recent:
            state_history["recent"] = memory_bundle.recent
        if memory_bundle.summaries:
            state_history["summaries"] = memory_bundle.summaries
        if memory_bundle.expandable_refs:
            state_history["expandable_refs"] = memory_bundle.expandable_refs
        if state_history:
            block["state_history"] = state_history

    if buf and buf.active_task:
        block["active_task"] = buf.active_task

    # Emotional dynamics — full at Tier 0
    if emotional_deltas is not None:
        delta = emotional_deltas.get(agent_id)
        if delta is not None:
            block["emotional_dynamics"] = {
                "curvature": round(delta.curvature, 4),
                "snap": round(delta.snap, 4),
                "tension": round(1.0 - delta.coherence, 4),
            }

    return block


def _build_harmonic_data(
    agent_id: str,
    harmonic_state: "HarmonicState | None",
    tier: int = 0,
) -> dict[str, Any]:
    """Extract harmonic buffer data scaled by tier.

    Tier 0 (Full): base_vector + all three buffer tiers (fast/medium/slow).
        The agent's full internal emotional state.
    Tier 1 (Abbreviated): base_vector + curvature scalar. No buffer traces.
    Tier 2+ (Minimal/Stub): base_vector only.
    """
    if harmonic_state is None:
        return {"base_vector": list(ZERO_SEMAGRAM)}

    buf = harmonic_state._buffers.get(agent_id)
    if buf is None or not buf._initialized:
        return {"base_vector": list(ZERO_SEMAGRAM)}

    fast_list = [round(v, 4) for v in buf.fast.tolist()]

    # Tier 2+: base_vector only
    if tier >= 2:
        return {"base_vector": fast_list}

    # Tier 1: base_vector + curvature (lightweight dynamics indicator)
    if tier == 1:
        data: dict[str, Any] = {"base_vector": fast_list}
        if buf._last_delta is not None:
            data["curvature"] = round(buf._last_delta.curvature, 4)
        return data

    # Tier 0: full buffer traces
    return {
        "base_vector": fast_list,
        "buffers": {
            "fast": fast_list,
            "medium": [round(v, 4) for v in buf.medium.tolist()],
            "slow": [round(v, 4) for v in buf.slow.tolist()],
        },
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_location(ctx: TurnContext) -> str:
    """Where the scene is: this turn's newest `location` event, else the location the accumulator already holds, else "Unknown".

    A turn whose tick carried no location event (most of them) used to say "Unknown" although the accumulator knew.
    """
    for event in reversed(ctx.world_events):
        if event.event_type == "location":
            return event.raw_data
    return ctx.location or "Unknown"
