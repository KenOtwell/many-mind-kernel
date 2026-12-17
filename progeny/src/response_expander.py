"""
Response expander for Progeny.

Extractor, not validator. Parses LLM JSON responses into AgentResponse
objects with a graceful degradation cascade:
  1. Strict JSON parse — full structured response
  2. Salvage — the JSON was cut off (max_tokens) or is malformed: keep the complete leading
     fields of each entry, and the text of a cut-off utterance up to its last full sentence,
     instead of speaking the raw JSON
  3. Plaintext fallback — entire response becomes utterance for first agent

Includes a repair pass (strip markdown fences, trailing commas) before
strict parse. Field-level regex extraction planned for Phase 2.

Two per-NPC rules are applied while extracting: `allowed` (the NPC's affordances: any other
effector command is dropped and logged) and `one_sentence` (a bystander speaks at most one
sentence; the rest of its utterance is cut).

Degradation priority: utterance > actions > new_memories > updated_harmonics.
History reflects reality — the agent's history is built from what was
actually extracted, not what was requested.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable

from shared.constants import ACTOR_VALUE_RANGES, COMMAND_VOCABULARY, EMOTIONAL_DIM
from shared.schemas import (
    Act,
    AgentResponse,
    ActionCommand,
    ActorValueDeltas,
    ExtractionLevel,
    NewMemory,
    UpdatedHarmonics,
)

logger = logging.getLogger(__name__)


def expand_response(
    raw_text: str,
    expected_agent_ids: list[str],
    allowed: dict[str, frozenset[str]] | None = None,
    one_sentence: Iterable[str] = (),
) -> list[AgentResponse]:
    """
    Extract structured AgentResponses from raw LLM output.

    Tries strict JSON parse first, then salvage of a cut-off or malformed reply, then plaintext.
    Returns one AgentResponse per expected agent (may be empty for some).

    `allowed` maps agent_id to the effector commands that agent was offered this turn (its
    affordances, see progeny.src.affordances). Any other effector command is dropped and logged.
    None means no per-NPC check (only the global command vocabulary applies); an agent missing from
    a given mapping may use no commands (fail closed).

    `one_sentence` lists the agents whose utterance is cut to its first sentence (bystanders).
    """
    limited = frozenset(one_sentence)

    # Repair pass: strip markdown fences, trailing commas, etc.
    cleaned = _repair_llm_output(raw_text)

    # Try strict JSON parse
    responses = _try_strict_parse(cleaned, expected_agent_ids, allowed, limited)
    if responses is not None:
        return responses

    # Cut-off or malformed JSON: keep what is complete rather than speak raw JSON
    salvaged = _try_salvage(cleaned, expected_agent_ids, allowed, limited)
    if salvaged is not None:
        return salvaged

    # Plaintext fallback — entire text becomes utterance for first agent
    logger.warning("Strict JSON parse failed; falling back to plaintext")
    return _plaintext_fallback(raw_text, expected_agent_ids, limited)


# ---------------------------------------------------------------------------
# LLM output repair — normalize common model quirks before JSON parse
# ---------------------------------------------------------------------------

# Matches ```json ... ```, ```JSON ... ```, or bare ``` ... ```
_FENCE_RE = re.compile(
    r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```",
    re.DOTALL,
)

# Trailing commas before } or ] — common LLM mistake
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")

# Line comments (// ...) inside JSON — Mistral and other models do this
_LINE_COMMENT_RE = re.compile(r"\s*//[^\n]*")

# <think>...</think> reasoning blocks — reasoning models (Ornith, Qwen3,
# DeepSeek-R1) emit these before the JSON answer when served via llama.cpp.
# llama.cpp's JSON grammar mode suppresses them in most cases, but this
# strip runs first as defense-in-depth for any that leak through.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _repair_llm_output(raw: str) -> str:
    """
    Normalize common LLM output quirks before JSON parse.

    Handles:
    - <think>...</think> reasoning blocks (Ornith, Qwen3, DeepSeek-R1)
    - Markdown code fences (```json ... ```)
    - Trailing commas before } or ]
    - Leading/trailing whitespace
    """
    text = raw.strip()

    # Strip reasoning blocks before any other repair — they can contain
    # arbitrary text including braces that would confuse later passes.
    text = _THINK_BLOCK_RE.sub("", text).strip()

    # Strip markdown code fences — extract inner content
    fence_match = _FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    # Strip // line comments (LLMs like Mistral add these to JSON)
    text = _LINE_COMMENT_RE.sub("", text)

    # Fix trailing commas
    text = _TRAILING_COMMA_RE.sub(r"\1", text)

    return text


def _try_strict_parse(
    raw_text: str,
    expected_agent_ids: list[str],
    allowed: dict[str, frozenset[str]] | None = None,
    one_sentence: frozenset[str] = frozenset(),
) -> list[AgentResponse] | None:
    """
    Attempt strict JSON parse of the LLM response.

    Expected format: {"responses": [{"agent_id": ..., ...}, ...]}
    Returns None if parse fails.
    """
    try:
        data = json.loads(raw_text)
    except (json.JSONDecodeError, RecursionError):  # nesting thousands deep recurses out of the C scanner
        return None
    return _responses_from_data(data, expected_agent_ids, allowed, one_sentence)


def _responses_from_data(
    data: Any,
    expected_agent_ids: list[str],
    allowed: dict[str, frozenset[str]] | None = None,
    one_sentence: frozenset[str] = frozenset(),
    level: ExtractionLevel = ExtractionLevel.STRICT,
) -> list[AgentResponse] | None:
    """One AgentResponse per expected agent from decoded `{"responses": [...]}` data (None if the shape is wrong)."""
    if not isinstance(data, dict):
        return None

    raw_responses = data.get("responses")
    if not isinstance(raw_responses, list):
        return None

    # Index by agent_id for lookup. Models sometimes key the entry "name" instead (seen with
    # Qwen3.6); accept it rather than silently dropping a correct reply.
    response_map: dict[str, dict] = {}
    for entry in raw_responses:
        if not isinstance(entry, dict):
            continue
        key = entry.get("agent_id")
        if key is None and entry.get("name") is not None:
            key = entry["name"]
            logger.warning("Response entry keyed by 'name' (%r), not 'agent_id'; accepting it", key)
        if isinstance(key, str):
            response_map[key] = entry

    # One agent asked for and one unlabeled-or-mislabeled entry returned: it can only be that agent.
    if (len(expected_agent_ids) == 1 and expected_agent_ids[0] not in response_map
            and len(raw_responses) == 1 and isinstance(raw_responses[0], dict)):
        logger.warning("Single response entry does not name %r; using it positionally",
                       expected_agent_ids[0])
        response_map[expected_agent_ids[0]] = raw_responses[0]

    # Build AgentResponse for each expected agent in order
    results = []
    for agent_id in expected_agent_ids:
        entry = response_map.get(agent_id)
        if entry:
            agent_allowed = None if allowed is None else allowed.get(agent_id, frozenset())
            response = _parse_agent_entry({**entry, "agent_id": agent_id}, agent_allowed, level)
            results.append(_limit_to_one_sentence(response) if agent_id in one_sentence else response)
        else:
            # LLM skipped this agent — graceful degradation
            results.append(AgentResponse(
                agent_id=agent_id,
                extraction_level=level,
            ))

    return results


def _parse_agent_entry(entry: dict[str, Any],
                       allowed: frozenset[str] | None = None,
                       level: ExtractionLevel = ExtractionLevel.STRICT) -> AgentResponse:
    """Parse a single agent response entry from the LLM JSON.

    `allowed` is the set of effector commands this agent was offered (None = no per-NPC check).
    """
    agent_id = entry.get("agent_id", "unknown")

    # Utterance — LLM may use "utterance" (Tier 0) or "brief_utterance" (lower tiers)
    utterance = entry.get("utterance") or entry.get("brief_utterance")
    if utterance is not None:
        utterance = str(utterance).strip() or None

    # Actor value deltas — validate and clamp
    avd = _parse_actor_value_deltas(entry.get("actor_value_deltas"))

    # Acts (primary) — parallel-grouped unified action schema.
    # Falls back to legacy "actions" field for backward compatibility with
    # models that haven't been updated to the new schema.
    acts = _parse_acts(entry.get("acts", []), agent_id, allowed)
    actions = _parse_actions(entry.get("actions", []), agent_id, allowed)  # deprecated, kept for compat

    # Updated harmonics
    harmonics = _parse_harmonics(entry.get("updated_harmonics"))

    # New memories
    memories = _parse_memories(entry.get("new_memories", []))

    return AgentResponse(
        agent_id=agent_id,
        utterance=utterance,
        actor_value_deltas=avd,
        acts=acts,
        actions=actions,
        updated_harmonics=harmonics,
        new_memories=memories,
        extraction_level=level,
    )


def _parse_actor_value_deltas(raw: Any) -> ActorValueDeltas | None:
    """Validate and clamp actor value deltas to valid ranges."""
    if not isinstance(raw, dict):
        return None

    clamped: dict[str, int | None] = {}
    for name, (lo, hi, _desc) in ACTOR_VALUE_RANGES.items():
        val = raw.get(name)
        if val is not None:
            try:
                val = int(val)
                val = max(lo, min(hi, val))  # Clamp to valid range
                clamped[name] = val
            except (ValueError, TypeError):
                continue

    if not clamped:
        return None

    return ActorValueDeltas(**clamped)


def _drop_disallowed(agent_id: str, command: str, target: Any, allowed: frozenset[str] | None) -> bool:
    """True (and a warning logged) when `command` is an effector this agent was not offered."""
    if allowed is None or not command or command in allowed:
        return False
    logger.warning(
        "Dropped disallowed action for %s: %s%s (not among its affordances: %s)",
        agent_id, command, f" -> {target}" if target else "", ", ".join(sorted(allowed)) or "none",
    )
    return True


def _parse_acts(raw: Any, agent_id: str = "", allowed: frozenset[str] | None = None) -> list[Act]:
    """Parse the unified Act list (primary action schema).

    Validates name against COMMAND_VOCABULARY for effector acts, and against `allowed` (the agent's
    affordances) when given. Perceptual and cognitive acts are accepted if they have a name.
    Strips entries that are malformed or have unknown or disallowed effector names.
    """
    if not isinstance(raw, list):
        return []

    acts = []
    for item in raw:
        if isinstance(item, str):  # bare act name
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = item.get("name", "")
        if not name:
            continue
        category = item.get("category", "effector")
        if category not in ("effector", "perceptual", "cognitive"):
            category = "effector"
        arguments = item.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {}
        # Effector acts must be among the agent's affordances (when given; this also catches and
        # logs commands nobody knows) and in the known vocabulary.
        # Perceptual/cognitive acts are pass-through (open vocabulary).
        if category == "effector":
            if _drop_disallowed(agent_id, name, arguments.get("target"), allowed):
                continue
            if name not in COMMAND_VOCABULARY:
                logger.debug("Stripping unknown effector act: %s", name)
                continue
        try:
            group = int(item.get("group", 0))
        except (ValueError, TypeError):
            group = 0
        acts.append(Act(
            name=name,
            category=category,
            arguments=arguments,
            group=max(0, group),
        ))

    return acts


def _parse_actions(raw: Any, agent_id: str = "",
                   allowed: frozenset[str] | None = None) -> list[ActionCommand]:
    """Deprecated: parse legacy flat actions list. Use _parse_acts for new code."""
    if not isinstance(raw, list):
        return []

    actions = []
    for item in raw:
        if isinstance(item, str):  # models list bare command names: ["MoveTo", "ComeCloser"]
            item = {"command": item}
        if not isinstance(item, dict):
            continue
        command = item.get("command", "")
        if _drop_disallowed(agent_id, command, item.get("target"), allowed):
            continue
        if command not in COMMAND_VOCABULARY:
            logger.debug("Stripping unknown command: %s", command)
            continue
        actions.append(ActionCommand(
            command=command,
            target=item.get("target"),
            item=item.get("item"),
        ))

    return actions


def _parse_harmonics(raw: Any) -> UpdatedHarmonics | None:
    """Parse LLM-proposed emotional state update."""
    if not isinstance(raw, dict):
        return None
    base_vector = raw.get("base_vector")
    if not isinstance(base_vector, list) or len(base_vector) != EMOTIONAL_DIM:
        return None
    try:
        return UpdatedHarmonics(base_vector=[float(v) for v in base_vector])
    except (ValueError, TypeError):
        return None


def _parse_memories(raw: Any) -> list[NewMemory]:
    """Parse new memories the LLM wants to store."""
    if not isinstance(raw, list):
        return []
    memories = []
    for item in raw:
        if isinstance(item, str):  # models list bare strings
            item = {"text": item}
        if isinstance(item, dict) and "text" in item:
            text = str(item["text"]).strip()
            if text:
                memories.append(NewMemory(text=text))
    return memories


def _plaintext_fallback(
    raw_text: str,
    expected_agent_ids: list[str],
    one_sentence: frozenset[str] = frozenset(),
) -> list[AgentResponse]:
    """
    Last resort: entire LLM output becomes the utterance for the first agent.

    No actions, no harmonics, no memories. The agent spoke but didn't act.
    """
    results = []
    text = raw_text.strip()

    for i, agent_id in enumerate(expected_agent_ids):
        if i == 0 and text:
            response = AgentResponse(
                agent_id=agent_id,
                utterance=text,
                extraction_level=ExtractionLevel.PLAINTEXT,
            )
            results.append(_limit_to_one_sentence(response) if agent_id in one_sentence else response)
        else:
            results.append(AgentResponse(
                agent_id=agent_id,
                extraction_level=ExtractionLevel.PLAINTEXT,
            ))

    return results


# ---------------------------------------------------------------------------
# One sentence for the NPCs the player is not talking to
# ---------------------------------------------------------------------------

# A sentence ends at . ! ? or an ellipsis, plus any closing quote or bracket, when whitespace and then
# the start of a new sentence (a capital, a digit, an opening quote) follow. "..." before a lowercase
# word is not an end ("I suppose... but only once.").
_SENTENCE_END = re.compile(r"""([.!?\u2026]+["')\]]*)\s+(?=["'(\[]?[A-Z0-9])""")
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "st", "vs"})


def _sentences(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        words = text[start:m.start()].split()
        if m.group(1) == "." and words and words[-1].lower().rstrip(".") in _ABBREVIATIONS:
            continue  # "Dr. Smith", not the end of a sentence
        parts.append(text[start:m.end(1)])
        start = m.end()
    if text[start:].strip():
        parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def first_sentence(text: str) -> str:
    """The first sentence of `text`.

    A one-word first sentence ("Hah!", "Well...", "Ah.", "What?") is an interjection, not a thought,
    so the next sentence is kept with it; a short command such as "Stay close!" stands alone.
    Text with no sentence end is returned whole.
    """
    sentences = _sentences(text.strip())
    if not sentences:
        return text.strip()
    first = sentences[0]
    if len(first.split()) < 2 and len(sentences) > 1:
        first = f"{first} {sentences[1]}"
    return first


def _limit_to_one_sentence(response: AgentResponse) -> AgentResponse:
    """Cut a bystander's utterance to its first sentence (logged when something was cut)."""
    if not response.utterance:
        return response
    first = first_sentence(response.utterance)
    if first == response.utterance:
        return response
    logger.info("Cut %s's utterance to one sentence (%d -> %d chars)",
                response.agent_id, len(response.utterance), len(first))
    return response.model_copy(update={"utterance": first})


# ---------------------------------------------------------------------------
# Salvage: a reply cut off at max_tokens (or otherwise malformed) must not be spoken as raw JSON
# ---------------------------------------------------------------------------

_DECODER = json.JSONDecoder()
_WS = " \t\r\n"


@dataclass(frozen=True)
class _Partial:
    """A value that was cut off. Only a cut-off utterance is ever used (up to its last full sentence)."""
    value: Any


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in _WS:
        i += 1
    return i


def _partial_string(text: str, i: int) -> str:
    """The decoded text of an unterminated JSON string starting at text[i] (a quote), or ""."""
    chunk = text[i:]
    for cut in range(0, 8):  # drop a dangling backslash or half an escape sequence
        try:
            return json.loads((chunk[:len(chunk) - cut] if cut else chunk) + '"')
        except json.JSONDecodeError:
            continue
    return ""


def _tolerant_value(text: str, i: int, partial_objects: bool = False) -> tuple[Any, int, bool]:
    """Parse one JSON value at `i`: (value, end, complete). An incomplete value is returned as far as it goes."""
    i = _skip_ws(text, i)
    if i >= len(text):
        return None, i, False
    ch = text[i]
    if ch == "{":
        return _tolerant_object(text, i)
    if ch == "[":
        return _tolerant_array(text, i, partial_objects)
    try:
        value, end = _DECODER.raw_decode(text, i)
    except json.JSONDecodeError:
        if ch == '"':
            return _partial_string(text, i), len(text), False
        return None, i, False
    if ch == '"':
        return value, end, True
    # A number or literal that runs to the end of the text may have been cut short ("0.1" of "0.12").
    return value, end, end < len(text)


def _tolerant_object(text: str, i: int, entry_key: str | None = None) -> tuple[dict, int, bool]:
    """Parse an object, keeping every complete key/value pair; the cut-off one is a `_Partial`.

    A value under `entry_key` may keep a partly written last object (the agent entry being written).
    """
    obj: dict[str, Any] = {}
    i += 1
    while True:
        i = _skip_ws(text, i)
        if i >= len(text):
            return obj, i, False
        ch = text[i]
        if ch == "}":
            return obj, i + 1, True
        if ch == ",":
            i += 1
            continue
        if ch != '"':
            return obj, len(text), False  # malformed
        try:
            key, i = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            return obj, len(text), False  # the key itself was cut off
        i = _skip_ws(text, i)
        if i >= len(text) or text[i] != ":":
            return obj, len(text), False
        value, end, complete = _tolerant_value(text, i + 1, partial_objects=(key == entry_key))
        if complete:
            obj[key] = value
            i = end
            continue
        if key == entry_key or value not in (None, "", [], {}):
            obj[key] = _Partial(value)
        return obj, len(text), False


def _tolerant_array(text: str, i: int, partial_objects: bool = False) -> tuple[list, int, bool]:
    """Parse an array, keeping the complete elements (and a partly written last object if asked)."""
    items: list[Any] = []
    i += 1
    while True:
        i = _skip_ws(text, i)
        if i >= len(text):
            return items, i, False
        ch = text[i]
        if ch == "]":
            return items, i + 1, True
        if ch == ",":
            i += 1
            continue
        value, end, complete = _tolerant_value(text, i)
        if complete:
            items.append(value)
            i = end
            continue
        if partial_objects and isinstance(value, dict) and value:
            items.append(value)
        return items, len(text), False


def _complete_sentences(text: str) -> str:
    """`text` up to its last sentence end; "" when it has none (one cut-off sentence)."""
    last = None
    for m in re.finditer(r"""[.!?\u2026]+["')\]]*(?=\s|$)""", text):
        last = m
    return text[:last.end()].strip() if last else ""


def _unwrap_partial(value: Any) -> Any:
    """The complete part of a cut-off value: a list or dict keeps its complete members, a string nothing."""
    if isinstance(value, _Partial):
        inner = _unwrap_partial(value.value)
        return inner if isinstance(inner, (list, dict)) else None
    if isinstance(value, dict):
        return {k: v for k, v in ((k, _unwrap_partial(v)) for k, v in value.items()) if v is not None}
    if isinstance(value, list):
        return [_unwrap_partial(v) for v in value if not isinstance(v, _Partial)]
    return value


def _clean_salvaged_entry(entry: dict) -> dict:
    """Plain values only. A cut-off list or object keeps its complete members; a cut-off string is dropped,
    except an utterance, which keeps its full sentences."""
    out: dict[str, Any] = {}
    for key, value in entry.items():
        if isinstance(value, _Partial):
            if key in ("utterance", "brief_utterance") and isinstance(value.value, str):
                text = _complete_sentences(value.value)
                if text:
                    out[key] = text
                continue
            kept = _unwrap_partial(value)
            if kept:
                out[key] = kept
            continue
        out[key] = _unwrap_partial(value)
    return out


def _try_salvage(
    text: str,
    expected_agent_ids: list[str],
    allowed: dict[str, frozenset[str]] | None,
    one_sentence: frozenset[str],
) -> list[AgentResponse] | None:
    """Recover a reply that is JSON up to a point (cut off at max_tokens, or broken part-way).

    Keeps each entry's complete leading fields; the field that was being written is dropped, and a
    cut-off utterance is kept up to its last full sentence. Returns None when the text does not
    look like a `{"responses": [...]}` reply at all, so ordinary prose still takes the plaintext path.
    """
    start = text.find("{")
    if start < 0:
        return None
    try:
        top, _end, _complete = _tolerant_object(text, start, entry_key="responses")
    except RecursionError:
        return None
    raw = top.get("responses")
    entries = raw.value if isinstance(raw, _Partial) else raw
    if not isinstance(entries, list):
        return None
    cleaned = [_clean_salvaged_entry(e) for e in entries if isinstance(e, dict)]
    responses = _responses_from_data(
        {"responses": cleaned}, expected_agent_ids, allowed, one_sentence, ExtractionLevel.SALVAGED)
    logger.warning(
        "Reply was cut off or malformed (%d chars): salvaged %d entr%s from its complete fields",
        len(text), len(cleaned), "y" if len(cleaned) == 1 else "ies")
    return responses
