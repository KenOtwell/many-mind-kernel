"""
SKSE wire protocol translation.

Parse inbound: type|localts|gamets|data → ParsedEvent
Format outbound: AgentResponse → NPCName|ScriptQueue|text/expression/listener/animation/phonetic\r\n
(speech) and NPCName|command|Cmd@params\r\n (everything else). See speech_audio.py for how the audio of a
speech line reaches the game.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

from falcon.src.speech_audio import SPEECH_WIRE, speech_text
from shared.constants import (
    FALCON_LOCAL_TYPES, SESSION_TYPES,
    COMMAND_VOCABULARY, WIRE_LINE_ENDING, WIRE_ACTION_PARAM_SEPARATOR,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Inbound: SKSE → Falcon
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParsedEvent:
    """A parsed SKSE inbound event."""
    event_type: str
    local_ts: str
    game_ts: float
    data: str
    is_local: bool
    is_session: bool

    @property
    def needs_forwarding(self) -> bool:
        """Whether this event should be forwarded to Progeny."""
        return not self.is_local


def parse_event(raw_body: str) -> Optional[ParsedEvent]:
    """
    Parse an SKSE inbound event from pipe-delimited wire format.

    Format: type|localts|gamets|data
    Returns None if malformed (never raises).
    """
    stripped = raw_body.strip()
    if not stripped:
        logger.warning("Empty event body received")
        return None

    # Split on first 3 pipes — data field may contain pipes
    parts = stripped.split("|", 3)
    if len(parts) < 3:
        logger.warning("Malformed event (need ≥3 pipe fields): %.100s", stripped)
        return None

    event_type = parts[0].lower().strip()
    local_ts = parts[1].strip()
    game_ts_str = parts[2].strip()
    data = parts[3] if len(parts) > 3 else ""

    try:
        game_ts = float(game_ts_str)
    except ValueError:
        logger.warning("Invalid game_ts '%s', defaulting to 0.0", game_ts_str)
        game_ts = 0.0

    return ParsedEvent(
        event_type=event_type,
        local_ts=local_ts,
        game_ts=game_ts,
        data=data,
        is_local=event_type in FALCON_LOCAL_TYPES,
        is_session=event_type in SESSION_TYPES,
    )


# ---------------------------------------------------------------------------
# Outbound: Falcon → SKSE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WireResponse:
    """A single CHIM wire protocol response line."""
    npc_name: str
    response_type: str  # "dialogue" or "command"
    content: str

    def format(self) -> str:
        """Render as CHIM wire line: NPCName|type|content\\r\\n"""
        return f"{self.npc_name}|{self.response_type}|{self.content}{WIRE_LINE_ENDING}"


def format_dialogue(npc_name: str, text: str) -> WireResponse:
    """Legacy dialogue line (`NPC|dialogue|text`). The current plugin's string table has no such line type;
    kept for `MMK_SPEECH_WIRE=dialogue` and for old tests."""
    return WireResponse(npc_name=npc_name, response_type="dialogue", content=text)


def format_speech(npc_name: str, text: str, listener: str = "", expression: str = "",
                  animation: str = "", phonetic: str = "") -> WireResponse:
    """A spoken line as the CHIM plugin parses it: `NPC|ScriptQueue|text/expression/listener/animation/phonetic`.

    This is the form HerikaServer's `returnLines` emits. The plugin hashes `text` (md5) to find the audio it
    downloads from `/soundcache/<md5>.wav`, so the text here must be exactly the text the WAV was keyed by
    (see speech_audio.speech_text). Empty expression, animation and phonetic fields are valid.
    """
    fields = [text, expression, listener, animation, phonetic]
    return WireResponse(npc_name=npc_name, response_type="ScriptQueue", content="/".join(fields))


def _listener_of(actions: list[dict], acts: Optional[list[dict]]) -> str:
    """Who the line is aimed at, when the agent said so with a `Talk` effector aimed at an NPC."""
    candidates: list[str] = []
    for act in acts or []:
        if isinstance(act, dict) and act.get("name") == "Talk":
            args = act.get("arguments")
            candidates.append(str(args.get("target") or "") if isinstance(args, dict) else "")
    candidates.extend(str(a.get("target") or "") for a in actions if a.get("command") == "Talk")
    for target in candidates:
        cleaned = speech_text(target)
        if cleaned and cleaned.lower() not in ("player", "the player"):
            return cleaned
    return ""


# Characters that would break wire framing if they appeared inside a command
# parameter: '|' separates the NPC/type/content fields, '@' separates parameters,
# CR/LF end the line. Parameters come from LLM output, so strip them rather than
# let a parameter forge a second wire line.
_PARAM_UNSAFE = re.compile(r"[|@\r\n]+")


def _clean_param(value: Any) -> str:
    """Render one command parameter safely for the wire."""
    return _PARAM_UNSAFE.sub(" ", str(value)).strip()


def format_action(npc_name: str, command: str,
                   target: str = "", item: str = "",
                   extra: tuple[str, ...] = ()) -> WireResponse:
    """Format an action command line for SKSE.

    Parameters are joined with '@' after target and item: Command@target@item@extra...
    Empty parameters are skipped; unsafe wire characters are stripped from each.
    """
    params_parts = [c for c in (_clean_param(p) for p in (target, item, *extra)) if c]
    params = WIRE_ACTION_PARAM_SEPARATOR.join(params_parts)
    action_str = f"{command}{WIRE_ACTION_PARAM_SEPARATOR}{params}" if params else command

    return WireResponse(npc_name=npc_name, response_type="command", content=action_str)


def _act_params(arguments: dict) -> tuple[str, str, tuple[str, ...]]:
    """Split an Act's arguments into (target, item, extra) wire parameters.

    `target` and `item` come first, matching the legacy ActionCommand layout;
    any other scalar arguments follow in the order the LLM wrote them. Nested
    values (dicts/lists) and None carry no wire representation and are skipped.
    """
    def scalar(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (str, int, float)):
            return str(value)
        return ""

    target = scalar(arguments.get("target"))
    item = scalar(arguments.get("item"))
    extra = tuple(
        s for k, v in arguments.items()
        if k not in ("target", "item") and (s := scalar(v))
    )
    return target, item, extra


def _effector_lines(
    agent_id: str,
    actions: list[dict],
    acts: Optional[list[dict]],
) -> list[WireResponse]:
    """Wire lines for an agent's effectors, from `acts` (primary) and legacy `actions`.

    Acts run in ascending `group` order (stable within a group). The wire is an
    ordered list of lines the engine works through one at a time, so a group's
    parallelism can't be expressed here; the groups are flattened in order.
    Perceptual and cognitive acts have no engine counterpart and are not sent.
    Legacy `actions` are appended only if they aren't already covered by an act
    with the same command and parameters, so an LLM that emits both doesn't
    cause a command to fire twice. Unknown commands are dropped with a warning.
    """
    lines: list[WireResponse] = []
    seen: set[str] = set()

    def emit(cmd: str, target: str, item: str, extra: tuple[str, ...]) -> None:
        if cmd not in COMMAND_VOCABULARY:
            logger.warning("Dropping unknown command '%s' for %s", cmd, agent_id)
            return
        line = format_action(agent_id, cmd, target=target, item=item, extra=extra)
        if line.content in seen:
            return
        seen.add(line.content)
        lines.append(line)

    effectors = [
        a for a in (acts or [])
        if isinstance(a, dict) and a.get("category", "effector") == "effector"
    ]
    for act in sorted(effectors, key=lambda a: a.get("group", 0) or 0):
        arguments = act.get("arguments")
        target, item, extra = _act_params(arguments if isinstance(arguments, dict) else {})
        emit(act.get("name", ""), target, item, extra)

    for action in actions:
        emit(
            action.get("command", ""),
            action.get("target", "") or "",
            action.get("item", "") or "",
            (),
        )
    return lines


def format_agent_responses(
    agent_id: str,
    utterance: Optional[str],
    actions: list[dict],
    actor_value_deltas: Optional[dict] = None,
    acts: Optional[list[dict]] = None,
) -> list[WireResponse]:
    """
    Convert one agent's response into CHIM wire lines.

    Order: dialogue, then effectors (acts, then legacy actions), then actor
    value deltas. Actor value deltas are emitted as SetBehavior commands:
        NPCName|command|SetBehavior@Aggression@2
    These are handled in-game by MMKSetBehavior.psc via CHIM_CommandReceived.
    Unknown commands are dropped (logged as warnings).
    """
    lines: list[WireResponse] = []

    if utterance:
        if SPEECH_WIRE.lower() == "dialogue":
            lines.append(format_dialogue(agent_id, utterance))
        else:
            lines.append(format_speech(agent_id, speech_text(utterance), listener=_listener_of(actions, acts)))

    lines.extend(_effector_lines(agent_id, actions, acts))

    # Actor value deltas — emit as SetBehavior@ValueName@NewValue
    # The DLL forwards these via CHIM_CommandReceived to MMKSetBehavior.psc
    if actor_value_deltas:
        for value_name, new_value in actor_value_deltas.items():
            if new_value is not None:
                lines.append(format_action(
                    agent_id, "SetBehavior",
                    target=value_name,
                    item=str(new_value),
                ))

    return lines


def format_turn_response(responses: list[dict]) -> str:
    """
    Format a complete TurnResponse into a CHIM wire protocol string.

    Input: list of AgentResponse dicts (from TurnResponse.responses).
    Output: multi-line string ready to return to SKSE plugin.
    Includes actor_value_deltas as SetBehavior commands.
    """
    all_lines: list[WireResponse] = []
    for resp in responses:
        agent_id = resp.get("agent_id", "Unknown")
        utterance = resp.get("utterance")
        actions = resp.get("actions") or []
        acts = resp.get("acts") or []
        # actor_value_deltas: {"Aggression": 2, "Confidence": 3, ...} (None values skipped)
        avd_raw = resp.get("actor_value_deltas") or {}
        avd = {k: v for k, v in avd_raw.items() if v is not None}
        all_lines.extend(format_agent_responses(agent_id, utterance, actions, avd, acts=acts))

    return "".join(line.format() for line in all_lines)
