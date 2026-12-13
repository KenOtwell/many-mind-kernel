"""
Merge the CHIM DLL's duplicate player `_speech` events.

Observed in the 2026-06-09 live session (falcon-20260609-144619.log): every
player utterance arrives as TWO `_speech` events, a millisecond apart, on
separate HTTP connections, in nondeterministic order (111 of 111 pairs):

  * a *resolved* event  — listener is the real NPC, carries `distance`, and the
    speech text is prefixed with the speaker ("Ken:hello");
  * a *placeholder* event — listener is the unexpanded CHIM template token
    `#HERIKA_NPC1#`, no `distance`, bare text ("hello"). Same speaker,
    companions, location and game_ts.

The DLL is closed-source (`_speech|{}|{}|{}` is compiled in), so the duplicate
cannot be suppressed at its origin. This module removes it at Falcon's ingress.

Rule (structural, no semantic interpretation — Falcon's black-box contract):
  * A `_speech` whose listener is an unresolved template token (`#NAME#`) is a
    placeholder. It is held back from the tick buffer, not forwarded.
  * If a resolved event with the same (game_ts, speaker, speech) arrives —
    before or after the placeholder — the placeholder is discarded and the
    resolved event wins.
  * A placeholder that gets no resolved partner within `grace_s` is released
    unchanged on the next tick, so a lone placeholder is never lost (the
    sample had none, but one sample is not proof there can't be one).

Resolved events and every non-`_speech` event pass straight through. Not
thread-safe by design: TickAccumulator calls it under its own asyncio lock.
"""
from __future__ import annotations

import logging
import re
import time
from collections import OrderedDict
from typing import Callable, Optional

from shared.schemas import TypedEvent

logger = logging.getLogger(__name__)

# CHIM template tokens look like "#HERIKA_NPC1#".
_TEMPLATE_TOKEN_RE = re.compile(r"^#[A-Za-z0-9_]+#$")

_MatchKey = tuple[float, str, str]

# A leading "Speaker:" label ("Ken:anyway"), at most 40 characters before the colon.
_SPEAKER_PREFIX_RE = re.compile(r"^[^:\n]{1,40}:\s*")


def speech_text_key(text: str) -> str:
    """Comparable form of an utterance: the leading "Speaker:" label removed, case and
    whitespace folded. The player's input event and the DLL's resolved `_speech` event both
    carry the label, the placeholder `_speech` does not; this makes all three comparable."""
    stripped = _SPEAKER_PREFIX_RE.sub("", (text or "").strip(), count=1)
    return " ".join(stripped.lower().split())


def is_unresolved_listener(listener: object) -> bool:
    """True when `listener` is an unexpanded CHIM template token, e.g. "#HERIKA_NPC1#"."""
    return isinstance(listener, str) and bool(_TEMPLATE_TOKEN_RE.match(listener.strip()))


def _match_key(event: TypedEvent) -> Optional[_MatchKey]:
    """Identity of one player utterance, shared by both duplicates.

    The resolved copy prefixes the text with "<speaker>:"; strip it so both
    copies produce the same key. Returns None if the event isn't a usable
    `_speech` (no parsed data), in which case it is never merged.
    """
    parsed = event.parsed_data
    if event.event_type != "_speech" or not parsed:
        return None
    speaker = str(parsed.get("speaker") or "").strip()
    text = str(parsed.get("speech") or "").strip()
    prefix = f"{speaker}:"
    if speaker and text.lower().startswith(prefix.lower()):
        text = text[len(prefix):].strip()
    return (event.game_ts, speaker.lower(), text)


class SpeechMerger:
    """Drops the placeholder half of each duplicated `_speech` pair."""

    def __init__(
        self,
        grace_s: float = 0.5,
        memory_s: float = 10.0,
        max_tracked: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._grace_s = grace_s          # how long a placeholder waits for a partner
        self._memory_s = memory_s        # how long a resolved event is remembered
        self._max_tracked = max_tracked  # bound on both tables
        self._clock = clock
        # Placeholders awaiting a resolved partner: key -> (held_at, event).
        self._held: "OrderedDict[_MatchKey, tuple[float, TypedEvent]]" = OrderedDict()
        # Resolved events seen recently: key -> seen_at (for placeholders arriving second).
        self._resolved: "OrderedDict[_MatchKey, float]" = OrderedDict()
        self.merged = 0         # placeholders discarded because a resolved partner existed
        self.released_solo = 0  # placeholders forwarded because no partner showed up

    # ------------------------------------------------------------------

    def offer(self, event: TypedEvent) -> bool:
        """Decide whether `event` goes into the tick buffer now.

        Returns True to buffer it (resolved `_speech` and everything else),
        False when it was held for a partner or discarded as a duplicate.
        """
        key = _match_key(event)
        if key is None:
            return True

        now = self._clock()
        self._prune(now)
        listener = event.parsed_data.get("listener", "")  # type: ignore[union-attr]

        if is_unresolved_listener(listener):
            if key in self._resolved:
                self._count_merge(event, "resolved partner arrived first")
                return False
            if key in self._held:
                self._count_merge(event, "repeat placeholder")
                return False
            if len(self._held) >= self._max_tracked:
                return True  # table full: fail open, never lose an event
            self._held[key] = (now, event)
            return False

        # Resolved listener: remember it and cancel any held placeholder.
        self._resolved[key] = now
        if len(self._resolved) > self._max_tracked:
            self._resolved.popitem(last=False)
        held = self._held.pop(key, None)
        if held is not None:
            self._count_merge(held[1], "resolved partner arrived second")
        return True

    def release_due(self) -> list[TypedEvent]:
        """Placeholders that waited `grace_s` with no partner; forward them unchanged."""
        now = self._clock()
        due = [k for k, (held_at, _) in self._held.items() if now - held_at >= self._grace_s]
        released: list[TypedEvent] = []
        for key in due:
            _, event = self._held.pop(key)
            released.append(event)
            self.released_solo += 1
            logger.info(
                "Placeholder _speech had no resolved partner — forwarding unchanged "
                "(listener=%s speaker=%s)",
                event.parsed_data.get("listener") if event.parsed_data else "?",
                event.parsed_data.get("speaker") if event.parsed_data else "?",
            )
        return released

    def reset(self) -> None:
        """Forget all state (session reset)."""
        self._held.clear()
        self._resolved.clear()

    # ------------------------------------------------------------------

    def _count_merge(self, placeholder: TypedEvent, why: str) -> None:
        self.merged += 1
        logger.info(
            "Merged duplicate _speech (placeholder listener=%s dropped; %s)",
            placeholder.parsed_data.get("listener") if placeholder.parsed_data else "?",
            why,
        )

    def _prune(self, now: float) -> None:
        """Forget resolved events older than `memory_s` (oldest first)."""
        while self._resolved:
            key, seen_at = next(iter(self._resolved.items()))
            if now - seen_at <= self._memory_s:
                break
            del self._resolved[key]
