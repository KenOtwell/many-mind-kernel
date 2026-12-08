"""Sticky conversation partner (Ken's rule, 2026-12-08), stage 1: memory without geometry.

Conversation partners are sticky: the addressee does not change just because someone else is nearby. This
module keeps the partner between turns so a bare follow-up ("ok", a typed line) stays with whoever the
player was talking to.

Signals, strongest first (the resolver in prompt_formatter reports which one matched):
  name      the player named an NPC            -> becomes the partner
  listener  the game says the player faces X   -> becomes the partner (the game's own facing signal)
  partner   neither of the above               -> the remembered partner, if still around
  speaker   an NPC spoke to the player last    -> used only when there is no partner yet

The partner is forgotten when: the conversation ends (`infonpc_close` lists them), they leave the scene,
or nothing has been said to them for `idle_seconds`.

Stage 2 (not built; needs player heading, NPC facing and positions from Falcon) adds the geometric rule:
a new NPC takes over only by facing the player from under 5 feet in a crowd, or by being the closest person
in a 120 degree forward cone. Until then a different fresh listener always takes over, which is the
simplification to revisit.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Iterable

DEFAULT_IDLE_SECONDS = float(os.environ.get("MMK_PARTNER_IDLE_SECONDS", "180"))


class ConversationPartner:
    """Remembers who the player is talking to between turns."""

    def __init__(self, idle_seconds: float = DEFAULT_IDLE_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._idle_seconds = idle_seconds
        self._clock = clock
        self._partner: str | None = None
        self._last_used = 0.0

    @property
    def partner(self) -> str | None:
        """The remembered partner, without any presence or timeout check (for logging and tests)."""
        return self._partner

    def set(self, agent_id: str) -> None:
        self._partner = agent_id
        self._last_used = self._clock()

    def touch(self) -> None:
        """Refresh the idle timer: the partner was just spoken to."""
        self._last_used = self._clock()

    def clear(self) -> None:
        self._partner = None

    def current(self, available_ids: Iterable[str], present_ids: Iterable[str] | None = None) -> str | None:
        """The partner if there is one who can take this turn.

        Forgotten (and None returned) when idle for too long or when they are no longer in the scene
        (`present_ids`, if given). Remembered but not returned when they are present yet not among
        `available_ids` (not scheduled this turn): they may be scheduled again next turn.
        """
        if self._partner is None:
            return None
        if self._clock() - self._last_used > self._idle_seconds:
            self._partner = None
            return None
        if present_ids is not None and self._partner not in set(present_ids):
            self._partner = None
            return None
        return self._partner if self._partner in set(available_ids) else None

    def end_conversation(self, participants: Iterable[str]) -> bool:
        """Forget the partner if the ended conversation included them. True if it did."""
        if self._partner is not None and self._partner in set(participants):
            self._partner = None
            return True
        return False


def resolve_with_partner(partner: ConversationPartner, resolved: tuple[str | None, str | None],
                         available_ids: list[str], present_ids: list[str] | None = None) -> str | None:
    """Turn the resolver's (addressee, source) into the addressee, applying and updating the partner.

    `resolved` is prompt_formatter.resolve_addressee_with_source(): source is "name", "listener",
    "speaker" or None.
    """
    who, source = resolved
    if source in ("name", "listener"):  # an explicit signal: this is the partner now
        partner.set(who)
        return who
    current = partner.current(available_ids, present_ids)
    if current is not None:  # sticky: nothing says otherwise
        partner.touch()
        return current
    if source == "speaker":  # no partner yet: the last NPC who spoke to the player
        partner.set(who)
        return who
    return None


def parse_participants(raw_data: str = "", parsed_data: dict | None = None) -> list[str]:
    """Names in an `infonpc_close` event, e.g. "Deem-Ja/Bryst//Ken" -> ["Deem-Ja", "Bryst", "Ken"]."""
    if isinstance(parsed_data, dict):
        for key in ("participants", "npcs", "names"):
            value = parsed_data.get(key)
            if isinstance(value, (list, tuple)):
                return [str(v).strip() for v in value if str(v).strip()]
    return [p.strip() for p in (raw_data or "").split("/") if p.strip()]
