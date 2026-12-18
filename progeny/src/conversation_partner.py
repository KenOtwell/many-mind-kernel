"""Sticky conversation partner (Ken's rule, 2026-12-08; minimal version 2026-12-13).

Who is the player talking to? The rule, strongest signal first:

  1. A name in the player's line, or a reference that picks out exactly one NPC (their occupation, race
     or gender, said as a vocative: "Innkeeper, ...", "hey, you, the elf"), makes that NPC the partner.
  2. Otherwise the remembered partner keeps the turn, for as long as they are within earshot. Nothing the
     game reports about who the player faces takes the partner away; only 1 and 3 do.
  3. An attention cue ("excuse me", "hey you", "you with the ...") lifts the stickiness for this turn and
     the partner is chosen afresh (the old partner is not excluded).
  4. With no partner: the NPC the game says the player faces (`listener`, a stand-in for facing and
     nearness until Falcon reports positions and headings), else an NPC who just spoke to the player, else
     the only NPC in earshot, else nobody in particular. Several candidates answer together (group
     addressed); the player learns to use a name when they want one answer.

The partner is forgotten when they leave earshot (the game's `infonpc` list marks them far away or drops
them), when the conversation closes (`infonpc_close` lists them), when they leave the scene, or on a
session reset. There is no idle timeout unless MMK_PARTNER_IDLE_SECONDS is set above 0.

Not built: the geometric rule (mutual gaze under 5 feet in a crowd, closest person in a 120 degree forward
cone). It needs player heading, NPC facing and positions from Falcon.
"""
from __future__ import annotations

import os
import re
import time
from typing import Callable, Iterable, Mapping, NamedTuple

# 0 (default) = no idle timeout: the partner stays until something releases them.
DEFAULT_IDLE_SECONDS = float(os.environ.get("MMK_PARTNER_IDLE_SECONDS", "0"))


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

        Forgotten (and None returned) when idle for too long (only if an idle timeout is set) or when
        they are no longer in the scene (`present_ids`, if given). Remembered but not returned when they
        are present yet not among `available_ids` (not scheduled this turn): they may be scheduled again
        next turn.
        """
        if self._partner is None:
            return None
        if self._idle_seconds > 0 and self._clock() - self._last_used > self._idle_seconds:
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


# ---------------------------------------------------------------------------
# Attention cues and references (the player turns to someone without naming them)
# ---------------------------------------------------------------------------

# Phrases that mean "I am turning to someone else". A false hit is cheap: the stickiness lapses for one
# turn and the partner is chosen afresh, so the same NPC can be chosen again.
_CUE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"\bexcuse me\b",
    r"\bpardon( me)?\b",
    r"\bhey\b",
    r"\boi\b",
    r"\boy\b",
    r"\bpsst\b",
    r"\byou there\b",
    r"\bover here\b",
    r"\byou,? (?:with|in|by|behind|over|at|near|beside|wearing|holding|carrying)\b",
)]


def has_attention_cue(text: str) -> bool:
    """True when the line contains a phrase that turns the player toward someone new."""
    return bool(text) and any(p.search(text) for p in _CUE_PATTERNS)


_WORD = re.compile(r"[a-z']+")
_STOP = frozenset({"the", "and", "for", "with", "from", "of", "a", "an", "in", "at", "to", "on"})
_FEMALE_WORDS = frozenset({"woman", "lady", "girl", "madam", "miss", "female"})
_MALE_WORDS = frozenset({"man", "guy", "fellow", "sir", "boy", "lad", "male"})


def reference_terms(descriptor: Mapping[str, str]) -> set[str]:
    """Words a player might use to point at an NPC: occupation and race words, and gender nouns.

    `descriptor` has the keys occupation, race and gender (each a string, possibly empty), as the NPC's
    identity profile gives them.
    """
    terms: set[str] = set()
    for key in ("occupation", "race"):
        for tok in _WORD.findall(str(descriptor.get(key) or "").lower()):
            if len(tok) >= 3 and tok not in _STOP:
                terms.add(tok)
    gender = str(descriptor.get("gender") or "").lower()
    if "female" in gender:  # checked first: "female" contains "male"
        terms |= _FEMALE_WORDS
    elif "male" in gender:
        terms |= _MALE_WORDS
    return terms


def referenced_ids(text: str, descriptors: Mapping[str, Mapping[str, str]] | None, cue: bool,
                   among: Iterable[str]) -> list[str]:
    """NPCs the line points at by description rather than by name.

    A description counts only when it is said as a vocative: anywhere in a line that has an attention cue,
    otherwise within its first three words ("Innkeeper, a room please"). Said later in a sentence it is
    probably a topic ("I am looking for a guard"), not a way of addressing someone.
    """
    if not text or not descriptors:
        return []
    tokens = _WORD.findall(text.lower())
    window = tokens if cue else tokens[:3]
    window_set = set(window) | {t[:-1] for t in window if len(t) > 3 and t.endswith("s")}
    return [i for i in among if i in descriptors and reference_terms(descriptors[i]) & window_set]


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def resolve_with_partner(partner: ConversationPartner, resolved: tuple[str | None, str | None],
                         available_ids: list[str], present_ids: list[str] | None = None, *,
                         player_input: str = "", earshot_ids: Iterable[str] | None = None,
                         descriptors: Mapping[str, Mapping[str, str]] | None = None) -> str | None:
    """Turn the resolver's (addressee, source) into the turn's addressee, applying and updating the partner.

    `resolved` is prompt_formatter.resolve_addressee_with_source(): source is "name", "listener",
    "speaker" or None. `earshot_ids` are the NPCs within earshot (None = not known, everyone loaded
    counts). `descriptors` maps agent id to {occupation, race, gender} for references like "the innkeeper".
    """
    who, source = resolved
    if source == "name":  # explicit: this is the partner now
        partner.set(who)
        return who

    cue = has_attention_cue(player_input)
    referenced = referenced_ids(player_input, descriptors, cue, available_ids)
    if referenced:  # a description picks out one NPC (the partner) or several (they all may answer)
        if len(referenced) == 1:
            partner.set(referenced[0])
            return referenced[0]
        partner.clear()
        return None

    earshot = None if earshot_ids is None else set(earshot_ids)
    presence = present_ids
    if earshot is not None:  # the partner stays only while in earshot
        base = present_ids if present_ids is not None else available_ids
        presence = [i for i in base if i in earshot]
    current = partner.current(available_ids, presence)
    if current is not None and not cue:  # sticky: nothing the player said turns away from them
        partner.touch()
        return current
    if cue:  # the player turned to someone: the partner is chosen afresh
        partner.clear()

    if source == "listener":  # who the game says the player faces (stand-in for facing and nearness)
        partner.set(who)
        return who
    if source == "speaker" and not cue:  # no partner yet: the last NPC who spoke to the player
        partner.set(who)
        return who
    in_earshot = [i for i in available_ids if earshot is None or i in earshot]
    if len(in_earshot) == 1:  # only one NPC could be meant
        partner.set(in_earshot[0])
        return in_earshot[0]
    return None  # several (or none) pass: group addressed


# ---------------------------------------------------------------------------
# Wire samples
# ---------------------------------------------------------------------------

# The DLL puts a parenthesised status after a name; its string table has exactly these six (Falcon's
# `event_parsers` strips the same set). Only they are removed, so a name that merely contains parentheses
# is left alone. Seen on the wire so far: "far away" and "hostile" (several can follow one name).
_ANNOTATION = re.compile(r"\s*\((busy|dead|far away|hostile|in combat|looking at)\)\s*$", re.IGNORECASE)


def split_annotations(token: str) -> tuple[str, list[str]]:
    """'Bear (hostile) (far away)' -> ('Bear', ['hostile', 'far away']); 'Bryst' -> ('Bryst', []).

    Annotations come back lowercased, in wire order. This is the raw-string fallback for when Falcon sent
    no parsed data; Falcon's own parser does the same split.
    """
    name = (token or "").strip()
    notes: list[str] = []
    while True:
        m = _ANNOTATION.search(name)
        if not m:
            break
        notes.append(m.group(1).lower())
        name = name[: m.start()].strip()
    notes.reverse()
    return name, notes


def parse_participants(raw_data: str = "", parsed_data: dict | None = None) -> list[str]:
    """Names in an `infonpc_close` event, e.g. "Deem-Ja/Bryst//Ken" -> ["Deem-Ja", "Bryst", "Ken"].

    Status annotations ("Bryst (far away)") are removed from the names.
    """
    if isinstance(parsed_data, dict):
        for key in ("participants", "npcs", "names"):
            value = parsed_data.get(key)
            if isinstance(value, (list, tuple)):
                return [str(v).strip() for v in value if str(v).strip()]
    names = (split_annotations(p)[0] for p in (raw_data or "").split("/"))
    return [n for n in names if n]


_BEINGS_PREFIX = re.compile(r"^\(?\s*beings in range:", re.IGNORECASE)


class Being(NamedTuple):
    """One entry of the game's `infonpc` list: who, whether they are far away, and any other status."""
    name: str
    far_away: bool
    status: frozenset[str]  # lowercased: busy, dead, hostile, in combat, looking at (never "far away")


def parse_being_list(raw_data: str = "", parsed_data: dict | None = None) -> list[Being] | None:
    """Every being the game lists as in range, in wire order; None when the event cannot be read.

    Falcon's parser gives {"beings": [{"name", "far_away"[, "status"]}, ...]}, where `status` holds any
    annotation other than "far away". The raw form (a June 2026 sample) is
    "(beings in range:Bryst,Deem-Ja (far away),Bear (hostile),)". Two of the same creature are two entries.
    """
    if isinstance(parsed_data, dict) and isinstance(parsed_data.get("beings"), (list, tuple)):
        beings: list[Being] = []
        for being in parsed_data["beings"]:
            if isinstance(being, dict) and str(being.get("name", "")).strip():
                notes = being.get("status") or []
                status = frozenset(str(n).strip().lower() for n in notes if str(n).strip()) \
                    if isinstance(notes, (list, tuple)) else frozenset()
                beings.append(Being(str(being["name"]).strip(), bool(being.get("far_away")),
                                    status - {"far away"}))
        return beings
    m = _BEINGS_PREFIX.match(raw_data or "")
    if not m:
        return None
    body = raw_data[m.end():].strip()
    if body.endswith(")") and body.count(")") > body.count("("):
        body = body[:-1].strip()  # the wrapper's closing parenthesis, not the one closing a status
    beings = []
    for token in body.split(","):
        name, notes = split_annotations(token)
        if name:
            beings.append(Being(name, "far away" in notes, frozenset(notes) - {"far away"}))
    return beings


def parse_beings(raw_data: str = "", parsed_data: dict | None = None) -> dict[str, bool] | None:
    """The NPCs the game lists as in range, as {name: far_away}; None when the event cannot be read.

    A name listed twice counts as far away only if every entry is. Status annotations are dropped here;
    parse_being_list() keeps them.
    """
    beings = parse_being_list(raw_data, parsed_data)
    if beings is None:
        return None
    out: dict[str, bool] = {}
    for being in beings:
        out[being.name] = out.get(being.name, True) and being.far_away
    return out
