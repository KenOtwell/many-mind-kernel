"""Which game events are NARRATIVE and which are STATE (Ken, 2026-12-19).

  narrative  something that happened: a line spoken, a death, an item given, a place reached, a quest moving. These
             are cached per NPC until that NPC next fires, none skipped, and presented to it as events
             (progeny/src/narrative_ledger.py).
  state      what things currently are: the `infonpc` list, the scene poll, an NPC's stats, its registration. These
             just update state; they are never cached or presented as events. (`infonpc` and the scene poll never
             reach the cache at all; `updatestats` arrives every ~3 s per NPC in combat, and `addnpc` carries 43
             raw fields.)

Unknown event types are NOT narrative: an event the code has not classified is not shown as something that happened.
Add a type to NARRATIVE_TYPES when it should be. (Before this, every unrouted event type became a line in the prompt's
`shared_events`, including bulk world data.)

`describe` is the one place an event is turned into a sentence, so the prompt and the memory written for the event
say the same thing. A `_speech` event is the line, not the JSON envelope the game sent (audio path, companions, ...).
"""
from __future__ import annotations

from typing import Any, Callable

NARRATIVE_TYPES: frozenset[str] = frozenset({
    "_speech", "chat", "rechat",                       # something said
    "death", "itemtransfer",                           # something that happened to someone
    "location",                                        # a place reached
    "quest", "_quest", "_uquest", "_questdata",        # a quest moving
    "book", "contentbook",                             # something read
})

# `info*` events are CHIM's general "this happened" lines ("Lydia drew her weapon"), except these, which are state.
_INFO_STATE: frozenset[str] = frozenset({"infonpc", "infonpc_close", "infosave"})

# A line longer than this is cut when it is shown (the memory write keeps the whole event).
MAX_TEXT = 300


def is_narrative(event_type: str) -> bool:
    """True for an event that is something that happened; False for state and for any unclassified type."""
    if event_type in NARRATIVE_TYPES:
        return True
    return event_type.startswith("info") and event_type not in _INFO_STATE


def is_players_speech(event: Any, active_npc_ids: list[str] | tuple[str, ...]) -> bool:
    """A `_speech` event whose speaker is not one of the NPCs: the player talking. The player's own words are the
    turn's `player_input` and each hearer's dialogue history and memory, so they are not also an event in the cache."""
    if event.event_type != "_speech" or not event.parsed_data:
        return False
    return str(event.parsed_data.get("speaker") or "") not in active_npc_ids


def describe(event: Any, is_non_agent: Callable[[object], bool] = lambda name: False) -> str:
    """One sentence for an event, or "" when there is nothing to say.

    `is_non_agent` says whether a name is the player or a placeholder; a line spoken to such a name reads
    "Lydia said: ..." and not "Lydia said to Ken: ...".
    """
    pd = event.parsed_data or {}
    if event.event_type in ("_speech", "chat", "rechat") and pd:
        speech = str(pd.get("speech") or "").strip()
        if not speech:
            return ""
        speaker = str(pd.get("speaker") or "").strip()
        listener = str(pd.get("listener") or "").strip()
        to = f" to {listener}" if listener and listener != speaker and not is_non_agent(listener) else ""
        return f"{speaker} said{to}: {speech}" if speaker else speech
    return (event.raw_data or "").strip()


def clip(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 1].rstrip() + "\u2026"
