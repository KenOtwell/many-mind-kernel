"""Narrative events, cached per NPC until that NPC next fires (Ken, 2026-12-19).

One append-only stream of the events that are something that happened (progeny/src/event_kinds.py). Each NPC has a
CURSOR into it: everything after the cursor that the NPC perceived is unseen by it. When an NPC fires, its prompt shows
what it has not seen and its cursor moves to the end of what was shown. An aborted generation shows nothing, so it
moves nothing. Nobody's events are dropped because someone else fired; they wait.

  audience  the NPCs who perceived an event (the speaker, the listener and the companions of a line; both parties of an
            item transfer), or None for an event everyone present perceives (a death, a place reached).
  arrival   an NPC starts at the end of the stream when it is first watched: it does not see what happened before it
            was there.

This replaces `AgentBuffer.carry`, which kept the last 20 events of the NPCs a round did not fire. The cache can hold
more than a prompt should show (the prompt shows the newest few and a count of the earlier ones: see
prompt_formatter), and when it is too long for memory the oldest entries are dropped. The raw memories (Qdrant) record
every event either way, so nothing is lost for recall.

Pure bookkeeping: no I/O.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Collection, Optional

logger = logging.getLogger(__name__)

# The most entries kept at all. Far above what any NPC is shown; it only bounds memory when nobody fires for a long time.
DEFAULT_KEEP = 500


@dataclass(frozen=True)
class Entry:
    seq: int
    event: Any                                  # the TypedEvent (kept for identity checks; the text is `text`)
    text: str
    audience: Optional[frozenset[str]] = None   # None: everyone present


class NarrativeLedger:
    def __init__(self, keep: int = DEFAULT_KEEP) -> None:
        self._keep = keep
        self._entries: list[Entry] = []
        self._next_seq = 1
        self._cursor: dict[str, int] = {}       # agent -> the last seq it has seen

    # -- writing ----------------------------------------------------------------------------------------------

    def append(self, event: Any, text: str, audience: Optional[Collection[str]] = None) -> int:
        """Add an event. Returns its sequence number."""
        entry = Entry(seq=self._next_seq, event=event, text=text,
                      audience=None if audience is None else frozenset(audience))
        self._next_seq += 1
        self._entries.append(entry)
        if len(self._entries) > self._keep:
            dropped = len(self._entries) - self._keep
            del self._entries[:dropped]
            logger.debug("Narrative ledger over its cap: dropped the oldest %d (raw memories keep them)", dropped)
        return entry.seq

    def watch(self, agent_id: str) -> None:
        """Start tracking an NPC at the end of the stream (it saw nothing before it was here). Idempotent."""
        self._cursor.setdefault(agent_id, self.last_seq())

    def reset(self) -> None:
        """A new session: nothing of the old one is carried."""
        self._entries.clear()
        self._cursor.clear()

    # -- reading ----------------------------------------------------------------------------------------------

    def last_seq(self) -> int:
        return self._next_seq - 1

    def unseen(self, agent_id: str, exclude: Collection[int] = ()) -> list[Entry]:
        """What this NPC perceived and has not seen, oldest first. `exclude` is a set of `id(event)` to leave out
        (events already shown another way, such as the group's shared events)."""
        cursor = self._cursor.get(agent_id)
        if cursor is None:
            return []
        return [e for e in self._entries
                if e.seq > cursor
                and (e.audience is None or agent_id in e.audience)
                and id(e.event) not in exclude]

    def mark_seen(self, agent_id: str, upto: int) -> None:
        """The NPC has now seen everything up to `upto` (a prompt that showed it was built at that point)."""
        if agent_id in self._cursor and upto > self._cursor[agent_id]:
            self._cursor[agent_id] = upto
            self._prune()

    def cursor(self, agent_id: str) -> Optional[int]:
        return self._cursor.get(agent_id)

    def _prune(self) -> None:
        """Drop what every watched NPC has seen."""
        if not self._cursor:
            return
        floor = min(self._cursor.values())
        if self._entries and self._entries[0].seq <= floor:
            self._entries = [e for e in self._entries if e.seq > floor]
