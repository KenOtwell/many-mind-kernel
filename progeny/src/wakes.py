"""Wake events: what gets an NPC a prompt without player text (Ken, 2026-12-19; build order step 3).

A WAKE makes an NPC ELIGIBLE. It does not fire it: the round policy (progeny/src/round_policy.py) chooses among the NPCs
that have something pending, and the rest keep their reasons until they fire. When an NPC does fire, its pending reasons
are presented as news to react to (the `wake` list of its block), together with everything it has not yet seen
(progeny/src/narrative_ledger.py), and they are cleared once its prompt has been answered.

Two parts, both pure (no I/O):

  WakeDetector  compares one tick's view of the scene with the last and says who should be woken, and why. Edges only:
                a standing condition ("a hostile bear is in range") wakes nobody again and again. The first view after a
                session reset is a baseline and wakes nobody, so loading into a scene with a bear already there is quiet.
  WakeBoard     the pending reasons per NPC, with a coalescing window (the same reason about the same subject within a
                few seconds is one reason with a count), a cap per NPC, and "silent" reasons that make an NPC eligible
                without being shown (the player spoke: it is already the turn's input and the NPC's history).

The wakes (Ken's list):
  combat_started / combat_ended   fighting starts or stops among those the game lists as in combat.
  hostile_seen / hostile_near     a dangerous being (the game's `(hostile)` mark) is newly listed, or one goes from far away to
                                  near; woken: the NPCs in earshot, so they can prepare. More of a kind already listed is a wake
                                  only while something is in combat. The game lists creatures as they come in and out of range, so
                                  a name is held for HOSTILE_HOLD_SECONDS after it last appeared: coming back inside that time is
                                  the same bear, not a new one (2026-12-22: 27 `hostile_seen` against 5 `hostile_gone`).
                                  The words say only what the game does: listed, in range, hostile. Never "close by" (that read as
                                  "attacking") and never "closing in" (nothing here measures movement).
  hostile_gone                    a RESOLUTION, not a wake: posted only to NPCs that still hold a pending reason about it,
                                  so they see the bear attacked and then that it is gone. Posted once the name has been unlisted
                                  for HOSTILE_HOLD_SECONDS.
  player_entered / player_left    the player came into, or left, the cell an NPC is in (the `location` event, resolved at
                                  the next `infonpc` list, which says who is there now).
  self_arrived / self_left        an NPC itself came into, or went out of, the player's range (a quest, or following):
                                  the game has no event for an NPC's own cell change, so this is its appearance in or
                                  disappearance from the `infonpc` list, outside the settling after a player move.
  arrived / left                  a NAMED NPC came into or went out of earshot: woken are the OTHER NPCs in earshot.
  spoken_to                       an NPC's line was directed at this NPC.
  player_spoke                    (silent) the player spoke within earshot.

"In earshot" is the game's own mark: listed in `infonpc` and not "(far away)". "Named" is decided by the caller
(registered by `addnpc` and has a seeded profile). Nothing here is measured against the real game: the cadence of
`infonpc` (median 6 s, up to 18 s) is why a player move waits for the next list.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Optional

logger = logging.getLogger(__name__)


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, str(default)))
    except ValueError:
        return default


# The same reason about the same subject inside this window is one reason with a count.
COALESCE_SECONDS = _env_float("MMK_WAKE_COALESCE_SECONDS", 5.0)
# How many reasons an NPC keeps pending; the oldest go first.
MAX_PENDING = 8
# A player move is resolved by the next `infonpc` list; if none comes within this, it is dropped.
MOVE_RESOLVE_SECONDS = _env_float("MMK_WAKE_MOVE_RESOLVE_SECONDS", 20.0)
# After a player move, changes to the list are its consequence, not NPCs arriving and leaving on their own.
SETTLE_SECONDS = _env_float("MMK_WAKE_SETTLE_SECONDS", 12.0)
# A hostile name that drops off the list is held this long before it counts as gone, and before its return counts as new.
HOSTILE_HOLD_SECONDS = _env_float("MMK_WAKE_HOSTILE_HOLD_SECONDS", 60.0)

_UNKNOWN_PLACE = ("", "Unknown")


@dataclass(frozen=True)
class SceneView:
    """One tick's view of the scene, taken from the accumulator (EventAccumulator.scene_view)."""
    location: str = "Unknown"
    list_version: int = 0                         # how many `infonpc` lists have been read (0: none yet)
    listed: dict[str, bool] = field(default_factory=dict)   # name -> far away, everything the game lists, the dead excluded
    hostile: dict[str, int] = field(default_factory=dict)   # name -> how many are marked hostile
    hostile_near: frozenset[str] = frozenset()    # hostile names with at least one that is not far away
    in_combat: frozenset[str] = frozenset()
    registered: frozenset[str] = frozenset()      # the NPCs (agents) present, the dead excluded

    @property
    def near(self) -> frozenset[str]:
        """Listed and not far away: in earshot."""
        return frozenset(name for name, far in self.listed.items() if not far)


@dataclass(frozen=True)
class Posting:
    """One reason to post to one NPC (or, with `resolves`, to whoever still holds an earlier reason about the subject)."""
    agent_id: str
    kind: str
    subject: str
    text: str
    silent: bool = False
    resolves: tuple[str, ...] = ()


@dataclass
class Wake:
    id: int
    kind: str
    subject: str
    text: str
    at: float
    count: int = 1
    silent: bool = False


@dataclass
class _Move:
    origin: str
    destination: str
    version: int                 # the list version before the move; a newer list says who is where now
    near_before: frozenset[str]
    at: float


class WakeDetector:
    def __init__(self, is_named: Callable[[str], bool] = lambda name: True,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._is_named = is_named
        self._clock = clock
        self._prev: Optional[SceneView] = None
        self._move: Optional[_Move] = None
        self._settled_until = 0.0
        # Hysteresis on the hostile lists: name -> [count, when last listed], and name -> when last listed near.
        self._held: dict[str, list] = {}
        self._held_near: dict[str, float] = {}
        self._eff: tuple[dict[str, int], frozenset[str]] = ({}, frozenset())

    def reset(self) -> None:
        """A new session: the next view is a baseline again."""
        self._prev = None
        self._move = None
        self._settled_until = 0.0
        self._held.clear()
        self._held_near.clear()
        self._eff = ({}, frozenset())

    def _hold(self, view: SceneView, now: float) -> tuple[dict[str, int], frozenset[str], list[str]]:
        """(hostile counts, hostile names that are near, names that have really gone) with the flicker taken out.

        A name stays in the first two for HOSTILE_HOLD_SECONDS after the game last listed it (near, for the second), so a
        creature that drops in and out of range between two lists is one creature. `gone` is the names that have been
        unlisted that long: only then is it gone.
        """
        gone: list[str] = []
        for name, count in view.hostile.items():
            self._held[name] = [count, now]
        for name in sorted(self._held):
            if name not in view.hostile and now - self._held[name][1] >= HOSTILE_HOLD_SECONDS:
                del self._held[name]
                gone.append(name)
        for name in view.hostile_near:
            self._held_near[name] = now
        for name in list(self._held_near):
            if name not in view.hostile_near and (name not in self._held or now - self._held_near[name] >= HOSTILE_HOLD_SECONDS):
                del self._held_near[name]
        return {n: c for n, (c, _) in self._held.items()}, frozenset(self._held_near), gone

    def observe(self, view: SceneView, now: Optional[float] = None) -> list[Posting]:
        """Compare this view with the last one and say who to wake. The first view only sets the baseline."""
        now = self._clock() if now is None else now
        prev, self._prev = self._prev, view
        hostile, hostile_near, gone = self._hold(view, now)
        (prev_hostile, prev_near), self._eff = self._eff, (hostile, hostile_near)
        if prev is None:
            return []
        out: list[Posting] = []
        first_list = prev.list_version == 0 and view.list_version > 0  # this list shows what was already there

        # -- the player changes cell: who is where is known only from the next list -------------------------------
        if prev.location != view.location and prev.location not in _UNKNOWN_PLACE and view.location not in _UNKNOWN_PLACE:
            if self._move is None:
                self._move = _Move(origin=prev.location, destination=view.location, version=prev.list_version,
                                   near_before=prev.near, at=now)
            else:  # moved again before the list caught up: one move, from where it started to where it is now
                self._move.destination = view.location
        move_resolved = False
        if self._move is not None:
            mv = self._move
            resolved = view.list_version > mv.version
            if resolved or now - mv.at >= MOVE_RESOLVE_SECONDS:
                self._move = None
                self._settled_until = now + SETTLE_SECONDS
                move_resolved = True
                if resolved:
                    here = view.near & view.registered
                    for npc in sorted(here):
                        out.append(Posting(npc, "player_entered", mv.destination,
                                           f"The player has come into {mv.destination}."))
                    for npc in sorted((mv.near_before & view.registered) - here):
                        out.append(Posting(npc, "player_left", mv.origin, f"The player has left {mv.origin}."))
        moving = self._move is not None or move_resolved or now < self._settled_until

        if first_list:
            return out  # a baseline for everything the list says

        # -- combat starts or stops ---------------------------------------------------------------------------------
        if not prev.in_combat and view.in_combat:
            who = (view.near | view.in_combat) & view.registered
            text = f"Fighting has broken out: {', '.join(sorted(view.in_combat))}."
            out.extend(Posting(npc, "combat_started", "combat", text) for npc in sorted(who))
        elif prev.in_combat and not view.in_combat:
            who = (prev.near | view.near) & view.registered
            out.extend(Posting(npc, "combat_ended", "combat", "The fighting has stopped.") for npc in sorted(who))

        # -- dangerous beings (the held lists: a name that flickers off the list is the same creature) ------------------
        earshot = view.near & view.registered
        for name, count in sorted(hostile.items()):
            before = prev_hostile.get(name, 0)
            close = name in hostile_near
            if before == 0:
                text = (f"A hostile {name} is in range, not known to be attacking." if close
                        else f"A hostile {name} is far away.")
                out.extend(Posting(npc, "hostile_seen", name, text) for npc in sorted(earshot))
            elif count > before and view.in_combat:   # more of them matters once there is a fight; before that it is the list changing
                out.extend(Posting(npc, "hostile_seen", name, f"There are now {count} hostile {name}s in range.")
                           for npc in sorted(earshot))
            elif close and name not in prev_near:
                out.extend(Posting(npc, "hostile_near", name, f"The hostile {name} is now in range.")
                           for npc in sorted(earshot))
        for name in gone:
            out.append(Posting("", "hostile_gone", name, f"The hostile {name} is gone.",
                               resolves=("hostile_seen", "hostile_near")))

        # -- NPCs come and go (not while the player's own move is still working through the list) ----------------------
        if not moving:
            # Both sides use who is registered NOW: an NPC that registers while already listed did not arrive.
            now_near, was_near = view.near & view.registered, prev.near & view.registered
            for npc in sorted(now_near - was_near):
                out.append(Posting(npc, "self_arrived", npc, "You have come within the player's range."))
                if self._is_named(npc):
                    out.extend(Posting(other, "arrived", npc, f"{npc} has come near.")
                               for other in sorted(now_near - {npc}))
            for npc in sorted(was_near - now_near):
                out.append(Posting(npc, "self_left", npc, "You have moved out of the player's range."))
                if self._is_named(npc):
                    out.extend(Posting(other, "left", npc, f"{npc} has gone out of earshot.")
                               for other in sorted(now_near - {npc}))
        return out


def speech_wakes(events: Collection[Any], present: Collection[str],
                 is_non_agent: Callable[[object], bool] = lambda name: False) -> list[Posting]:
    """An NPC's line directed at another NPC wakes the one it was said to (the words are in the narrative cache)."""
    out: list[Posting] = []
    for event in events:
        if event.event_type not in ("_speech", "chat", "rechat") or not event.parsed_data:
            continue
        speaker = str(event.parsed_data.get("speaker") or "")
        listener = str(event.parsed_data.get("listener") or "")
        speech = str(event.parsed_data.get("speech") or "").strip()
        if (speech and speaker in present and listener in present and listener != speaker
                and not is_non_agent(listener)):
            out.append(Posting(listener, "spoken_to", speaker, f"{speaker} spoke to you."))
    return out


@dataclass(frozen=True)
class HeardLine:
    """An NPC line the game reported that was said to no NPC: whoever is near may hear it."""
    speaker: str
    text: str
    companions: tuple[str, ...]   # the NPCs the game listed near the speaker (the `_speech` event's `companions`)
    game_ts: float


def overheard_lines(events: Collection[Any], present: Collection[str],
                    is_non_agent: Callable[[object], bool] = lambda name: False) -> list[HeardLine]:
    """The game's own NPC dialogue (`_speech`) that is aimed at no NPC (Ken, 2026-12-19: spontaneous speech is heard).

    A line said to an NPC wakes that NPC (`speech_wakes`); its other hearers are not woken. A line said to nobody, or to the
    player, is for the room: the caller finds who is near and wakes them. A player's own line is not one (its speaker is not an NPC).
    """
    out: list[HeardLine] = []
    for event in events:
        if event.event_type != "_speech" or not event.parsed_data:
            continue
        pd = event.parsed_data
        speaker = str(pd.get("speaker") or "")
        listener = str(pd.get("listener") or "")
        text = str(pd.get("speech") or "").strip()
        if not text or speaker not in present:
            continue
        if listener and listener != speaker and listener in present and not is_non_agent(listener):
            continue  # said to an NPC: it is the one woken
        companions = tuple(str(c) for c in (pd.get("companions") or []) if c and not is_non_agent(c))
        out.append(HeardLine(speaker, text, companions, float(getattr(event, "game_ts", 0.0) or 0.0)))
    return out


# Words that may come before a name said as a vocative ("Hey, Mikael, ...").
_VOCATIVE_LEAD = r"(?:(?:hey|well|now|ah|oh|and|so|aye|come|look)[ ,]+)?"


def addressed_npcs(utterance: str, talk_targets: Collection[str], speaker: str, candidates: Collection[str]) -> list[str]:
    """The NPCs a line is aimed at BY NAME (Ken, 2026-12-19): the ones it is said to, not merely about.

    An NPC is addressed when the speaker chose `Talk` with it as the target, or when its name (full, or its first name)
    stands as a vocative: at the start ("Mikael, play us something") or at the very end ("Play something, Mikael.").
    A name inside a sentence ("Lydia's sword is sharp") is not an address. The speaker is never its own listener.
    """
    text = (utterance or "").strip()
    if not text:
        return []
    targets = {t.strip().lower() for t in talk_targets if t and t.strip()}
    out: list[str] = []
    for name in candidates:
        if name == speaker or name in out:
            continue
        forms = {name, name.split()[0]} if name.split() else {name}
        if any(form.lower() in targets for form in forms):
            out.append(name)
            continue
        for form in forms:
            f = re.escape(form)
            if (re.match(rf"{_VOCATIVE_LEAD}{f}\b\s*[,!?:;\u2014-]", text, re.IGNORECASE)
                    or re.search(rf",\s*{f}\s*[.!?]*\s*$", text, re.IGNORECASE)):
                out.append(name)
                break
    return out


class WakeBoard:
    """The reasons each NPC has pending, oldest first."""

    def __init__(self, coalesce_seconds: float = COALESCE_SECONDS, max_pending: int = MAX_PENDING,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._coalesce = coalesce_seconds
        self._max = max_pending
        self._clock = clock
        self._pending: dict[str, list[Wake]] = {}
        self._next_id = 1

    def post(self, agent_id: str, kind: str, subject: str, text: str, silent: bool = False) -> Wake:
        """Add a reason, or fold it into the same reason posted moments ago (then it counts, and shows the newest text)."""
        now = self._clock()
        items = self._pending.setdefault(agent_id, [])
        for wake in reversed(items):
            if wake.kind == kind and wake.subject == subject and now - wake.at <= self._coalesce:
                wake.at, wake.count = now, wake.count + 1
                wake.text = text or wake.text
                return wake
        wake = Wake(id=self._next_id, kind=kind, subject=subject, text=text, at=now, silent=silent)
        self._next_id += 1
        items.append(wake)
        if len(items) > self._max:
            dropped = items.pop(0)
            logger.debug("Wake for %s over its cap: dropped the oldest (%s %s)", agent_id, dropped.kind, dropped.subject)
        return wake

    def resolve_all(self, kind: str, subject: str, text: str, resolves: Collection[str]) -> list[str]:
        """Post `kind` to every NPC that still holds a pending reason of one of the `resolves` kinds about `subject`.

        A resolution is not a wake on its own: an NPC that was never told about the bear is not told it left.
        """
        holders = [agent for agent, items in self._pending.items()
                   if any(w.kind in resolves and w.subject == subject for w in items)]
        for agent in holders:
            self.post(agent, kind, subject, text)
        return holders

    def has(self, agent_id: str) -> bool:
        return bool(self._pending.get(agent_id))

    def has_news(self, agent_id: str) -> bool:
        """True when something pending would be SHOWN to the NPC. A silent reason (the player spoke) makes an NPC eligible
        for a player's round but is no reason to start one of its own."""
        return any(not w.silent and w.text for w in self._pending.get(agent_id, []))

    def pending(self, agent_id: str) -> list[Wake]:
        return list(self._pending.get(agent_id, []))

    def view(self, agent_id: str) -> tuple[list[dict[str, Any]], list[int]]:
        """(what to show the NPC, the ids of everything pending for it).

        Silent reasons are in the ids (they are cleared when the NPC fires) but not in what is shown.
        """
        now = self._clock()
        items = self._pending.get(agent_id, [])
        shown = [{"what": w.text + (f" (x{w.count})" if w.count > 1 else ""), "seconds_ago": int(max(0.0, now - w.at))}
                 for w in items if not w.silent and w.text]
        return shown, [w.id for w in items]

    def clear(self, agent_id: str, ids: Collection[int]) -> None:
        """Drop the reasons that were shown (and so answered); ones posted since stay."""
        done = set(ids)
        if agent_id in self._pending:
            self._pending[agent_id] = [w for w in self._pending[agent_id] if w.id not in done]
            if not self._pending[agent_id]:
                del self._pending[agent_id]

    def reset(self) -> None:
        self._pending.clear()


class PresenceBoard:
    """Whether each NPC knows the player is GONE (Ken, 2026-12-20): a standing state, not an event.

    A wake is shown once and cleared; the player staying away is not. So the NPC that was told "the player has left X" (a `player_left`
    wake) holds that until the player comes back into its cell (`player_entered`), speaks within its hearing, or the session resets.
    Per NPC, because one that follows the player never lost him. Prompts show it as one sentence (progeny/src/closing_line.py) in the
    fresh layer and the closing line: measured, a bare flag did nothing and the sentence in both places did most.
    """

    def __init__(self) -> None:
        self._gone: dict[str, str] = {}

    def left(self, agent_id: str, place: str = "") -> None:
        self._gone[agent_id] = place or ""

    def returned(self, agent_id: str) -> None:
        self._gone.pop(agent_id, None)

    def gone_from(self, agent_id: str) -> Optional[str]:
        """None when the player is here (or not known to be gone); else the place he left ("" when it is not known)."""
        return self._gone.get(agent_id)

    def reset(self) -> None:
        self._gone.clear()
