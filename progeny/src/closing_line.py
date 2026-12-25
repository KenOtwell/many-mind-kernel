"""The closing line of an idle turn (Ken, 2026-12-20; measured in the Living Doc entries "trigger order" and "continuity").

The last instruction of the last message used to be generic. An NPC answers what the end of the prompt tells it is happening NOW,
so an idle turn's closing line says so, and what it ends on pulls the reply:

  * the wakes, RANKED so the most pressing comes first ("most pressing: ... Also: ..."): with five at once the reply addresses about
    one item, and ranking decided which (danger addressed 14 of 32 replies unranked-in-block, 30 ranked in the tail);
  * "nothing has just happened" when there is none (silence is the default: an NPC with no news spoke 29 of 110 times before, 15 after);
  * the PRESENCE sentence while the player is gone, in the line as well as in the fresh layer (acts at the player 9 of 64, then 1);
  * a DIGEST on a turn with no news: the NPC's task and its last line and when (a greeting repeated 16 of 16 times, then 1 of 16;
    a task carried on 12 of 16 against 9, and the NPC turned to the player 0 times against 4);
  * on a DANGER wake, who is nearby ("Deem-Ja is nearby."), last, so an NPC that would face it alone can call on them (Ken,
    2026-12-23: Bryst charged a bear by himself; nothing in his prompt named anyone near). An invitation, never an order. And the
    NPC's own health, when the game has just reported it.

What it must NOT do: it pulls so hard that a promise in the history is lost when the player walks back in (honoured 8 of 16 without
a line, 0 to 5 with one). So a turn on which the player has just come back gets no line (`AgentNote.player_returned`). Player turns
get none either: `player_input` is already last and the line only traded answering the player for the news (30 -> 23 of 32).

Pure: no I/O. progeny/api/routes.py makes the notes from live state; progeny/src/prompt_formatter.py puts the line in the tail.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

_FALSE = ("", "0", "false", "no", "off")
# Off: idle turns end with the generic instruction, as before.
ENABLED = os.environ.get("MMK_IDLE_CLOSING_LINE", "1").strip().lower() not in _FALSE

# What the digest shows of the NPC's last line (it is a reminder, not a transcript).
LAST_LINE_CHARS = 160

# Most pressing first. Danger, then a line aimed at someone, then chatter heard, then arrivals, then the player leaving.
_RANK = {
    "combat_started": 0, "combat_ended": 0, "hostile_seen": 0, "hostile_near": 0, "hostile_gone": 0,
    "hostile_attacking": 0, "hostile_closing": 0,
    "spoken_to": 1, "errand_target_near": 1, "heard": 2,
    "arrived": 3, "left": 3, "self_arrived": 3, "self_left": 3, "player_entered": 3,
    "player_left": 4,
}
_UNRANKED = 5
# The wakes that say something dangerous is going on: the line then names who is nearby. (`hostile_gone` and `combat_ended` are not.)
_DANGER = frozenset({"combat_started", "hostile_seen", "hostile_near", "hostile_attacking", "hostile_closing"})
DANGER_KINDS = _DANGER     # public: what is worth an NPC's turn even when the player cannot hear it (progeny/api/routes.py)


@dataclass
class AgentNote:
    """What one NPC's closing line is made from."""
    agent_id: str
    wakes: list[tuple[str, str]] = field(default_factory=list)   # (kind, text) as shown to it, oldest first
    task: str = ""                                               # its active task
    last_line: str = ""                                          # the last thing it said (its own history)
    last_age: float | None = None                                # seconds since it last fired, None = unknown
    player_name: str = ""
    gone_from: str | None = None                                 # None: the player is here (or not known to be gone); "" gone, place unknown
    nearby_allies: list[str] = field(default_factory=list)       # the other agents in range and not far away
    health: float | None = None                                  # its own health (0 to 1) when the game reported it a moment ago

    @property
    def in_danger(self) -> bool:
        return any(kind in _DANGER for kind, _ in self.wakes)

    @property
    def player_returned(self) -> bool:
        """The player has just come back: leave the NPC's own memory of him to the history (promises)."""
        return any(kind == "player_entered" for kind, _ in self.wakes)


def presence_sentence(player_name: str, place: str | None) -> str:
    """The standing statement while the player is gone. Measured wording (presence-1 to 3); a bare flag did nothing."""
    who = player_name or "The player"
    where = f"has left {place}" if place else "is not here"
    return f"Not present: {who} {where} and cannot see or hear you."


def nearby_sentence(names: list[str]) -> str:
    """"Deem-Ja is nearby." / "Deem-Ja and Bryst are nearby." / "A, B and C are nearby."; "" for nobody."""
    if not names:
        return ""
    if len(names) == 1:
        return f"{names[0]} is nearby."
    return f"{', '.join(names[:-1])} and {names[-1]} are nearby."


def health_sentence(fraction: float) -> str:
    return f"Your health is {round(max(0.0, min(1.0, fraction)) * 100)}%."


def age_phrase(seconds: float | None) -> str:
    if seconds is None:
        return ""
    seconds = max(0, int(seconds))
    if seconds < 90:
        return f"{seconds} seconds"
    minutes = round(seconds / 60)
    return f"{minutes} minutes" if minutes < 90 else f"{round(minutes / 60)} hours"


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?", '"', ")")) else text + "."


def wake_clause(wakes: list[tuple[str, str]]) -> str:
    """The news, the most pressing first; the order within a rank is kept (oldest first)."""
    if not wakes:
        return "nothing has just happened."
    ranked = sorted(wakes, key=lambda w: _RANK.get(w[0], _UNRANKED))   # sorted is stable
    texts = [_sentence(text) for _, text in ranked]
    if len(texts) == 1:
        return texts[0]
    return f"most pressing: {texts[0]} Also: {' '.join(texts[1:])}"


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= LAST_LINE_CHARS else text[: LAST_LINE_CHARS - 1].rstrip() + "\u2026"


def digest(note: AgentNote) -> str:
    """Where things stand for an NPC with no news: its task, and its last line with how long ago."""
    parts = [f"You are on a task: {_clip(note.task)}." if note.task.strip() else "You are not on a task."]
    if note.last_line.strip():
        age = age_phrase(note.last_age)
        parts.append(f'You last said{", " + age + " ago" if age else ""}: "{_clip(note.last_line)}"')
    return " ".join(parts)


def body(note: AgentNote) -> str:
    text = wake_clause(note.wakes)
    if note.gone_from is not None:
        text += " " + presence_sentence(note.player_name, note.gone_from)
    if not note.wakes:
        text += " " + digest(note)
    if note.health is not None:
        text += " " + health_sentence(note.health)
    if note.in_danger and note.nearby_allies:
        text += " " + nearby_sentence(note.nearby_allies)    # last: what ends the line pulls the reply
    return text


def closing_line(notes: list[AgentNote]) -> str:
    """The line for one call, or "" when there should be none (switched off, no notes, or the player just came back).

    One NPC per call is the usual case: "Right now: ...". A call for several NPCs (a batch of lower tiers) names each.
    """
    if not ENABLED:
        return ""
    notes = [n for n in notes if not n.player_returned]
    if not notes:
        return ""
    if len(notes) == 1:
        return f"Right now: {body(notes[0])}"
    return "Right now, " + " ".join(f"for {n.agent_id}: {body(n)}" for n in notes)
