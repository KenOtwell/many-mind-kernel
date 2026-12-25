"""Idle rounds: what NPCs do when something happened and nobody spoke (Ken, 2026-12-19; wake-event build order, step 5).

A WAKE makes an NPC eligible (progeny/src/wakes.py). A player's line fires the eligible NPCs in a player round. Without
one, the idle worker (progeny/api/routes.py) does the same on its own: after a short pause, up to ROUND_SIZE of the NPCs
holding news fire one after another, the highest priority first, as `unsolicited` frames. The prompt is the measured idle
framing (silence is the default, one short sentence), and the NPCs hear each other as the round goes (`just_said`).

What is gated, and what is not (Ken's rules):
  - SPEECH is blocked only when nobody is listening: neither the player nor another NPC. NPCs talking to each other must
    work. Actions, dial changes and goals are never gated.
  - The round starts only when Falcon reports the floor free (`SpeechFloor.can_speak`); if it is not, the round still runs
    and its NPCs may act, but what they would say is dropped.
  - The player speaking aborts an idle round at once (it is the round in flight like any other).

Two things start a round besides news (Ken, 2026-12-19):
  - ANSWERS. An NPC addressed by name by another NPC (a `spoken_to` wake, progeny/src/wakes.py) is owed a turn: it joins the
    next idle round whatever the round size and its own cooldown, fires first, and the round follows after a short beat
    (ANSWER_PAUSE_SECONDS) instead of the full cooldown, so an exchange reads as a conversation.
  - THE HEARTBEAT. When no NPC has spoken for HEARTBEAT_SECONDS (a line in a player's round, an idle round or the game's own
    dialogue all count), one idle turn goes to the NPC the round policy ranks highest, with no news at all: silence is the
    default, so most of these end in a glance or nothing. At most one heartbeat per HEARTBEAT_SECONDS, spoken or not.

What damps it (so a room does not talk forever): a pause before a round (the reasons of one event arrive together), a
cooldown per NPC and per round, the one-sentence cut, and silence as the default. CHAIN_MAX, when set above 0, also caps how
long NPCs may keep answering one another with no player line and no new event in between; by default it is off, because every
NPC addressed by another gets its answer turn.

Every number is an estimate to tune against the real game; the environment variables exist for that. Nothing here has run
against the game.
"""
from __future__ import annotations

import os
from typing import Callable, Collection, Optional


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, str(default)))
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, str(default)))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


# Master switch. Off: wakes still make NPCs eligible for a player's round, and nothing fires without one.
ENABLED = _env_bool("MMK_IDLE_ENABLED", True)
# Seconds to wait after the first news before a round starts, so the reasons of one event are gathered.
PAUSE_SECONDS = _env_float("MMK_IDLE_PAUSE_SECONDS", 3.0)
# Seconds between one idle round's end and the next one's start.
COOLDOWN_SECONDS = _env_float("MMK_IDLE_COOLDOWN_SECONDS", 10.0)
# An NPC that fired (in any round) this recently is not eligible for an idle one; its news waits.
NPC_COOLDOWN_SECONDS = _env_float("MMK_IDLE_NPC_COOLDOWN_SECONDS", 10.0)
# Seconds of NPC silence (nobody has spoken) before one idle turn goes to the highest-ranked NPC, with no news. 0 = no heartbeat.
HEARTBEAT_SECONDS = _env_float("MMK_IDLE_HEARTBEAT_SECONDS", 60.0)
# The beat before an addressed NPC's answer turn (in place of the cooldown between rounds).
ANSWER_PAUSE_SECONDS = _env_float("MMK_IDLE_ANSWER_PAUSE_SECONDS", 2.0)
# How many times idle NPCs may hand a line to a named listener in a row, with no player line and no new event between.
# 0 (the default) = no cap: every NPC addressed by another gets its answer turn.
CHAIN_MAX = _env_int("MMK_IDLE_CHAIN_MAX", 0)
# Two NPCs this close (game units, from the scene poll) can hear each other. About 8.6 m; an estimate.
EARSHOT_UNITS = _env_float("MMK_IDLE_EARSHOT_UNITS", 600.0)
# An NPC speaks aloud unprompted, or as a bystander to the player's line, only when the scene poll puts it within this many game units
# of the player; farther away its words are dropped (it may still act) and it is not picked for a player's round or the heartbeat.
# Ken, 2026-12-25: NPCs the player could not see were talking (on 12-25, 19 of 22 unprompted lines came from beyond 3 m, median 19 m).
# 210 units is about 3 m at 1.43 cm per unit (unverified). 0 = no limit. Without a scene poll nothing changes.
SPEAK_RANGE_UNITS = _env_float("MMK_SPEAK_RANGE_UNITS", 210.0)
# A spontaneous line (said to no NPC by name) is HEARD by the NPCs near its speaker: each is woken with the line, remembers it and
# has it in its dialogue history (Ken, 2026-12-19). Off: only the speaker keeps it, as before.
OVERHEAR = _env_bool("MMK_IDLE_OVERHEAR", True)


def has_listener(agent_id: str, active: Collection[str], far_away: Callable[[str], Optional[bool]],
                 distance_between: Callable[[str, str], Optional[float]], earshot_units: float = EARSHOT_UNITS) -> bool:
    """Is anyone in earshot of this NPC: the player, or another NPC?

    The player is, unless the game says the NPC is far away (or does not list it). While the game has never listed anyone
    (`far_away` gives None) that is not known, and not knowing is not a reason to silence the NPC. Another NPC is when the
    scene poll puts it within `earshot_units`; with no poll for the pair that is unknown and counts as no [inferred: nothing
    in the game data says how far NPCs hear one another].
    """
    if far_away(agent_id) is not True:
        return True
    for other in active:
        if other == agent_id:
            continue
        distance = distance_between(agent_id, other)
        if distance is not None and distance <= earshot_units:
            return True
    return False


def hearers_of(speaker: str, active: Collection[str], far_away: Callable[[str], Optional[bool]],
               distance_between: Callable[[str, str], Optional[float]], earshot_units: float = EARSHOT_UNITS) -> list[str]:
    """The NPCs near enough to hear a line `speaker` said to nobody in particular, in the order of `active`.

    Two ways to be near [inferred: nothing in the game data says how far an NPC's voice carries]: the game lists both as in
    range of the player and not far away (`far_away` is not True for either; before the game has sent any list that is not
    known, and not knowing is not a reason to leave an NPC out), or the scene poll puts them within `earshot_units`.
    The speaker is never its own hearer. The caller leaves out whoever is absent.
    """
    speaker_far = far_away(speaker)
    out = []
    for other in active:
        if other == speaker:
            continue
        if speaker_far is not True and far_away(other) is not True:
            out.append(other)
            continue
        distance = distance_between(speaker, other)
        if distance is not None and distance <= earshot_units:
            out.append(other)
    return out
