"""
Affordances — what a particular NPC can do beyond the shared action vocabulary.

An affordance is a capability that follows from who the NPC is, offered to that
NPC's own mind and nobody else's. The shared prompt never instructs every NPC to
perform music; an NPC whose identity says "Bard" simply finds PlaySong among the
things it can do, the way a person knows what their trade lets them do. Nothing
is forced: the LLM may ignore an affordance, and an NPC without the identity
never sees it.

Signals are read from the identity kernel (seeded profile): `occupation` and
`tags` only. The free-text bio is deliberately not searched — a farmer's
backstory can mention a bard without making the farmer one.

Switch: MMK_AFFORDANCES is a comma-separated list of enabled affordance names
(default "perform"). Set it to an empty string to disable them all.

Currently offered:
  perform — PlaySong / StopSong, backed by the vanilla BardSongsScript on the
            game side (see shared/constants.py for the wire format).
"""
from __future__ import annotations

import os
import re
from typing import Any, Optional

from progeny.src.identity_kernel import IdentityKernel

# Songs the vanilla bard system can sing by title. The game side maps a title to
# its song id and falls back to a random song if the title isn't playable for
# that bard (e.g. "Tale of the Tongues" before the main quest has progressed, or
# a voice type that can't sing it).
PERFORM_SONGS: tuple[str, ...] = (
    "Ragnar the Red",
    "The Age of Oppression",
    "The Dragonborn Comes",
    "Tale of the Tongues",
)
# Instrument names accepted by BardSongsScript.PlaySong; "Any" lets the game choose.
PERFORM_INSTRUMENTS: tuple[str, ...] = ("Lute", "Flute", "Drum")

# Whole-word match on the occupation / tags, e.g. "Bard", "Student Bard",
# "Lumberjack and Bard", "Musician/Bard".
_PERFORMER_RE = re.compile(r"\b(bard|musician|minstrel)\b", re.IGNORECASE)

DEFAULT_ENABLED = "perform"


def enabled_affordances() -> frozenset[str]:
    """Names of the affordances switched on via MMK_AFFORDANCES."""
    raw = os.environ.get("MMK_AFFORDANCES", DEFAULT_ENABLED)
    return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())


def _can_perform(kernel: IdentityKernel) -> bool:
    """True when the NPC's occupation or tags identify a performer."""
    signals = [kernel.occupation(), *kernel.tags]
    return any(_PERFORMER_RE.search(str(s)) for s in signals if s)


def perform_affordance() -> dict[str, Any]:
    """The `perform` affordance block shown to a performer's own mind."""
    return {
        "play": "PlaySong",
        "stop": "StopSong",
        "songs": list(PERFORM_SONGS),
        "instruments": list(PERFORM_INSTRUMENTS) + ["Any"],
    }


def for_agent(kernel: Optional[IdentityKernel]) -> Optional[dict[str, Any]]:
    """Affordances for one NPC, or None when it has none (the common case).

    Kernel-less NPCs (modded/unseeded, or profile not loaded yet) get none:
    with no identity there is nothing to infer a capability from.
    """
    if kernel is None:
        return None
    enabled = enabled_affordances()
    result: dict[str, Any] = {}
    if "perform" in enabled and _can_perform(kernel):
        result["perform"] = perform_affordance()
    return result or None
