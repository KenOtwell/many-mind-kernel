"""
Affordances — the commands an NPC may use, as a whitelist.

An NPC can always speak. Everything else it does is an *affordance*: a command that is
(1) in the catalog below, and (2) legal for this NPC right now. Legality is a property test,
not a per-NPC list: every NPC has a small mask of properties (is a bard, is armed, ...) and
every catalog entry says which properties it requires and which it forbids:

    legal  =  (npc & requires) == requires  and  (npc & forbids) == 0

The legal commands are shown to that NPC's own mind in its agent block, and the response
expander drops (and logs) any command the NPC was not offered. Nothing is forced: the LLM may
ignore an affordance, and a command that is not in the NPC's list does not happen.

Properties are read from what Progeny actually knows. Today that is the identity kernel
(seeded profile: `occupation` and `tags` only; the free-text bio is deliberately not searched,
a farmer's backstory can mention a bard without making the farmer one) and the NPC's latest
`addnpc` registration (equipment slots). A property whose data is not available stays clear,
so the commands that need it are simply not offered (fail closed).

Switch: MMK_AFFORDANCES is a comma-separated list of the optional families to enable
(default "perform,arms"). The "base" family is always on. An empty value turns off every
optional family.

Families:
  base     Talk, LookAt, EndConversation, Relax, WaitHere, Follow, FreeRoam (every NPC), and
           SetCurrentTask (Progeny's own bookkeeping: it becomes the NPC's active task).
  perform  PlaySong / StopSong for performers, backed by the vanilla BardSongsScript on the
           game side (see shared/constants.py for the wire format).
  arms     Attack, AttackHunt, SheatheWeapon for NPCs carrying a weapon.
"""
from __future__ import annotations

import enum
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from progeny.src.identity_kernel import IdentityKernel


class Prop(enum.IntFlag):
    """NPC properties that affordances are tested against (a bit each)."""
    NONE = 0
    BARD = enum.auto()       # occupation or tags identify a performer
    ARMED = enum.auto()      # a weapon in a hand slot (from the addnpc equipment)
    IN_COMBAT = enum.auto()  # not reported to Progeny yet: never set
    IN_SCENE = enum.auto()   # in a scripted scene; not reported to Progeny yet: never set


@dataclass(frozen=True)
class Affordance:
    """One catalog entry: a command and the property test that makes it legal."""
    command: str
    requires: Prop = Prop.NONE
    forbids: Prop = Prop.NONE
    family: str = "base"

    def legal_for(self, props: Prop) -> bool:
        return (props & self.requires) == self.requires and not (props & self.forbids)


# Catalog order is the order the commands are shown in (kept stable for prefix caching).
CATALOG: tuple[Affordance, ...] = (
    Affordance("Talk"),
    Affordance("LookAt"),
    Affordance("EndConversation"),
    Affordance("Relax"),
    Affordance("WaitHere"),
    Affordance("Follow"),
    Affordance("FreeRoam"),
    Affordance("SetCurrentTask"),
    Affordance("PlaySong", requires=Prop.BARD, forbids=Prop.IN_COMBAT | Prop.IN_SCENE, family="perform"),
    Affordance("StopSong", requires=Prop.BARD, family="perform"),
    Affordance("Attack", requires=Prop.ARMED, family="arms"),
    Affordance("AttackHunt", requires=Prop.ARMED, family="arms"),
    Affordance("SheatheWeapon", requires=Prop.ARMED, family="arms"),
)

BASE_FAMILY = "base"
DEFAULT_ENABLED = "perform,arms"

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

# Whole-word weapon names in a hand slot. The equipment slots carry item names only (no type), so
# this is a name heuristic: unusual weapon names are missed and the NPC then counts as unarmed.
_WEAPON_RE = re.compile(
    r"\b(sword|blade|dagger|knife|axe|battleaxe|waraxe|mace|hammer|warhammer|club|bow|crossbow|"
    r"staff|katana|scimitar|cutlass|rapier|halberd|spear|pike|claymore|greatsword|sabre|saber|cleaver)\b",
    re.IGNORECASE)
_HAND_SLOTS = ("right_hand", "left_hand")


def enabled_affordances() -> frozenset[str]:
    """Names of the optional families switched on via MMK_AFFORDANCES."""
    raw = os.environ.get("MMK_AFFORDANCES", DEFAULT_ENABLED)
    return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())


def _can_perform(kernel: IdentityKernel) -> bool:
    """True when the NPC's occupation or tags identify a performer."""
    signals = [kernel.occupation(), *kernel.tags]
    return any(_PERFORMER_RE.search(str(s)) for s in signals if s)


def _is_armed(registration: Optional[Mapping[str, Any]]) -> bool:
    """True when a hand slot of the NPC's `addnpc` registration holds something named like a weapon."""
    equipment = (registration or {}).get("equipment") or {}
    return any(_WEAPON_RE.search(str(equipment.get(slot) or "")) for slot in _HAND_SLOTS)


def properties(kernel: Optional[IdentityKernel], registration: Optional[Mapping[str, Any]] = None) -> Prop:
    """The property mask of one NPC, from its identity kernel and latest `addnpc` registration.

    Kernel-less NPCs (modded/unseeded, or profile not loaded yet) have no identity properties;
    registration-less NPCs have no equipment properties. Both still get the base commands.
    """
    props = Prop.NONE
    if kernel is not None and _can_perform(kernel):
        props |= Prop.BARD
    if _is_armed(registration):
        props |= Prop.ARMED
    return props


def offered_commands(props: Prop, enabled: Optional[Iterable[str]] = None,
                     catalog: Iterable[Affordance] = CATALOG) -> tuple[str, ...]:
    """Commands legal for an NPC with these properties, in catalog order.

    `enabled` defaults to the families switched on by MMK_AFFORDANCES; the base family is always on.
    """
    families = enabled_affordances() if enabled is None else frozenset(enabled)
    return tuple(
        a.command for a in catalog
        if (a.family == BASE_FAMILY or a.family in families) and a.legal_for(props)
    )


def perform_affordance() -> dict[str, Any]:
    """The `perform` detail block (songs and instruments) shown to a performer's own mind."""
    return {
        "play": "PlaySong",
        "stop": "StopSong",
        "songs": list(PERFORM_SONGS),
        "instruments": list(PERFORM_INSTRUMENTS) + ["Any"],
    }


def for_agent(kernel: Optional[IdentityKernel],
              registration: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """The affordances block for one NPC: its legal `commands`, plus `perform` detail for a performer."""
    commands = offered_commands(properties(kernel, registration))
    block: dict[str, Any] = {"commands": list(commands)}
    if "PlaySong" in commands:
        block["perform"] = perform_affordance()
    return block


def allowed_commands(kernel: Optional[IdentityKernel],
                     registration: Optional[Mapping[str, Any]] = None) -> frozenset[str]:
    """The commands the expander lets this NPC through with: exactly the ones in its block.

    Every tier may act. A Tier 2 or 3 NPC mostly nudges dials, but it can be on a task Ken gave it
    (an ad hoc quest), and then it needs its affordances like anyone else.
    """
    return frozenset(for_agent(kernel, registration)["commands"])
