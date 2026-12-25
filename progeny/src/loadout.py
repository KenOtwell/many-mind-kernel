"""What everyone has in hand and can cast: one frame per actor (Ken, 2026-12-25).

An NPC deciding between a bow and a spell should know what the others are fighting with, and what it has itself. This keeps, per actor
(the NPCs and the player), the MOST RECENTLY KNOWN loadout, built from three sources and kept when the actor goes far, unlisted or
out of the scene poll (the last known value stays, and is marked as such when it is shown):

  scene poll         `right_hand`, `left_hand` and `drawn` of each agent, every ~2 s (live); the nearest eight agents only
  `actor_data`       `equipment` (the worn and held items by slot: verified 2026-12-25 to be what is EQUIPPED: the player's right hand was a
                     Woodcutter's Axe while a Hunting Bow sat in the inventory), `spells` (the known list, most of it passive abilities:
                     `casting_type` 0 is constant effect, 1 fire and forget, 2 concentration; only 1 and 2 are castable, and of those
                     the mod's own powers and identifiers are dropped: see `is_real_spell`), `stats` and `inventory` (for arrows). Falcon sends each about once per actor, not on every change
  `addnpc`           the registration's equipment slots, once, when the NPC registers

Which wins for the hands: the newest, except that a lower source does not overwrite a higher one younger than FRESH_SECONDS (a live scene
reading is not undone by an older equipment report) and the registration is only ever the first guess. Nothing in the game says what an item
IS, so the style (melee, ranged, magic) is a guess from its NAME, as progeny/src/affordances.py already does for "armed"; an unusual name
is "other" and is shown as it is.

Pure apart from the clock: progeny/src/event_accumulator.py feeds it and reads `public()` (what the others see, in `nearby`), `own()`
(what the NPC sees of itself) and `player_gear()`. Information, never control: it says what is held, the NPC chooses.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from progeny.src.hostile_track import key_of

HANDS = ("right_hand", "left_hand")
WORN = ("helmet", "armor", "gloves", "boots", "cape", "amulet", "ring", "backpack")
# A lower source does not overwrite a higher one this young (seconds).
FRESH_SECONDS = 30.0
# A scene reading older than this is "last known", not live.
LIVE_SECONDS = 15.0
CASTABLE_TYPES = (1, 2)            # fire and forget, concentration (0 is a constant effect: an ability or a passive)
MAX_SPELLS_OTHERS = 3
MAX_SPELLS_OWN = 10
_PRIORITY = {"registration": 0, "equipment": 1, "scene": 2}

_BOW = re.compile(r"\b(bow|longbow|shortbow|warbow)\b", re.IGNORECASE)
_CROSSBOW = re.compile(r"\bcrossbow\b", re.IGNORECASE)
_STAFF = re.compile(r"\b(staff|wand)\b", re.IGNORECASE)
_SHIELD = re.compile(r"\b(shield|buckler)\b", re.IGNORECASE)
_MELEE = re.compile(
    r"\b(sword|blade|dagger|knife|axe|battleaxe|waraxe|mace|hammer|warhammer|club|cleaver|scimitar|katana|claymore|rapier|saber|sabre|"
    r"spear|pike|halberd|glaive|cudgel|flail|pickaxe|woodcutter'?s axe|greatsword|longsword|shortsword|broadsword|tanto|sickle|scythe)\b",
    re.IGNORECASE)
_AMMO = re.compile(r"\b(arrow|arrows|bolt|bolts)\b", re.IGNORECASE)
# Entries of the plugin's spell list that are not something to cast at a fight: mods' lesser powers and scripted effects. Seen 2026-12-25:
# the player's "Drop or Equip Left", "Swap Hands", "VRIK Calibration Power", "Wash and Rinse"; every NPC's "Bloodstains" and
# "RealNamesSPNordM" (all casting_type 1, so the type alone does not tell them from Flames). A GUESS from the names: no NPC in that
# session had a real combat spell, so the list below is what was seen, not what exists.
_NOT_A_SPELL = re.compile(
    r"ability|controller|tracker|vrik|calibration|gesture|swap hands|\bequip\b|drop or|wash and rinse|bloodstains|real ?names|\bmcm\b|"
    r"\bpower\b|\bdebug\b|\bcleanup\b|\bnarrator\b", re.IGNORECASE)


def is_real_spell(name: str) -> bool:
    """Is this entry of the spell list a spell worth naming: not a mod's power, and not a scripted identifier (CamelCase run, digits, underscore)."""
    text = (name or "").strip()
    if not text or re.search(r"[\d_]", text) or re.search(r"[a-z][A-Z]", text) or _NOT_A_SPELL.search(text):
        return False
    return True


def kind_of(item: str, spells: tuple[str, ...] | list[str] = ()) -> str:
    """bow, crossbow, staff, shield, melee, spell (a spell the actor knows is in the hand) or other; "" for an empty hand."""
    text = (item or "").strip()
    if not text:
        return ""
    if _CROSSBOW.search(text):
        return "crossbow"
    if _BOW.search(text):
        return "bow"
    if _STAFF.search(text):
        return "staff"
    if _SHIELD.search(text):
        return "shield"
    if _MELEE.search(text):
        return "melee"
    if text.casefold() in {s.casefold() for s in spells}:
        return "spell"
    return "other"


def style_of(right: str, left: str, spells: tuple[str, ...] | list[str] = ()) -> str:
    """How the actor fights, from what is in its hands: ranged, magic, melee, or "" when the hands say nothing (or are empty)."""
    kinds = [kind_of(right, spells), kind_of(left, spells)]
    if "bow" in kinds or "crossbow" in kinds:
        return "ranged"
    if "staff" in kinds or "spell" in kinds:
        return "magic"
    if "melee" in kinds:
        return "melee"
    return ""


@dataclass
class Gear:
    name: str
    is_player: bool = False
    hands: dict[str, str] = field(default_factory=dict)         # right_hand / left_hand -> item name ("" empty)
    hands_source: str = ""
    hands_at: float = 0.0
    drawn: Optional[bool] = None
    worn: dict[str, str] = field(default_factory=dict)           # slot -> item name, non-empty only
    spells: list[str] = field(default_factory=list)              # CASTABLE spells (see CASTABLE_TYPES)
    magicka: Optional[float] = None                              # fractions of the maximum, 0 to 1
    stamina: Optional[float] = None
    ammo: Optional[int] = None                                   # arrows and bolts carried, when the inventory is known

    @property
    def right(self) -> str:
        return self.hands.get("right_hand", "")

    @property
    def left(self) -> str:
        return self.hands.get("left_hand", "")


def _item_name(entry: Any) -> str:
    """An item in the plugin's JSON is {"baseid", "name"}; the registration's is a plain name."""
    if isinstance(entry, dict):
        return str(entry.get("name") or "").strip()
    return str(entry or "").strip()


def _fraction(value: Any, maximum: Any) -> Optional[float]:
    try:
        v, m = float(value), float(maximum)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, v / m)) if m > 0 else None


def _percent(fraction: Optional[float]) -> Optional[str]:
    return None if fraction is None else f"{round(fraction * 100)}%"


class LoadoutBoard:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._gear: dict[str, Gear] = {}        # key_of(name) -> Gear

    def reset(self) -> None:
        self._gear.clear()

    def _frame(self, name: str, is_player: bool = False) -> Gear:
        gear = self._gear.setdefault(key_of(name), Gear(name=name, is_player=is_player))
        if is_player:
            gear.is_player = True
        return gear

    def get(self, name: str) -> Optional[Gear]:
        return self._gear.get(key_of(name))

    # -- feeding ------------------------------------------------------------------------------------------------------------

    def _set_hands(self, gear: Gear, source: str, hands: dict[str, str], drawn: Optional[bool]) -> None:
        now = self._clock()
        if gear.hands_source:
            lower = _PRIORITY[source] < _PRIORITY[gear.hands_source]
            if source == "registration" or (lower and now - gear.hands_at < FRESH_SECONDS):
                return
        gear.hands = {slot: hands.get(slot, "") for slot in HANDS}
        gear.hands_source, gear.hands_at = source, now
        if drawn is not None:
            gear.drawn = drawn

    def observe_registration(self, name: str, registration: dict) -> None:
        """The `addnpc` registration's equipment: item names by slot. The first guess only; never replaces anything."""
        equipment = (registration or {}).get("equipment") or {}
        gear = self._frame(name)
        self._set_hands(gear, "registration", {slot: _item_name(equipment.get(slot)) for slot in HANDS}, None)
        if not gear.worn:
            gear.worn = {slot: _item_name(equipment.get(slot)) for slot in WORN if _item_name(equipment.get(slot))}

    def observe_scene(self, scene: Any) -> None:
        """Each agent the poll lists: what is in its hands and whether the weapon is drawn (live)."""
        for npc in getattr(scene, "npcs", None) or []:
            self._set_hands(self._frame(npc.name), "scene", {"right_hand": npc.right_hand or "", "left_hand": npc.left_hand or ""},
                            bool(npc.drawn))

    def observe_actor_data(self, update: Any) -> None:
        """One `actor_data` report (shared/schemas.py ActorDataUpdate): equipment, spells, stats or inventory."""
        gear = self._frame(update.actor_name, is_player=(update.actor_type == "player"))
        data = update.data
        if update.kind == "equipment" and isinstance(data, dict):
            self._set_hands(gear, "equipment", {slot: _item_name(data.get(slot)) for slot in HANDS}, None)
            gear.worn = {slot: _item_name(data.get(slot)) for slot in WORN if _item_name(data.get(slot))}
        elif update.kind == "spells" and isinstance(data, list):
            gear.spells = [str(s.get("name")) for s in data
                           if isinstance(s, dict) and s.get("casting_type") in CASTABLE_TYPES and is_real_spell(str(s.get("name") or ""))]
        elif update.kind == "stats" and isinstance(data, dict):
            self.observe_stats(update.actor_name, data)
        elif update.kind == "inventory" and isinstance(data, list):
            gear.ammo = sum(int(i.get("count") or 0) for i in data if isinstance(i, dict) and _AMMO.search(str(i.get("name") or "")))

    def observe_stats(self, name: str, stats: dict) -> None:
        """Magicka and stamina as fractions of their maximum (from `stats` or an `updatestats` event)."""
        gear = self._frame(name)
        magicka = _fraction(stats.get("magicka"), stats.get("magicka_max"))
        stamina = _fraction(stats.get("stamina"), stats.get("stamina_max"))
        if magicka is not None:
            gear.magicka = magicka
        if stamina is not None:
            gear.stamina = stamina

    # -- reading ------------------------------------------------------------------------------------------------------------

    def _wields(self, gear: Gear) -> str:
        held = [item for item in (gear.right, gear.left) if item]
        return " and ".join(held)

    def public(self, name: str) -> dict:
        """What the others see of this actor: {"equipped", "style", "drawn", "casts", "last_known"}, only what is known ({} when nothing).

        `equipped` is what is in its hands (sheathed or not: `drawn` says whether the weapon is out); `last_known` is added when
        the scene poll is not reporting it now.
        """
        gear = self.get(name)
        if gear is None:
            return {}
        out: dict = {}
        wields = self._wields(gear)
        if wields:
            out["equipped"] = wields
            style = style_of(gear.right, gear.left, gear.spells)
            if style:
                out["style"] = style
        if gear.drawn and wields:
            out["drawn"] = True
        if gear.spells:
            out["casts"] = gear.spells[:MAX_SPELLS_OTHERS]
        if out and not (gear.hands_source == "scene" and self._clock() - gear.hands_at <= LIVE_SECONDS):
            out["last_known"] = True
        return out

    def own(self, name: str) -> dict:
        """What the NPC knows of itself: hands, drawn, worn, castable spells, magicka and stamina, arrows. {} when nothing is known."""
        gear = self.get(name)
        if gear is None:
            return {}
        out: dict = {}
        for slot in HANDS:
            if gear.hands.get(slot):
                out[slot] = gear.hands[slot]
        style = style_of(gear.right, gear.left, gear.spells)
        if style:
            out["style"] = style
        if gear.drawn is not None and out:
            out["weapon_drawn"] = gear.drawn
        if gear.worn:
            out["worn"] = list(gear.worn.values())
        if gear.spells:
            out["spells"] = gear.spells[:MAX_SPELLS_OWN]
        for key, value in (("magicka", gear.magicka), ("stamina", gear.stamina)):
            if value is not None:
                out[key] = _percent(value)
        if gear.ammo is not None and (gear.ammo > 0 or style == "ranged"):
            out["arrows_and_bolts"] = gear.ammo
        return out

    def player_gear(self, name: Optional[str]) -> dict:
        """What the player holds, for everyone (like `public`), under the player's own name; {} when not known."""
        return self.public(name) if name else {}
