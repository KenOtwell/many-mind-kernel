"""
Structural event data parsers for Falcon.

These parsers decode the `data` field of each SKSE event type into typed
Python dicts (matching the shared schema models). Mechanical, deterministic,
no semantic interpretation. Falcon decodes structure and ships; Progeny
interprets meaning.

Contract for every parser:
  - Accept the raw `data` string from the wire event.
  - Return a dict (serialisable as the corresponding schema model) or None.
  - Never raise. Log warnings on unexpected input; silently skip bad sub-fields.
  - Missing optional fields get their model defaults — never cause a crash.

Dispatcher:
  parse_typed_data(event_type, raw_data) → dict | None
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# _speech → SpeechData
# ---------------------------------------------------------------------------

def parse_speech(data: str) -> Optional[dict]:
    """_speech → SpeechData dict. JSON payload.

    `audios` is the Bethesda voice file path SKSE just read (or null for
    LLM / player input). We keep it as a typed field so downstream code
    can reference the audio target without re-parsing the JSON blob.
    """
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError as exc:
        logger.warning("_speech: JSON decode failed: %s", exc)
        return None
    if not isinstance(parsed, dict):
        logger.warning("_speech: data is not a JSON object")
        return None

    companions_raw = parsed.get("companions", [])
    companions = [str(c) for c in companions_raw] if isinstance(companions_raw, list) else []

    try:
        distance = float(parsed.get("distance", 0.0))
    except (TypeError, ValueError):
        distance = 0.0

    audios_raw = parsed.get("audios")
    audios = str(audios_raw) if audios_raw else None

    return {
        "listener": str(parsed.get("listener", "")),
        "speaker":  str(parsed.get("speaker",  "")),
        "speech":   str(parsed.get("speech",   "")),
        "location": str(parsed.get("location", "")),
        "companions": companions,
        "distance": distance,
        "audios":   audios,
    }


# ---------------------------------------------------------------------------
# infonpc / infonpc_close → who is around / who was in the conversation
# ---------------------------------------------------------------------------

# The DLL appends a parenthesised status to a name. Its string table has exactly these (AIAgent.dll):
# busy, dead, far away, hostile, in combat, LOOKING AT. Seen on the wire (2026-06-09 session):
# "far away" (Rabbit in 128 of 135 lists) and "hostile" (Bear in 118). The others are known from
# the string table only, and what "LOOKING AT" refers to is unverified. Only these are stripped,
# so a name that merely contains parentheses is left alone.
_ANNOTATION_RE = re.compile(
    r"\s*\((busy|dead|far away|hostile|in combat|looking at)\)\s*$", re.IGNORECASE)
_BEINGS_PREFIX_RE = re.compile(r"^\s*\(?\s*beings in range\s*:", re.IGNORECASE)


def _split_annotations(token: str) -> tuple[str, list[str]]:
    """'Bear (hostile)' -> ('Bear', ['hostile']); 'Bryst' -> ('Bryst', []). Lowercased, in wire order."""
    name = token.strip()
    notes: list[str] = []
    while True:
        m = _ANNOTATION_RE.search(name)
        if not m:
            break
        notes.append(m.group(1).lower())
        name = name[: m.start()].strip()
    notes.reverse()
    return name, notes


def parse_infonpc(data: str) -> Optional[dict]:
    """infonpc → {"beings": [{"name", "far_away"[, "status"]}, ...]}.

    Wire samples (2026-06-09 session):
        (beings in range:Bryst,Deem-Ja (far away),)
        (beings in range:Deem-Ja,Bear (hostile),Rabbit (far away),)
    The list ends with a trailing comma before the closing parenthesis. `status` lists any
    other annotation the DLL put on the name (hostile, in combat, busy, dead, looking at) and
    is present only when there is one. The game re-sends the list on a timer with its order
    shuffled, so the order carries no meaning. Returns None when the payload isn't in that shape.
    """
    m = _BEINGS_PREFIX_RE.match(data or "")
    if not m:
        return None
    body = data[m.end():].strip()
    if body.endswith(")") and body.count(")") > body.count("("):
        body = body[:-1]  # the wrapper's closing parenthesis, not the one closing a status
    beings = []
    for token in body.split(","):
        name, notes = _split_annotations(token)
        if not name:
            continue
        being: dict = {"name": name, "far_away": "far away" in notes}
        status = [n for n in notes if n != "far away"]
        if status:
            being["status"] = status
        beings.append(being)
    return {"beings": beings}


def parse_infonpc_close(data: str) -> Optional[dict]:
    """infonpc_close → {"participants": [names], "far_away": [names]}.

    The game closes a conversation. Wire samples (2026-06-09 session):
        Deem-Ja/Bryst//Ken        Bryst (far away)//Ken        Bryst (far away)/
    Slash-separated, empty slots, a " (far away)" suffix on some names, and the
    player's own name (not "Player") among them. `participants` has the clean
    names, in order, empties dropped; `far_away` is the subset that carried the
    suffix. `status` (only when present) maps a name to its other annotations.
    """
    participants: list[str] = []
    far_away: list[str] = []
    status: dict[str, list[str]] = {}
    for token in (data or "").split("/"):
        name, notes = _split_annotations(token)
        if not name:
            continue
        participants.append(name)
        if "far away" in notes:
            far_away.append(name)
        others = [n for n in notes if n != "far away"]
        if others:
            status[name] = others
    if not participants:
        return None
    result: dict = {"participants": participants, "far_away": far_away}
    if status:
        result["status"] = status
    return result


# ---------------------------------------------------------------------------
# playerinfo → the player character
# ---------------------------------------------------------------------------

# key:value pairs, values quoted (with \" escapes) or bare, comma-separated
_PLAYERINFO_PAIR_RE = re.compile(r'(\w+)\s*:\s*("(?:[^"\\]|\\.)*"|[^,]*)')


def parse_playerinfo(data: str) -> Optional[dict]:
    """playerinfo → {"name", "race", "level"} for the player character.

    The game sends one per load, immediately before `init` (2026-06-09 session):
        level:1,name:"Ken",race:"Nord"
    Keys other than name, race and level are kept as strings. Returns None when there is
    no name, because the name is the only reason Falcon reads this event.
    """
    fields: dict = {}
    for key, raw in _PLAYERINFO_PAIR_RE.findall(data or ""):
        value = raw.strip()
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        fields[key.lower()] = value
    name = fields.get("name", "").strip()
    if not name:
        return None
    fields["name"] = name
    if "level" in fields:
        try:
            fields["level"] = int(fields["level"])
        except ValueError:
            pass
    return fields


# ---------------------------------------------------------------------------
# mmk_scene → SceneSnapshot (the in-game scene poller, papyrus/MMKSetBehavior.psc)
# ---------------------------------------------------------------------------

# The poller reports through `AIAgentFunctions.logMessage("mmk_scene@<payload>", "setconf")`, a
# transport that is known to work (`setconf` events with a `key@value` body are what CHIM itself
# sends); routes.py unwraps it. Payload, version 1, all numbers whole units or degrees:
#     S~1~<radius>;P~x~y~z~yaw~crosshair;N~name~x~y~z~yaw~heading~playerHeading~distance~flags~rh~lh;N~...
# Records are separated by `;`, fields by `~`. `flags` is a string of letters: D weapon drawn,
# C in combat, S in a scene, F follower. A name may contain commas or spaces but not `;` or `~`.


def _num(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# The plugin POSTs structured actor data as JSON to /gamedata.php: {"actor_name", "actor_type", "gamets", "timestamp",
# "type"} plus ONE of equipment / stats / items / spells / furniture (verified on 101 real bodies, 2026-12-25). `type`
# only repeats the kind ("inventory" for the `items` key) and is not data; the first version of this parser sent it
# on as a bogus `type` update.
_GAMEDATA_META = frozenset({"actor_name", "actor_type", "gamets", "timestamp", "type"})
_GAMEDATA_KINDS = {"items": "inventory"}
MAX_INVENTORY_ENTRIES = 300


def parse_gamedata(body: str) -> list[dict]:
    """A /gamedata.php JSON body -> a list of ActorDataUpdate dicts (empty when it is not usable). Never raises."""
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return []
    if not isinstance(payload, dict):
        return []
    name = str(payload.get("actor_name") or "").strip()
    if not name:
        return []
    actor_type = str(payload.get("actor_type") or "npc").strip().lower() or "npc"
    game_ts = _num(payload.get("gamets"), 0.0)
    updates = []
    for key, value in payload.items():
        if key in _GAMEDATA_META:
            continue
        kind = _GAMEDATA_KINDS.get(key, str(key))
        if kind == "inventory" and isinstance(value, list) and len(value) > MAX_INVENTORY_ENTRIES:
            value = value[:MAX_INVENTORY_ENTRIES]
        updates.append({"actor_name": name, "actor_type": actor_type, "kind": kind, "game_ts": game_ts, "data": value})
    return updates


def parse_mmk_scene(data: str) -> Optional[dict]:
    """mmk_scene payload → SceneSnapshot dict (see shared.schemas), or None when there is no player record.

    Tolerant: a malformed NPC record is skipped, missing trailing fields default, and a newer
    version is still read as far as it matches. Never raises.
    """
    snapshot: dict = {"version": 1, "radius": 0.0, "player": None, "npcs": [], "hostiles": []}
    for record in (data or "").split(";"):
        fields = record.split("~")
        kind = fields[0].strip()
        if kind == "S":
            snapshot["version"] = int(_num(fields[1] if len(fields) > 1 else "1", 1))
            snapshot["radius"] = _num(fields[2] if len(fields) > 2 else "0")
        elif kind == "P" and len(fields) >= 4:
            crosshair = fields[5].strip() if len(fields) > 5 else ""
            sex_code = fields[6].strip() if len(fields) > 6 else ""
            snapshot["player"] = {
                "x": _num(fields[1]), "y": _num(fields[2]), "z": _num(fields[3]),
                "yaw": _num(fields[4]) if len(fields) > 4 else 0.0,
                "crosshair": crosshair or None,
                "sex": {"0": "male", "1": "female"}.get(sex_code),
            }
        elif kind == "H" and len(fields) >= 6 and fields[1].strip():
            hostile_flags = (fields[6] if len(fields) > 6 else "").upper()
            snapshot["hostiles"].append({
                "name": fields[1].strip(),
                "x": _num(fields[2]), "y": _num(fields[3]), "z": _num(fields[4]), "distance": _num(fields[5]),
                "in_combat": "C" in hostile_flags, "player_sees": "L" in hostile_flags,
                "targets_player": "P" in hostile_flags,
                "target": (fields[7] if len(fields) > 7 else "").strip(),
            })
        elif kind == "N" and len(fields) >= 5 and fields[1].strip():
            def at(i: int, default: str = "") -> str:
                return fields[i] if len(fields) > i else default

            flags = at(9).upper()
            snapshot["npcs"].append({
                "name": fields[1].strip(),
                "x": _num(at(2)), "y": _num(at(3)), "z": _num(at(4)), "yaw": _num(at(5)),
                "heading": _num(at(6), None) if at(6) != "" else None,
                "player_heading": _num(at(7), None) if at(7) != "" else None,
                "distance": _num(at(8)),
                "drawn": "D" in flags, "in_combat": "C" in flags,
                "in_scene": "S" in flags, "follower": "F" in flags,
                "right_hand": at(10).strip(), "left_hand": at(11).strip(),
            })
    if snapshot["player"] is None:
        logger.warning("mmk_scene: no player record in %.80s", data)
        return None
    return snapshot


# ---------------------------------------------------------------------------
# chat → ChatData-like dict
# ---------------------------------------------------------------------------

def parse_chat(data: str) -> Optional[dict]:
    """
    chat → dict.

    Common CHIM payload shape is:
        speaker|listener|speech
    but some paths may emit only plain dialogue text. Preserve whichever
    structure is available without raising.
    """
    stripped = data.strip()
    if not stripped:
        return None

    parts = stripped.split("|", 2)
    if len(parts) == 3:
        return {
            "speaker": parts[0].strip(),
            "listener": parts[1].strip(),
            "speech": parts[2].strip(),
        }
    if len(parts) == 2:
        return {
            "speaker": parts[0].strip(),
            "listener": "",
            "speech": parts[1].strip(),
        }
    return {
        "speaker": "",
        "listener": "",
        "speech": stripped,
    }


# ---------------------------------------------------------------------------
# addnpc → NpcRegistration
# ---------------------------------------------------------------------------

# NPC skill names in @-delimited addnpc order, indices 5-22 (18 skills)
_NPC_SKILLS: list[str] = [
    "archery", "block", "onehanded", "twohanded", "conjuration",
    "destruction", "restoration", "alteration", "illusion",
    "heavyarmor", "lightarmor", "lockpicking", "pickpocket",
    "sneak", "speech", "smithing", "alchemy", "enchanting",
]

# NPC equipment slot names, indices 23-32 (10 slots, each "name^baseid")
_EQUIPMENT_SLOTS: list[str] = [
    "helmet", "armor", "boots", "gloves", "amulet",
    "ring", "cape", "backpack", "left_hand", "right_hand",
]

# NPC stat field names and their defaults, indices 33-40
_NPC_STAT_FIELDS: list[tuple[str, object]] = [
    ("level",       1),
    ("health",      0.0),
    ("health_max",  0.0),
    ("magicka",     0.0),
    ("magicka_max", 0.0),
    ("stamina",     0.0),
    ("stamina_max", 0.0),
    ("scale",       1.0),
]


def parse_addnpc(data: str) -> Optional[dict]:
    """addnpc → NpcRegistration dict. @-delimited, 43+ fields."""
    parts = data.split("@")
    name = parts[0].strip() if parts else ""
    if not name:
        logger.warning("addnpc: missing NPC name in data: %.60s", data)
        return None

    def _get(idx: int) -> str:
        return parts[idx] if len(parts) > idx else ""

    result: dict = {
        "name":   name,
        "base":   _get(1),
        "gender": _get(2),
        "race":   _get(3),
        "refid":  _get(4),
        "skills":     {},
        "equipment":  {},
        "stats":      {},
        "mods":       [],
        "factions":   [],
        "class_info": None,
    }

    # Skills: indices 5-22
    for i, skill_name in enumerate(_NPC_SKILLS):
        result["skills"][skill_name] = _get(5 + i)

    # Equipment: indices 23-32 (each "name^baseid")
    for i, slot_name in enumerate(_EQUIPMENT_SLOTS):
        raw_slot = _get(23 + i)
        slot_parts = raw_slot.split("^", 1)
        result["equipment"][slot_name] = slot_parts[0]
        result["equipment"][slot_name + "_baseid"] = slot_parts[1] if len(slot_parts) > 1 else ""

    # Stats: indices 33-40
    for i, (field_name, default) in enumerate(_NPC_STAT_FIELDS):
        raw = _get(33 + i)
        try:
            result["stats"][field_name] = int(raw) if isinstance(default, int) else float(raw)
        except (ValueError, TypeError):
            result["stats"][field_name] = default

    # Mods: index 41, #-delimited
    raw_mods = _get(41)
    if raw_mods:
        result["mods"] = [m for m in raw_mods.split("#") if m]

    # Factions: index 42, "formID:rank#formID:rank#..."
    raw_factions = _get(42)
    for pair in raw_factions.split("#"):
        faction_parts = pair.split(":", 1)
        if len(faction_parts) == 2:
            try:
                result["factions"].append({
                    "formid": faction_parts[0],
                    "rank":   int(faction_parts[1]),
                })
            except ValueError:
                pass

    # Class: index 43, "className:formID[:trainSkill:trainLevel]"
    raw_class = _get(43)
    if raw_class:
        class_parts = raw_class.split(":", 3)
        if len(class_parts) >= 2:
            class_info: dict = {"name": class_parts[0], "formid": class_parts[1]}
            if len(class_parts) == 4 and class_parts[2]:
                class_info["teaches"] = class_parts[2]
                try:
                    class_info["max_training_level"] = int(class_parts[3])
                except ValueError:
                    pass
            result["class_info"] = class_info

    return result


# ---------------------------------------------------------------------------
# updatestats → NpcStats
# ---------------------------------------------------------------------------

def parse_updatestats(data: str) -> Optional[dict]:
    """updatestats → NpcStats dict. @-delimited: npc@level@hp@hp_max@mp@mp_max@sp@sp_max@scale"""
    parts = data.split("@")
    npc_name = parts[0].strip() if parts else ""
    if not npc_name:
        logger.warning("updatestats: missing NPC name in data: %.60s", data)
        return None

    def _f(idx: int, default: float = 0.0) -> float:
        try:
            return float(parts[idx]) if len(parts) > idx else default
        except (ValueError, TypeError):
            return default

    def _i(idx: int, default: int = 0) -> int:
        try:
            return int(parts[idx]) if len(parts) > idx else default
        except (ValueError, TypeError):
            return default

    return {
        "npc_name":    npc_name,
        "level":       _i(1, 1),
        "health":      _f(2),
        "health_max":  _f(3),
        "magicka":     _f(4),
        "magicka_max": _f(5),
        "stamina":     _f(6),
        "stamina_max": _f(7),
        "scale":       _f(8, 1.0),
    }


# ---------------------------------------------------------------------------
# _quest → QuestData
# ---------------------------------------------------------------------------

def parse_quest_json(data: str) -> Optional[dict]:
    """_quest → QuestData dict. JSON payload."""
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError as exc:
        logger.warning("_quest: JSON decode failed: %s", exc)
        return None
    if not isinstance(parsed, dict):
        logger.warning("_quest: data is not a JSON object")
        return None

    quest_data = parsed.get("data", {})
    giver = str(quest_data.get("questgiver", "")) if isinstance(quest_data, dict) else ""

    return {
        "form_id": str(parsed.get("formId",       "")),
        "name":    str(parsed.get("name",          "")),
        "brief":   str(parsed.get("currentbrief",  "")),
        "stage":   str(parsed.get("stage",         "")),
        "giver":   giver,
        "status":  str(parsed.get("status",        "")),
    }


# ---------------------------------------------------------------------------
# _uquest / _questdata → QuestUpdate
# ---------------------------------------------------------------------------

def parse_quest_update(data: str) -> Optional[dict]:
    """_uquest / _questdata → QuestUpdate dict. @-delimited: formId@unknown@briefing@stage"""
    parts = data.split("@")
    form_id = parts[0].strip() if parts else ""
    if not form_id:
        return None
    return {
        "form_id":  form_id,
        "briefing": parts[2] if len(parts) > 2 else "",
        "stage":    parts[3] if len(parts) > 3 else "",
    }


# ---------------------------------------------------------------------------
# itemtransfer → ItemTransfer
# ---------------------------------------------------------------------------

_ITEM_TRANSFER_RE = re.compile(
    r"^(.+?)\s+gave\s+(\d+)\s+(.+?)\s+to\s+(.+)$",
    re.IGNORECASE,
)


def parse_itemtransfer(data: str) -> Optional[dict]:
    """itemtransfer → ItemTransfer dict. Natural language: 'Lydia gave 2 Health Potion to Faendal'"""
    m = _ITEM_TRANSFER_RE.match(data.strip())
    if not m:
        logger.warning("itemtransfer: unrecognised format: %.80s", data)
        return None
    return {
        "source":    m.group(1).strip(),
        "count":     int(m.group(2)),
        "item_name": m.group(3).strip(),
        "dest":      m.group(4).strip(),
    }


# ---------------------------------------------------------------------------
# util_location_name → LocationData
# ---------------------------------------------------------------------------

def parse_location_name(data: str) -> Optional[dict]:
    """util_location_name → dict. /-delimited: name/formid/region/hold/tags/is_interior/factions/x/y"""
    if data.strip() == "__CLEAR_ALL__":
        return {"clear_all": True}
    parts = data.split("/")
    if not parts or not parts[0].strip():
        return None

    def _get(idx: int) -> str:
        return parts[idx].strip() if len(parts) > idx else ""

    def _float(idx: int) -> float:
        try:
            return float(parts[idx]) if len(parts) > idx else 0.0
        except (ValueError, TypeError):
            return 0.0

    return {
        "name":        _get(0),
        "formid":      _get(1),
        "region":      _get(2),
        "hold":        _get(3),
        "tags":        _get(4),
        "is_interior": _get(5) == "1",
        "factions":    _get(6),
        "x":           _float(7),
        "y":           _float(8),
    }


# ---------------------------------------------------------------------------
# util_faction_name → FactionData
# ---------------------------------------------------------------------------

def parse_faction_name(data: str) -> Optional[dict]:
    """util_faction_name → dict. /-delimited: formid/name"""
    parts = data.split("/", 1)
    if len(parts) < 2:
        return None
    return {"formid": parts[0].strip(), "name": parts[1].strip()}


# ---------------------------------------------------------------------------
# util_location_npc → NpcPosition
# ---------------------------------------------------------------------------

def parse_location_npc(data: str) -> Optional[dict]:
    """util_location_npc → dict. /-delimited: npcName/x/y/z/tag"""
    parts = data.split("/")
    npc_name = parts[0].strip() if parts else ""
    if not npc_name:
        return None

    def _float(idx: int) -> float:
        try:
            return float(parts[idx]) if len(parts) > idx else 0.0
        except (ValueError, TypeError):
            return 0.0

    return {
        "npc_name": npc_name,
        "x":        _float(1),
        "y":        _float(2),
        "z":        _float(3),
        "tag":      parts[4].strip() if len(parts) > 4 else "",
    }


# ---------------------------------------------------------------------------
# named_cell → CellData
# ---------------------------------------------------------------------------

def parse_named_cell(data: str) -> Optional[dict]:
    """named_cell → dict. /-delimited, 12 fields: cell topology."""
    parts = data.split("/")
    if not parts or not parts[0].strip():
        return None

    def _get(idx: int) -> str:
        return parts[idx].strip() if len(parts) > idx else ""

    def _float(idx: int) -> float:
        try:
            return float(parts[idx]) if len(parts) > idx else 0.0
        except (ValueError, TypeError):
            return 0.0

    return {
        "cell_name":             _get(0),
        "id":                    _get(1),
        "location_id":           _get(2),
        "interior":              _get(3) == "1",
        "dest_door_cell_id":     _get(4),
        "dest_door_exterior":    _get(5),
        "door_id":               _get(6),
        "worldspace":            _get(7),
        "closed":                _get(8) == "1",
        "door_name":             _get(9),
        "door_x":                _float(10),
        "door_y":                _float(11),
    }


# ---------------------------------------------------------------------------
# named_cell_static → CellStaticItems
# ---------------------------------------------------------------------------

def parse_named_cell_static(data: str) -> Optional[dict]:
    """named_cell_static → dict. /-delimited: cellId/comma-separated name@refid pairs"""
    parts = data.split("/", 1)
    if not parts or not parts[0].strip():
        return None
    cell_id = parts[0].strip()
    items = []
    if len(parts) > 1 and parts[1].strip():
        for pair in parts[1].split(","):
            item_parts = pair.strip().split("@", 1)
            if item_parts and item_parts[0]:
                items.append({
                    "name":  item_parts[0].strip(),
                    "refid": item_parts[1].strip() if len(item_parts) > 1 else "",
                })
    return {"cell_id": cell_id, "items": items}


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_PARSERS: dict[str, callable] = {
    "_speech":            parse_speech,
    "infonpc":            parse_infonpc,
    "infonpc_close":      parse_infonpc_close,
    "playerinfo":         parse_playerinfo,
    "mmk_scene":          parse_mmk_scene,
    "chat":               parse_chat,
    "addnpc":             parse_addnpc,
    "updatestats":        parse_updatestats,
    "_quest":             parse_quest_json,
    "_uquest":            parse_quest_update,
    "_questdata":         parse_quest_update,
    "itemtransfer":       parse_itemtransfer,
    "util_location_name": parse_location_name,
    "util_faction_name":  parse_faction_name,
    "util_location_npc":  parse_location_npc,
    "named_cell":         parse_named_cell,
    "named_cell_static":  parse_named_cell_static,
}


# Event types that use prefix matching (mirrors HerikaServer's strpos dispatch).
# Any event_type starting with one of these prefixes routes to the mapped parser.
# See shared/constants.py note on prefix semantics.
_PREFIX_PARSERS: list[tuple[str, callable]] = [
    ("addnpc", parse_addnpc),
]


def parse_typed_data(event_type: str, raw_data: str) -> Optional[dict]:
    """
    Dispatch to the appropriate structural parser for event_type.

    Checks exact-match parsers first, then falls back to prefix-match
    parsers (mirrors HerikaServer's strpos-based dispatch for event types
    like addnpc and info*).

    Returns a serialisable dict or None if:
      - No parser is registered for this event type (most types have none —
        their raw_data is preserved verbatim in TypedEvent).
      - The parser encounters unrecoverable input.

    Never raises.
    """
    parser = _PARSERS.get(event_type)
    if parser is None:
        # Prefix-match fallback for types like addnpc*, info*, etc.
        for prefix, pfx_parser in _PREFIX_PARSERS:
            if event_type.startswith(prefix):
                parser = pfx_parser
                break
    if parser is None:
        return None
    try:
        return parser(raw_data)  # type: ignore[operator]
    except Exception:
        logger.exception("Unexpected error in parser for event type '%s'", event_type)
        return None
