"""Who knows the player's name (Ken, 2026-12-26): nobody does until they are told.

Walking into Riverwood for the first time and being greeted by name is wrong. An NPC knows the player's name once the player has said it where
the NPC could hear. Hearing the NAME is not knowing it belongs to the stranger in front of you: a name an NPC overhears in someone's mouth is just
a name until the player introduces themselves.

So the prompt keeps two things apart:
  * DIALOGUE, what anyone said aloud (the player's line, NPC lines, quoted speech), is never touched: "Ken, watch out!" is heard as said.
  * NARRATION, what the system says about the player (event texts, attribution labels, summaries, wakes, the closing line), always says "the player",
    for every NPC alike. The shared prompt prefix therefore does not depend on who knows the name, and the cache is kept.
  * The one place the name appears is the NPC's own `player` entry: the name for an NPC that has been introduced, "a stranger (you have not been
    introduced; you do not know their name)" for one that has not.

Information, not orders: nothing tells the NPC to ask who the player is or what to call them. Measured with the real model (results `stranger-1`,
`stranger-2`, `intro-1` in the bench harness): the name is not used before the introduction, the NPC is natural about a stranger, and when an NPC
offers its own name the player replies with theirs, which is what teaches everyone in earshot.

  * `PlayerNameBoard`: who knows which player's name, per playthrough, kept in a small JSON file so that a restart of Progeny does not make old
    friends strangers again.
  * `offers_name`: does the player's line give the name (said as a word anywhere in it, or an introduction a speech-to-text mishearing garbled).
  * `narrate`: a prompt whose narration says "the player" and whose dialogue is untouched.

Pure apart from the board's file. Switch it all off with MMK_HIDE_PLAYER_NAME=0.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Iterable, Optional

from progeny.src import name_match

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("MMK_HIDE_PLAYER_NAME", "1").strip().lower() not in ("", "0", "false", "no", "off")
STATE_FILE = Path(os.environ.get("MMK_PLAYER_NAME_FILE") or Path.home() / ".mmk" / "known_player_names.json")

# What the player's entry says to an NPC who does not know the name; and what narration calls the player, for every NPC.
STRANGER_ENTRY = "a stranger (you have not been introduced; you do not know their name)"
PLAYER_WORDS = "the player"

# Words that begin a name in a line that is an introduction (for the fuzzy match; an exact name is found anywhere).
_INTRO = re.compile(r"\b(?:i['\u2019]?m|i am|my name is|my name['\u2019]?s|name['\u2019]?s|name is|call me|they call me|people call me|it['\u2019]?s|this is)\s+"
                    r"([A-Za-z][A-Za-z'\u2019-]*)", re.IGNORECASE)
# A title is not a name: a player called "Lord Ragnar" is known as Ragnar, not as Lord.
_TITLES = frozenset("the sir lord lady dame dread master".split())


def _forms(name: str) -> list[str]:
    """What the player may be called in a line: the whole name and, for a name of several words, each word of three or more letters
    that is not a title (Ken Otwell: Ken, Otwell)."""
    name = (name or "").strip()
    if not name:
        return []
    parts = [p for p in re.split(r"[\s-]+", name) if len(re.sub(r"[^A-Za-z]", "", p)) >= 3 and p.lower() not in _TITLES]
    return [name] + [p for p in parts if p != name]


def _word_pattern(forms: Iterable[str]) -> Optional["re.Pattern[str]"]:
    alts = sorted({re.escape(f) for f in forms}, key=len, reverse=True)
    return re.compile(rf"(?<![A-Za-z0-9])(?:{'|'.join(alts)})(?![A-Za-z0-9])", re.IGNORECASE) if alts else None


def offers_name(text: str, name: str) -> bool:
    """Does the player's line give their name? The name (or a word of it) stands in the line as a word; or, for a name of four letters
    or more, the line is an introduction (\"I'm Ragnor\") whose name sounds like it (speech-to-text mishears names a little)."""
    pattern = _word_pattern(_forms(name))
    if pattern is None or not text:
        return False
    if pattern.search(text):
        return True
    return any(name_match.score(m.group(1), name) >= name_match.THRESHOLD
               for m in _INTRO.finditer(text) if m.group(1).lower() not in name_match._COMMON)


# "Mikael said to Ken: Mind the fire." : the speaker and listener are narration, what follows the first colon is what was said.
_SAID = re.compile(r'^([^":]{1,80} said(?: to [^:"]{1,60})?: )(.*)$', re.S)
_QUOTED = re.compile(r'"[^"]*"')


def _replace(segment: str, pattern: "re.Pattern[str]", at_start: bool) -> str:
    """The name in a stretch of narration becomes "the player" ("The player" at the start of a sentence)."""
    def sub(m: "re.Match[str]") -> str:
        before = segment[:m.start()]
        sentence_start = (m.start() == 0 and at_start) or re.search(r"[.!?]\s+$", before) is not None
        return PLAYER_WORDS.capitalize() if sentence_start else PLAYER_WORDS
    return pattern.sub(sub, segment)


def _outside_quotes(text: str, pattern: "re.Pattern[str]", at_start: bool) -> str:
    out, last = [], 0
    for quoted in _QUOTED.finditer(text):
        out.append(_replace(text[last:quoted.start()], pattern, at_start and last == 0))
        out.append(quoted.group(0))
        last = quoted.end()
    out.append(_replace(text[last:], pattern, at_start and last == 0))
    return "".join(out)


def _narration(text: str, pattern: "re.Pattern[str]") -> str:
    """A string the system wrote: the name outside any quoted speech, and in the speaker/listener part of a `X said to Y: ...` line (whose
    words, when not in quotes, run to the end of the string and are left alone)."""
    said = _SAID.match(text)
    if said:
        words = said.group(2)
        if words.startswith('"'):                                                   # quoted speech, perhaps followed by more narration
            words = _outside_quotes(words, pattern, False)
        return _replace(said.group(1), pattern, True) + words
    return _outside_quotes(text, pattern, True)


def _walk(node, pattern: "re.Pattern[str]"):
    if isinstance(node, str):
        return _narration(node, pattern)
    if isinstance(node, list):
        return [_walk(item, pattern) for item in node]
    if not isinstance(node, dict):
        return node
    if isinstance(node.get("content"), str) and "role" in node:                      # a line somebody said: its words are left as they are
        return {k: (v if k == "content" else _walk(v, pattern)) for k, v in node.items()}
    out = {}
    for key, value in node.items():
        if key == "player_input" and isinstance(value, dict):                         # what the player just said
            out[key] = {k: (v if k == "text" else _walk(v, pattern)) for k, v in value.items()}
        elif key == "player" and isinstance(value, dict):                             # the entry that says who the player is: gated elsewhere
            out[key] = {k: (v if k == "name" else _walk(v, pattern)) for k, v in value.items()}
        else:
            out[key] = _walk(value, pattern)
    return out


def narrate(messages: list[dict[str, str]], name: str) -> list[dict[str, str]]:
    """The same messages with the player's name taken out of the NARRATION (everything the system wrote), never out of dialogue or the system
    prompt. Deterministic and the same for every NPC, so the shared prefix stays identical bytes. Returns new dicts; the input is untouched."""
    pattern = _word_pattern(_forms(name))
    if pattern is None:
        return messages
    result = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "system" or not isinstance(content, str) or not pattern.search(content):
            result.append(message)
            continue
        head, sep, tail = content.partition("\n\n")
        try:
            data = json.loads(head)
        except ValueError:
            head = _narration(head, pattern)
        else:
            changed = _walk(data, pattern)
            if changed != data:
                head = json.dumps(changed, indent=None)
        result.append({**message, "content": head + sep + _narration(tail, pattern)})
    return result


class PlayerNameBoard:
    """Which NPCs know which player's name, per playthrough. A file keeps it between runs (None = memory only, for tests)."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._known: dict[str, set[str]] = {}
        self._loaded = path is None

    @staticmethod
    def _key(playthrough_id: str, player: str) -> str:
        return f"{playthrough_id}|{player.strip().casefold()}"

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
            self._known = {str(k): {str(n) for n in v} for k, v in raw.items()}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError) as exc:
            logger.warning("Known player names not loaded (%s): starting with none", exc)

    def _save(self) -> None:
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps({k: sorted(v) for k, v in sorted(self._known.items())}, indent=1), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError as exc:
            logger.warning("Known player names not saved (%s): they are kept for this run", exc)

    def knows(self, npc: str, playthrough_id: str, player: str) -> bool:
        self._load()
        return npc in self._known.get(self._key(playthrough_id, player), ())

    def anyone_unaware(self, npcs: Iterable[str], playthrough_id: str, player: str) -> bool:
        """Does any of these NPCs not know the name? (One prompt serves a whole group, so one stranger hides it from all of them.)"""
        self._load()
        known = self._known.get(self._key(playthrough_id, player), set())
        return any(n not in known for n in npcs)

    def learn(self, npcs: Iterable[str], playthrough_id: str, player: str) -> list[str]:
        """These NPCs now know the name. Returns those who did not before."""
        self._load()
        known = self._known.setdefault(self._key(playthrough_id, player), set())
        new = [n for n in dict.fromkeys(npcs) if n not in known]
        if new:
            known.update(new)
            self._save()
        return new

    def forget_all(self) -> None:
        self._load()
        self._known.clear()
        self._save()
