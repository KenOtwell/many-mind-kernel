"""Which nearby NPC did the player's words name? (Ken, 2026-12-25: speech-to-text hears "Delfini" for "Delphine".)

The player's lines now arrive from speech-to-text, which mishears names a little. An exact name still wins everywhere (progeny/src/
prompt_formatter.py); this is the fallback when no name matched. Pure: no I/O, stdlib only.

How it stays out of trouble:
  * it looks only at the places a name is SAID TO someone, not at every word: the start of the line or after a greeting ("Delfini, play
    a song", "Hey Delfini!"), the end after a comma ("Thank you, Delfini."), and after ask / tell / thank / to ("tell Delfini to wait");
  * only the NPCs the caller says are nearby are candidates;
  * both sides are reduced to a rough sound (ph is f, c before e or i is s, y is i, doubled letters once, a final e dropped) and compared
    as spelled sounds, vowels kept: Hulda and Hilde stay apart (they are different NPCs), Delphine and Delfini do not;
  * the best NPC must score at least THRESHOLD and beat the next one by MARGIN, or nobody is named (a guess between two NPCs is worse
    than the group answering);
  * words of fewer than four letters are never compared (Hod would be "how", "had", "good"), and a few common words are skipped.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Collection, Optional

THRESHOLD = 0.78
MARGIN = 0.06
MIN_LETTERS = 4

_WORD = r"[A-Za-z][A-Za-z'\u2019-]{%d,}" % (MIN_LETTERS - 1)
_GREET = r"(?:(?:hey|hi|hello|well|ok|okay|so|oh|ah|yo)[ ,]+)?"
_PLACES = (
    # at the start (or after a sentence) with a mark after it: "Delfini, play" / "Hey Delfini! Play"
    re.compile(rf"(?:^|[.!?;:]\s*){_GREET}({_WORD})\s*[,!?;:]", re.IGNORECASE),
    # at the end after a comma: "Thank you, Delfini."
    re.compile(rf",\s*({_WORD})\s*[.!?]*\s*$", re.IGNORECASE),
    # after a word that points at someone: "tell Delfini to wait", "thank you Delfini"
    re.compile(rf"\b(?:ask|tell|thank you|thanks|thank|hey|hello|hi|to)\s+({_WORD})\b", re.IGNORECASE),
)
# Words that can stand where a name stands and are not one.
_COMMON = frozenset("""
please thank thanks hello again there where what when well sorry listen look wait come back right okay stranger friend sir madam lady
good about would could think music sing play drink ale mead stop them they that this with from have going just like some
""".split())


def sound(word: str) -> str:
    """A rough spelling of how a name sounds, for comparing two spellings."""
    w = re.sub(r"[^a-z]", "", word.lower())
    w = re.sub(r"^kn", "n", w)
    w = re.sub(r"^wr", "r", w)
    w = w.replace("ph", "f").replace("ck", "k").replace("sch", "sk").replace("th", "t").replace("sh", "x").replace("ch", "x")
    w = re.sub(r"c(?=[eiy])", "s", w)
    w = w.replace("c", "k").replace("q", "k").replace("z", "s").replace("y", "i").replace("w", "v")
    w = re.sub(r"(.)\1+", r"\1", w)
    w = re.sub(r"ee|ea", "i", w)
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def _forms(name: str) -> list[str]:
    """What an NPC may be called: its whole name and each part of it of at least MIN_LETTERS letters."""
    parts = [p for p in re.split(r"[\s-]+", name) if len(re.sub(r"[^A-Za-z]", "", p)) >= MIN_LETTERS]
    forms = [name] + [p for p in parts if p != name]
    return [f for f in forms if len(re.sub(r"[^A-Za-z]", "", f)) >= MIN_LETTERS]   # a short name (Hod) is only ever matched exactly


def spoken_names(text: str) -> list[str]:
    """The words of the line in the places a name is said to someone (see the module docstring), in order, without repeats."""
    found: list[str] = []
    for pattern in _PLACES:
        for match in pattern.finditer(text or ""):
            word = match.group(1).strip("'\u2019-")
            if len(word) >= MIN_LETTERS and word.lower() not in _COMMON and word not in found:
                found.append(word)
    return found


def score(word: str, name: str) -> float:
    """How alike a spoken word and an NPC's name sound, 0 to 1 (the best of its forms)."""
    heard = sound(word)
    best = 0.0
    for form in _forms(name):
        if heard:
            best = max(best, SequenceMatcher(None, heard, sound(form)).ratio())
    return best


def closest_name(text: str, candidates: Collection[str], threshold: float = THRESHOLD, margin: float = MARGIN) -> Optional[str]:
    """The nearby NPC the line names, by sound, or None when none is clear enough (or two are about equally likely)."""
    words = spoken_names(text)
    if not words or not candidates:
        return None
    scored = sorted(((max(score(w, c) for w in words), c) for c in candidates), reverse=True)
    best_score, best = scored[0]
    if best_score < threshold:
        return None
    if len(scored) > 1 and scored[1][0] > best_score - margin:
        return None
    return best
