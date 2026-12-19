"""Is this memory already in front of the NPC? (Ken, 2026-12-19)

A prompt holds an NPC's recent lines, the shared timeline, the events it has not seen and its wakes. Retrieval can bring back a
memory of the very same thing (the RAW pass stores events and lines as memories), and showing it a second time costs tokens and
tells the NPC nothing. So a memory whose words are already in the context is left out, and a memory that merely RESEMBLES the
percept because it IS the percept (an event just stored, an NPC's own line reported back) is not a reason to wake anyone.

The test is on words, not meaning: the memory's text, lower-cased with punctuation and spacing flattened, is contained in a
context text, or a context text that is essentially the whole memory (it is wrapped as "X said to Y: ...") is contained in it. A
short phrase inside a long summary does not count, so an arc summary is not dropped because one line of it is on screen.
"""
from __future__ import annotations

import re
from typing import Iterable

# A memory shorter than this is not matched by containment in a longer text (too likely to be a common phrase).
MIN_MEMORY_CHARS = 12
# A context text counts as "the memory itself, wrapped" only when it is at least this share of the memory's length.
WRAPPED_SHARE = 0.6

_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)


def normalize(text: str) -> str:
    """Lower case, punctuation and runs of spaces flattened: the form two renderings of one thing share."""
    return _NON_WORD.sub(" ", (text or "").lower()).strip()


def same_text(a: str, b: str) -> bool:
    """The two texts say the same words (one contains the other as a whole, after normalizing)."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    short, long_ = (na, nb) if len(na) <= len(nb) else (nb, na)
    return len(short) >= MIN_MEMORY_CHARS and len(short) >= WRAPPED_SHARE * len(long_) and short in long_


def in_context(memory_text: str, context_texts: Iterable[str]) -> bool:
    """True when the memory's words are already among `context_texts`."""
    memory = normalize(memory_text)
    if len(memory) < MIN_MEMORY_CHARS:
        return False
    for text in context_texts:
        n = normalize(text)
        if not n:
            continue
        if memory in n:                                              # the memory is on screen (inside a longer text)
            return True
        if len(n) >= MIN_MEMORY_CHARS and len(n) >= WRAPPED_SHARE * len(memory) and n in memory:
            return True                                              # a screen text that is the memory, unwrapped
    return False
