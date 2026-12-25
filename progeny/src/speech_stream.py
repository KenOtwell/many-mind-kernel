"""Speech first (Ken, 2026-12-25): the line leaves as soon as its words are written, not when the whole reply is.

The model writes `{"responses":[{"agent_id":"Bryst","utterance":"...","actor_value_deltas":...,"actions":...,"updated_harmonics":...}]}`.
The utterance is about 40 tokens; the dials, actions, harmonics and memories after it are another 150 to 300 (4 to 7 s at about 50 tokens
a second), and the player waits for all of it before hearing a word. A streamed reply (progeny/src/llm_client.py `on_text`) is fed here as
it grows; this says when the ONE agent's utterance string is complete, and what it says.

Pure, no I/O. It reads the text as JSON tokens (so a key inside a string is not a key, escapes are decoded), and it is careful:
  * only a COMPLETE string counts (the closing quote has arrived), never a half line;
  * the entry must be the expected agent's (an `agent_id` that is someone else's switches it off), and `utterance` must be a string
    (null or anything else means the agent says nothing: switched off);
  * it fires once. If the reply never gets there (the model wrote the actions first, or a different shape) it simply never fires and the
    reply is handled whole, as before.
Used only for a call with ONE agent in it (a batch of lower tiers has several entries and is handled whole).
"""
from __future__ import annotations

import json
from typing import Optional

_WS = " \t\r\n"


def _close(text: str, start: int) -> int:
    """Index of the quote that closes the string opened at `start` (text[start] is a quote), or -1 if it has not arrived."""
    i, n = start + 1, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == '"':
            return i
        i += 1
    return -1


class SpeechWatcher:
    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        self.fired = False
        self.off = False

    def feed(self, text: str) -> Optional[str]:
        """The reply so far (a prefix of the final text). Returns the agent's utterance the first time its string is complete, else None."""
        if self.fired or self.off:
            return None
        n, pos = len(text), 0
        while pos < n:
            q = text.find('"', pos)
            if q < 0:
                return None
            end = _close(text, q)
            if end < 0:
                return None                       # a string still arriving: nothing more can be known yet
            after = end + 1
            j = after
            while j < n and text[j] in _WS:
                j += 1
            if j >= n:
                return None                       # cannot tell yet whether that string was a key
            if text[j] != ":":
                pos = after                       # a string value
                continue
            try:
                key = json.loads(text[q:end + 1])
            except ValueError:
                self.off = True
                return None
            k = j + 1
            while k < n and text[k] in _WS:
                k += 1
            if k >= n:
                return None
            if key not in ("agent_id", "utterance"):
                pos = after
                continue
            if text[k] != '"':
                if key == "utterance":
                    self.off = True               # null, or not a string: this agent says nothing
                    return None
                pos = after
                continue
            value_end = _close(text, k)
            if value_end < 0:
                return None
            try:
                value = json.loads(text[k:value_end + 1])
            except ValueError:
                self.off = True
                return None
            if key == "agent_id":
                if value != self.agent_id:
                    self.off = True               # someone else's entry first: leave it to the whole reply
                    return None
                pos = value_end + 1
                continue
            if not str(value).strip():
                self.off = True
                return None
            self.fired = True
            return str(value)
        return None
