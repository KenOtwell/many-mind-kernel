"""How a spoken line's audio reaches the game.

What the CHIM plugin does (AIAgent.dll 2.5.0; read from its string table and from HerikaServer's PHP,
not from its source, which is closed):

  1. The server returns `Actor|ScriptQueue|text/expression/listener/animation/phonetic` for each line.
     The line carries NO audio reference.
  2. The plugin's SpeakManager queues the line, hashes its text (md5) and downloads
     `.../soundcache/<md5>.wav` over HTTP from the server it talks to (log: "DownloadAndPlay - Text: ...",
     "Connecting to server: host:port", "Loading WAV"), then plays the WAV itself through XAudio2.
  3. HerikaServer's TTS adapters write exactly that file: `soundcache/<md5(trim(text))>.wav`.

So Falcon has to (a) speak ScriptQueue lines, (b) name each WAV after the md5 of the text it put on the
wire, and (c) serve it at `<any prefix>/soundcache/<md5>.wav`. Falcon queues the text before synthesis
finishes (so nothing waits on TTS), which means the plugin's download can arrive first; a pending key
makes that download wait for the synthesis instead of failing.

The exact URL prefix the plugin uses is not verified (the string table has `/HerikaServer` and
`/soundcache/` as separate pieces); routes.py accepts any prefix and logs what it actually gets.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Which line type carries speech: "ScriptQueue" (what the current plugin parses) or "dialogue" (what
# Falcon sent until 2026-12-20, which the plugin's string table does not contain).
SPEECH_WIRE = os.environ.get("MMK_SPEECH_WIRE", "ScriptQueue")

# ScriptQueue fields are separated by "/", the line's own fields by "|", the line ends at CR/LF. The
# server does not escape any of them, so a speech text holding one would shift the fields.
_UNSAFE = re.compile(r"[|/\r\n\t]+")
_SPACES = re.compile(r"\s+")


def speech_text(utterance: str) -> str:
    """The utterance as it goes on the wire, and the exact text its audio is keyed by."""
    return _SPACES.sub(" ", _UNSAFE.sub(" ", utterance or "")).strip()


def audio_key(text: str) -> str:
    """md5 of the wire text, as HerikaServer names its files (`md5(trim($text))`) and the plugin looks them up."""
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def default_cache_dir() -> Path:
    override = os.environ.get("FALCON_SOUNDCACHE_DIR") or os.environ.get("SOUNDCACHE_DIR")
    return Path(override) if override else Path(__file__).resolve().parents[2] / "soundcache"


# `<anything>/soundcache/<32 hex digits>.wav`, whatever the prefix or slash count in front of it
SOUNDCACHE_URL = re.compile(r"/soundcache/([0-9a-fA-F]{32})\.wav$")


class SoundCache:
    """Falcon's folder of generated WAVs, and which of them are still being synthesized."""

    def __init__(self, directory: Optional[Path] = None) -> None:
        self.directory = Path(directory) if directory is not None else default_cache_dir()
        self._pending: dict[str, asyncio.Event] = {}

    def path(self, key: str) -> Path:
        return self.directory / f"{key}.wav"

    def expect(self, key: str) -> None:
        """A file for this key is about to be synthesized: downloads must wait for it."""
        if key not in self._pending:
            self._pending[key] = asyncio.Event()

    def done(self, key: str) -> None:
        """Synthesis for this key has finished (or failed): release any download waiting for it."""
        event = self._pending.pop(key, None)
        if event is not None:
            event.set()

    def is_pending(self, key: str) -> bool:
        return key in self._pending

    async def get(self, key: str, timeout: float) -> Optional[Path]:
        """The WAV for this key, waiting for its synthesis if one is under way. None if there is none."""
        event = self._pending.get(key)
        if event is not None:
            try:
                await asyncio.wait_for(event.wait(), timeout)
            except asyncio.TimeoutError:
                logger.warning("Audio %s: synthesis still running after %.0f s, giving up on the download", key, timeout)
                return None
        path = self.path(key)
        return path if path.is_file() else None

    def prune(self, max_age_hours: float = 6.0) -> int:
        """Delete WAVs older than this (CHIM does the same at game load). Returns how many went."""
        if not self.directory.is_dir():
            return 0
        cutoff = time.time() - max_age_hours * 3600
        removed = 0
        for f in self.directory.glob("*.wav"):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
                    removed += 1
            except OSError:
                continue
        return removed
