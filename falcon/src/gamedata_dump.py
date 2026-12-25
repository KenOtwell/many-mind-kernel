"""Debug dump of what the CHIM plugin POSTs to /gamedata.php (equipment, stats, inventory, spells, furniture).

Falcon passes that data to Progeny unchanged, and nobody had seen a whole body (the log keeps 100 characters). This
writes them down so the real field names and values can be read:

  <dump dir>/<actor>__<kind>.json   the LATEST full body for that actor and kind, indented
  <dump dir>/bodies.jsonl           every body as one line, in arrival order, the first MAX_LOG_LINES of the session file

and logs, when an actor's hands change, what the plugin says is in them (the question: do the left and right hand
hold spells and staves, or only weapons?).

On by default; MMK_GAMEDATA_DUMP=0 turns it off; FALCON_GAMEDATA_DUMP_DIR moves it (default `gamedata_dump/` in the repo,
gitignored). Never raises: a failing disk must not stop the game's request.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

MAX_LOG_LINES = 400


def default_dump_dir() -> Path:
    override = os.environ.get("FALCON_GAMEDATA_DUMP_DIR")
    return Path(override) if override else Path(__file__).resolve().parents[2] / "gamedata_dump"


def _safe(name: str) -> str:
    """A file-name-safe form of an actor or kind name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "unnamed"


def hands_of(data: Any) -> dict[str, str]:
    """The entries of an equipment body whose slot name mentions a hand, as {slot: what the plugin names there}.

    An empty slot gives an empty string. Anything that is not an object gives {}.
    """
    if not isinstance(data, dict):
        return {}
    hands: dict[str, str] = {}
    for slot, value in data.items():
        if "hand" not in str(slot).lower():
            continue
        if isinstance(value, dict):
            hands[str(slot)] = str(value.get("name") or "").strip()
        else:
            hands[str(slot)] = str(value or "").strip()
    return hands


class GamedataDump:
    def __init__(self, directory: Optional[Path] = None, enabled: Optional[bool] = None) -> None:
        self.directory = Path(directory) if directory is not None else default_dump_dir()
        self.enabled = (os.environ.get("MMK_GAMEDATA_DUMP", "1") != "0") if enabled is None else enabled
        self._lines = 0
        self._counted = False
        self._hands: dict[str, dict[str, str]] = {}
        # record() runs in worker threads (asyncio.to_thread) and the plugin posts several bodies at once: without
        # this lock two writers interleaved inside one long line of bodies.jsonl (seen 2026-12-25: a spells body
        # split in two) and could write the same <actor>__<kind>.json at the same time.
        self._lock = threading.Lock()

    def record(self, body: str, updates: list[dict]) -> None:
        """Write one body and what was parsed from it. Blocking and small; call it from a thread."""
        if not self.enabled or not updates:
            return
        with self._lock:
            if not self._write(body, updates):
                return
        for update in updates:
            if update["kind"] == "equipment":
                self._log_hands(update["actor_name"], update["data"])

    def _write(self, body: str, updates: list[dict]) -> bool:
        """The file part of record(); True when it worked. Caller holds the lock."""
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            try:
                pretty = json.dumps(json.loads(body), indent=2, ensure_ascii=False)
            except ValueError:
                pretty = body
            for update in updates:
                target = self.directory / f"{_safe(update['actor_name'])}__{_safe(update['kind'])}.json"
                target.write_text(pretty, encoding="utf-8")
            self._append_line(body)
        except OSError:
            logger.exception("gamedata dump failed")
            return False
        return True

    def _append_line(self, body: str) -> None:
        if not self._counted:
            log = self.directory / "bodies.jsonl"
            self._lines = sum(1 for _ in log.open("r", encoding="utf-8")) if log.exists() else 0
            self._counted = True
        if self._lines >= MAX_LOG_LINES:
            return
        one_line = " ".join(body.split())
        with (self.directory / "bodies.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(one_line + "\n")
        self._lines += 1

    def _log_hands(self, actor: str, data: Any) -> None:
        hands = hands_of(data)
        if hands == self._hands.get(actor):
            return
        self._hands[actor] = hands
        shown = ", ".join(f"{slot}={name or '-'}" for slot, name in sorted(hands.items())) or "no hand slots in the body"
        logger.info("Equipment hands: %s: %s", actor, shown)
