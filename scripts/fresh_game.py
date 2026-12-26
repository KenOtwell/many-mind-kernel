#!/usr/bin/env python3
"""Start a fresh game: forget what the NPCs remember and who knows the player's name.

    ~/mmk-venv/bin/python scripts/fresh_game.py             # show what will be cleared, ask, then do it
    ~/mmk-venv/bin/python scripts/fresh_game.py --yes       # no question
    ~/mmk-venv/bin/python scripts/fresh_game.py --dry-run   # only show

What it clears (the only state a game leaves behind; see docs/The_Many_Mind_Kernel_Living_Doc.md):
  * the game-written Qdrant collections (skyrim_npc_memories, and skyrim_world_events / skyrim_session_context / skyrim_agent_state when
    something has put points in them): a snapshot of each non-empty one is taken on the Qdrant server first (it can be large; --no-snapshot
    skips it), then ALL its points are deleted. The collections and their payload indexes stay; the seed collections (profiles, lore, goals)
    are never touched;
  * ~/.mmk/known_player_names.json (progeny/src/player_name.py): moved aside to known_player_names.<time>.bak.json, so every NPC is a stranger
    to the player again. Rename the backup back to undo.

Restart Progeny afterwards (./launch-progeny.sh): its emotional state, goal state and the like live only in memory, and a running Progeny
would still remember who it was introduced to. A new Skyrim save is the other half of a clean slate.

Qdrant is found the way launch-progeny.sh finds it: --host / QDRANT_HOST / Falcon.kenos.one, --port / QDRANT_PORT / QDRANT_REST_PORT / 6433,
and the API key from QDRANT_API_KEY or ~/.mmk/qdrant_api_key (never printed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Callable

from progeny.src import player_name
from shared.constants import (
    COLLECTION_AGENT_STATE, COLLECTION_NPC_MEMORIES, COLLECTION_SESSION_CONTEXT, COLLECTION_WORLD_EVENTS,
)

# What a game writes. The seed collections (profiles, lore, goals) are deliberately not here.
GAME_COLLECTIONS = (COLLECTION_NPC_MEMORIES, COLLECTION_WORLD_EVENTS, COLLECTION_SESSION_CONTEXT, COLLECTION_AGENT_STATE)
KEY_FILE = Path.home() / ".mmk" / "qdrant_api_key"


class Qdrant:
    """The few REST calls this needs, with the API key kept to itself."""

    def __init__(self, host: str, port: int, key: str | None, timeout: float = 600.0) -> None:
        self.base = f"http://{host}:{port}"
        self._key = key
        self._timeout = timeout

    def call(self, method: str, path: str, body: dict | None = None):
        headers = {"content-type": "application/json"}
        if self._key:
            headers["api-key"] = self._key
        request = urllib.request.Request(self.base + path, method=method, headers=headers,
                                         data=None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            return json.load(response)["result"]

    def count(self, collection: str) -> int | None:
        """Points in the collection, or None when it does not exist."""
        try:
            return self.call("POST", f"/collections/{collection}/points/count", {"exact": True})["count"]
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def snapshots(self, collection: str) -> list[dict]:
        try:
            return self.call("GET", f"/collections/{collection}/snapshots")
        except urllib.error.HTTPError:
            return []

    def snapshot(self, collection: str) -> dict:
        return self.call("POST", f"/collections/{collection}/snapshots?wait=true")

    def clear(self, collection: str) -> None:
        self.call("POST", f"/collections/{collection}/points/delete?wait=true", {"filter": {"must": []}})


def _megabytes(size: int) -> str:
    return f"{size / 1_000_000:,.0f} MB"


def main(argv: list[str] | None = None, *, input_fn: Callable[[str], str] = input, stdin_is_tty: Callable[[], bool] = sys.stdin.isatty,
         names_file: Path | None = None, key_file: Path = KEY_FILE, now: Callable[[], datetime] = datetime.now) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default=os.environ.get("QDRANT_HOST", "Falcon.kenos.one"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("QDRANT_PORT") or os.environ.get("QDRANT_REST_PORT") or 6433))
    parser.add_argument("--yes", action="store_true", help="do not ask")
    parser.add_argument("--dry-run", action="store_true", help="only show what would be cleared")
    parser.add_argument("--no-snapshot", action="store_true", help="do not take a snapshot on the Qdrant server before clearing")
    args = parser.parse_args(argv)

    names = names_file if names_file is not None else player_name.STATE_FILE
    key = os.environ.get("QDRANT_API_KEY", "").strip() or (key_file.read_text().strip() if key_file.exists() else None)
    qdrant = Qdrant(args.host, args.port, key)

    print(f"Qdrant at {args.host}:{args.port}")
    try:
        counts = {name: qdrant.count(name) for name in GAME_COLLECTIONS}
    except (urllib.error.URLError, OSError) as exc:
        print(f"Cannot reach Qdrant: {exc}", file=sys.stderr)
        return 1
    filled = {name: n for name, n in counts.items() if n}
    for name in GAME_COLLECTIONS:
        state = "not found" if counts[name] is None else f"{counts[name]} points"
        print(f"  {name:26} {state}")
    old = qdrant.snapshots(COLLECTION_NPC_MEMORIES)
    if old:
        print(f"  ({len(old)} earlier snapshot(s) of {COLLECTION_NPC_MEMORIES} are on the server, {_megabytes(sum(s.get('size', 0) for s in old))} in all)")
    has_names = names.exists()
    print(f"  known player names: {names} ({'present' if has_names else 'none'})")

    if not filled and not has_names:
        print("\nAlready fresh: nothing to clear.")
        return 0
    if args.dry_run:
        print("\nDry run: nothing changed.")
        return 0
    if not args.yes:
        if not stdin_is_tty():
            print("\nNot a terminal: pass --yes to go ahead.", file=sys.stderr)
            return 2
        snap = "no snapshot" if args.no_snapshot else "a snapshot of each first"
        if input_fn(f"\nClear {', '.join(filled) or 'no collections'} ({snap}) and forget who knows the player's name? Type yes: ").strip().lower() != "yes":
            print("Nothing changed.")
            return 2

    for name, before in filled.items():
        if not args.no_snapshot:
            snap = qdrant.snapshot(name)
            print(f"  {name}: snapshot {snap['name']} ({_megabytes(snap.get('size', 0))})")
        qdrant.clear(name)
        after = qdrant.count(name)
        print(f"  {name}: {before} -> {after} points")
        if after:
            print(f"  {name} still has points: not fresh.", file=sys.stderr)
            return 1
    if has_names:
        backup = names.with_name(f"{names.stem}.{now().strftime('%Y%m%dT%H%M%S')}.bak{names.suffix}")
        names.rename(backup)
        print(f"  known player names moved to {backup}")
    print("\nFresh. Restart Progeny (./launch-progeny.sh); start a new Skyrim save for a clean slate on the game side.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
