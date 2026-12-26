"""scripts/fresh_game.py: one command to forget what the NPCs remember and who knows the player's name (Ken, 2026-12-26).

Run against a stub Qdrant (a local HTTP server that keeps point counts and records every request). Pins down: only the game-written collections
are cleared, each non-empty one is snapshotted first and its points deleted (never the collection), the seed collections are never even
asked about, the known-names file is moved aside (not deleted), nothing happens without a yes, a dry run changes nothing, and an
already-fresh game is left alone.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from scripts import fresh_game

KEY = "test-key-not-a-secret"


class StubQdrant:
    def __init__(self, counts: dict[str, int]) -> None:
        self.counts = dict(counts)
        self.requests: list[tuple[str, str]] = []
        self.keys: set[str | None] = set()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def _answer(self, body, code=200):
                data = json.dumps({"result": body}).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self):
                length = int(self.headers.get("content-length") or 0)
                self.rfile.read(length)
                stub.requests.append((self.command, self.path))
                stub.keys.add(self.headers.get("api-key"))
                parts = self.path.split("?")[0].strip("/").split("/")          # collections/<name>/...
                name, rest = parts[1], "/".join(parts[2:])
                if name not in stub.counts:
                    return self._answer({"status": {"error": "not found"}}, 404)
                if rest == "points/count":
                    return self._answer({"count": stub.counts[name]})
                if rest == "snapshots" and self.command == "GET":
                    return self._answer([{"name": "old.snapshot", "size": 5_000_000}])
                if rest == "snapshots":
                    return self._answer({"name": f"{name}-new.snapshot", "size": 7_000_000})
                if rest == "points/delete":
                    stub.counts[name] = 0
                    return self._answer({"status": "completed"})
                return self._answer({}, 404)

            do_GET = do_POST = _handle

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def snapshots_taken(self) -> list[str]:
        """The collections a snapshot was created for, in order."""
        return [path.split("/")[2] for method, path in self.requests if method == "POST" and path.split("?")[0].endswith("/snapshots")]

    def touched(self) -> set[str]:
        """Every collection any request named."""
        return {path.split("/")[2] for _, path in self.requests}


@pytest.fixture
def world(tmp_path):
    created = []

    def make(counts: dict[str, int], names: bool = True):
        stub = StubQdrant(counts)
        created.append(stub)
        names_file = tmp_path / "known_player_names.json"
        if names:
            names_file.write_text('{"legacy|ken": ["Hulda"]}', encoding="utf-8")
        key_file = tmp_path / "key"
        key_file.write_text(KEY + "\n", encoding="utf-8")
        return stub, names_file, key_file

    yield make
    for stub in created:
        stub.close()


def run(stub, names_file, key_file, *args, **kwargs):
    return fresh_game.main(["--host", "127.0.0.1", "--port", str(stub.port), *args], names_file=names_file, key_file=key_file,
                           now=lambda: datetime(2026, 12, 26, 12, 0, 0), **kwargs)


def test_it_clears_what_a_game_wrote_snapshots_first_and_moves_the_names_aside(world, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    stub, names, key = world({"skyrim_npc_memories": 127, "skyrim_world_events": 0, "skyrim_session_context": 0, "skyrim_agent_state": 3,
                              "skyrim_npc_profiles": 1372, "skyrim_lore": 238, "skyrim_goals": 7})
    assert run(stub, names, key, "--yes") == 0
    assert stub.counts["skyrim_npc_memories"] == 0 and stub.counts["skyrim_agent_state"] == 3 - 3
    # a snapshot before each delete, only for the non-empty ones
    assert stub.snapshots_taken() == ["skyrim_npc_memories", "skyrim_agent_state"]
    order = [(m, p.split("/")[2], p.split("?")[0].split("/")[-1]) for m, p in stub.requests if m == "POST" and ("snapshots" in p or "delete" in p)]
    assert order.index(("POST", "skyrim_npc_memories", "snapshots")) < order.index(("POST", "skyrim_npc_memories", "delete"))
    # the seed collections are never asked about, let alone touched
    assert not stub.touched() & {"skyrim_npc_profiles", "skyrim_lore", "skyrim_goals"}
    # the names file is moved, not deleted
    assert not names.exists()
    backup = tmp_path / "known_player_names.20261226T120000.bak.json"
    assert backup.read_text(encoding="utf-8") == '{"legacy|ken": ["Hulda"]}'
    out = capsys.readouterr().out
    assert KEY not in out and "127 -> 0" in out and "Fresh." in out
    assert stub.keys == {KEY}                                                         # the key was sent, and never printed


def test_the_key_from_the_environment_wins_over_the_file(world, monkeypatch):
    monkeypatch.setenv("QDRANT_API_KEY", "from-env")
    stub, names, key = world({"skyrim_npc_memories": 1})
    run(stub, names, key, "--yes")
    assert stub.keys == {"from-env"}


def test_no_snapshot_skips_it(world):
    stub, names, key = world({"skyrim_npc_memories": 5})
    assert run(stub, names, key, "--yes", "--no-snapshot") == 0
    assert stub.snapshots_taken() == [] and stub.counts["skyrim_npc_memories"] == 0


def test_without_a_yes_it_asks_and_a_no_changes_nothing(world):
    stub, names, key = world({"skyrim_npc_memories": 5})
    assert run(stub, names, key, stdin_is_tty=lambda: True, input_fn=lambda prompt: "no") == 2
    assert stub.counts["skyrim_npc_memories"] == 5 and names.exists()
    assert run(stub, names, key, stdin_is_tty=lambda: True, input_fn=lambda prompt: "yes") == 0
    assert stub.counts["skyrim_npc_memories"] == 0 and not names.exists()


def test_not_at_a_terminal_it_refuses_without_a_yes(world):
    stub, names, key = world({"skyrim_npc_memories": 5})
    assert run(stub, names, key, stdin_is_tty=lambda: False) == 2
    assert stub.counts["skyrim_npc_memories"] == 5 and names.exists()


def test_a_dry_run_changes_nothing(world):
    stub, names, key = world({"skyrim_npc_memories": 5})
    assert run(stub, names, key, "--dry-run") == 0
    assert stub.counts["skyrim_npc_memories"] == 5 and names.exists()
    assert stub.snapshots_taken() == [] and not any("delete" in p for _, p in stub.requests)


def test_an_already_fresh_game_is_left_alone(world, capsys):
    stub, names, key = world({"skyrim_npc_memories": 0}, names=False)
    assert run(stub, names, key, "--yes") == 0
    assert "Already fresh" in capsys.readouterr().out
    assert stub.snapshots_taken() == [] and not any("delete" in p for _, p in stub.requests)


def test_a_missing_names_file_is_not_an_error_and_missing_collections_are_skipped(world):
    stub, names, key = world({"skyrim_npc_memories": 2}, names=False)                  # the other game collections do not exist (404)
    assert run(stub, names, key, "--yes") == 0 and stub.counts["skyrim_npc_memories"] == 0


def test_only_the_names_file_to_forget(world):
    stub, names, key = world({"skyrim_npc_memories": 0})
    assert run(stub, names, key, "--yes") == 0 and not names.exists()


def test_an_unreachable_qdrant_is_reported_not_a_traceback(tmp_path, capsys):
    key = tmp_path / "key"
    key.write_text("k", encoding="utf-8")
    assert fresh_game.main(["--host", "127.0.0.1", "--port", "1", "--yes"], names_file=tmp_path / "n.json", key_file=key) == 1
    assert "Cannot reach Qdrant" in capsys.readouterr().err
