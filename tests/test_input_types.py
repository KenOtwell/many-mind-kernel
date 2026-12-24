"""Player input types: the open mic's STT result arrives as `ginputtext_s` (CHIM 2.5, seen 2026-12-23)."""
from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from falcon.api import routes
from shared.constants import PLAYER_INPUT_TYPES


@pytest.mark.parametrize("event_type", ["inputtext", "inputtext_s", "ginputtext", "ginputtext_s"])
def test_every_input_type_the_game_sends_is_a_player_input(event_type):
    assert event_type in PLAYER_INPUT_TYPES


class FakeRequest:
    def __init__(self, raw: str) -> None:
        data = base64.b64encode(raw.encode("utf-8")).decode("ascii")
        self.query_params = {"DATA": data}
        self.url = SimpleNamespace(path="//streamv2.php", query=f"DATA={data}")
        self.headers = {}

    async def body(self) -> bytes:
        return b""


async def test_an_open_mic_line_counts_as_the_player_speaking(monkeypatch):
    spoke = []
    monkeypatch.setattr(routes, "_player_spoke", lambda: spoke.append(True))
    monkeypatch.setattr(routes, "_tick_accumulator", None)
    await routes._handle_skse_request(FakeRequest("ginputtext_s|1732293824790|4452082|Ken:going hunting."))
    assert spoke == [True]
