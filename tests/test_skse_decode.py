"""The DLL's base64 query parameter: a literal `+` must survive (it arrives as a space)."""
from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from falcon.api import routes
from falcon.src.event_parsers import parse_mmk_scene

SCENE = ("S~2~3000;P~-23818~-3562~5321~87~Lydia~0;N~Bryst~110~210~300~45~10~-5~14~DC~Iron Sword~;"
         "H~Bear~900~950~300~1203~CLP~Bryst")


class Req:
    """What Starlette hands over: query_params decoded (`+` -> space), url.query raw."""

    def __init__(self, raw_data_param: str, extra: str = "") -> None:
        self.query_params = {"DATA": raw_data_param.replace("+", " ")}
        self.url = SimpleNamespace(path="//comm.php", query=f"DATA={raw_data_param}{extra}")
        self.headers = {}

    async def body(self) -> bytes:
        return b""


def _encoded_with_plus(text: str) -> str:
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    assert "+" in encoded
    return encoded


def test_the_scene_payload_used_here_really_has_a_plus_in_its_base64():
    _encoded_with_plus("setconf|1|2|mmk_scene@" + SCENE)


async def test_a_plus_in_the_base64_is_not_lost():
    wire = "setconf|1|2|mmk_scene@" + SCENE
    assert await routes._decode_skse_request(Req(_encoded_with_plus(wire))) == wire


async def test_the_decoded_scene_still_has_its_player_record():
    wire = "setconf|1|2|mmk_scene@" + SCENE
    decoded = await routes._decode_skse_request(Req(_encoded_with_plus(wire)))
    snapshot = parse_mmk_scene(decoded.split("mmk_scene@", 1)[1])
    assert snapshot is not None and snapshot["player"]["sex"] == "male" and snapshot["hostiles"][0]["name"] == "Bear"


@pytest.mark.parametrize("text", ["a", "ab", "abc", "abcd", ">>>", "~~~?>>", "request|1|2|(Context location: x)"])
async def test_any_length_with_or_without_padding(text):
    padded = base64.b64encode(text.encode()).decode()
    assert await routes._decode_skse_request(Req(padded)) == text
    assert await routes._decode_skse_request(Req(padded.rstrip("="))) == text


async def test_the_profile_parameter_after_the_data_is_not_part_of_it():
    wire = "setconf|1|2|mmk_scene@" + SCENE
    request = Req(_encoded_with_plus(wire), extra="&profile=abc")
    request.query_params["DATA"] = _encoded_with_plus(wire)  # a clean DATA param as Starlette would split it
    assert await routes._decode_skse_request(request) == wire


async def test_a_percent_encoded_plus_still_works():
    wire = "setconf|1|2|mmk_scene@" + SCENE
    encoded = _encoded_with_plus(wire)
    request = Req(encoded)
    request.query_params = {}  # force the raw-query fallback
    request.url = SimpleNamespace(path="//comm.php", query="DATA=" + encoded.replace("+", "%2B").replace("=", "%3D"))
    assert await routes._decode_skse_request(request) == wire
