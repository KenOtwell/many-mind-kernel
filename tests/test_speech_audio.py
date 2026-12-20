"""How a spoken line's audio reaches the CHIM plugin (falcon/src/speech_audio.py and its use in routes.py).

The plugin hashes the text of each `ScriptQueue` line (md5) and downloads `<prefix>/soundcache/<md5>.wav`
from Falcon. These tests pin that Falcon's line, its WAV's name and the URL it serves all agree.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import time
from uuid import uuid4

import pytest
from starlette.requests import Request

from falcon.api import routes
from falcon.src import speech_audio, tts, wire_protocol
from falcon.src.speech_audio import SoundCache, audio_key, speech_text
from falcon.src.speech_ledger import SpeechLedger
from falcon.src.wire_protocol import format_speech, format_turn_response
from shared.schemas import AgentResponse, TurnResponse


class TestSpeechText:
    def test_the_characters_that_would_shift_the_fields_become_spaces(self):
        assert speech_text("Hello / there|friend.\r\nOk\tthen") == "Hello there friend. Ok then"

    def test_whitespace_is_collapsed_and_trimmed(self):
        assert speech_text("  a   b \n") == "a b"

    def test_it_is_idempotent(self):
        once = speech_text("and/or, maybe|not\n")
        assert speech_text(once) == once

    def test_ordinary_text_is_untouched(self):
        assert speech_text("By the Nine, it's cold! Isn't it?") == "By the Nine, it's cold! Isn't it?"

    def test_non_ascii_survives(self):
        assert speech_text("Jarl Balgruuf's caf\u00e9") == "Jarl Balgruuf's caf\u00e9"

    def test_none_and_empty(self):
        assert speech_text("") == "" and speech_text(None) == ""


class TestAudioKey:
    def test_it_is_the_md5_of_the_trimmed_utf8_text_as_the_php_server_names_its_files(self):
        # PHP: md5(trim($text)).".wav"
        assert audio_key("Hello there.") == hashlib.md5(b"Hello there.").hexdigest()
        assert audio_key("  Hello there.  ") == audio_key("Hello there.")

    def test_non_ascii_is_hashed_as_utf8(self):
        assert audio_key("caf\u00e9") == hashlib.md5("caf\u00e9".encode("utf-8")).hexdigest()

    def test_the_url_pattern_takes_any_prefix(self):
        key = "a" * 32
        for path in (f"/soundcache/{key}.wav", f"/HerikaServer/soundcache/{key}.wav", f"//soundcache/{key}.wav",
                     f"/x/y/soundcache/{key.upper()}.wav"):
            assert speech_audio.SOUNDCACHE_URL.search(path), path
        assert not speech_audio.SOUNDCACHE_URL.search(f"/soundcache/{key}.mp3")
        assert not speech_audio.SOUNDCACHE_URL.search("/soundcache/short.wav")


class TestSoundCache:
    @pytest.fixture
    def cache(self, tmp_path):
        return SoundCache(tmp_path)

    async def test_an_existing_file_is_returned_at_once(self, cache):
        cache.path("k" * 32).write_bytes(b"RIFF")
        assert await cache.get("k" * 32, 0.1) == cache.path("k" * 32)

    async def test_an_unknown_key_is_none(self, cache):
        assert await cache.get("z" * 32, 0.1) is None

    async def test_a_download_waits_for_the_synthesis_and_then_gets_the_file(self, cache):
        key = "b" * 32
        cache.expect(key)
        waiter = asyncio.create_task(cache.get(key, 2.0))
        await asyncio.sleep(0.05)
        assert not waiter.done() and cache.is_pending(key)
        cache.path(key).write_bytes(b"RIFF")
        cache.done(key)
        assert await asyncio.wait_for(waiter, 1.0) == cache.path(key)
        assert not cache.is_pending(key)

    async def test_a_file_that_exists_while_pending_is_not_served_until_done(self, cache):
        """xVASynth writes the file, then Falcon resamples it in place: the first bytes are not the final ones."""
        key = "c" * 32
        cache.path(key).write_bytes(b"half written")
        cache.expect(key)
        waiter = asyncio.create_task(cache.get(key, 2.0))
        await asyncio.sleep(0.05)
        assert not waiter.done()
        cache.done(key)
        assert await asyncio.wait_for(waiter, 1.0) == cache.path(key)

    async def test_a_failed_synthesis_releases_the_download_with_nothing(self, cache):
        key = "d" * 32
        cache.expect(key)
        waiter = asyncio.create_task(cache.get(key, 2.0))
        await asyncio.sleep(0.02)
        cache.done(key)  # synthesis failed: no file
        assert await asyncio.wait_for(waiter, 1.0) is None

    async def test_a_synthesis_that_never_finishes_times_out(self, cache):
        cache.expect("e" * 32)
        assert await cache.get("e" * 32, 0.05) is None

    async def test_two_downloads_wait_on_the_same_key(self, cache):
        key = "f" * 32
        cache.expect(key)
        a, b = asyncio.create_task(cache.get(key, 2)), asyncio.create_task(cache.get(key, 2))
        await asyncio.sleep(0.02)
        cache.path(key).write_bytes(b"x")
        cache.done(key)
        assert await a == await b == cache.path(key)

    def test_prune_removes_only_old_wavs(self, cache):
        old, new, other = cache.path("1" * 32), cache.path("2" * 32), cache.directory / "keep.txt"
        for f in (old, new, other):
            f.write_bytes(b"x")
        long_ago = time.time() - 7 * 3600
        os.utime(old, (long_ago, long_ago))
        os.utime(other, (long_ago, long_ago))
        assert cache.prune(6.0) == 1
        assert not old.exists() and new.exists() and other.exists()

    def test_prune_of_a_missing_folder_is_harmless(self, tmp_path):
        assert SoundCache(tmp_path / "nope").prune() == 0


class TestWireLine:
    def test_a_speech_line_has_five_slash_separated_fields(self):
        line = format_speech("Lydia", "Aye.", listener="Hulda", expression="happy", animation="Wave", phonetic="ai")
        assert line.format() == "Lydia|ScriptQueue|Aye./happy/Hulda/Wave/ai\r\n"

    def test_empty_optional_fields(self):
        assert format_speech("Lydia", "Aye.").format() == "Lydia|ScriptQueue|Aye./\u200b".replace("\u200b", "") + "///\r\n"

    def test_the_text_on_the_wire_is_the_text_the_audio_is_keyed_by(self):
        wire = format_turn_response([{"agent_id": "Lydia", "utterance": "Fine / good|day"}])
        text = wire.split("|", 2)[2].split("/")[0]
        assert text == "Fine good day" and audio_key(text) == audio_key(speech_text("Fine / good|day"))

    def test_the_talk_target_becomes_the_listener(self):
        wire = format_turn_response([{
            "agent_id": "Mikael", "utterance": "Hello.",
            "acts": [{"name": "Talk", "category": "effector", "arguments": {"target": "Hulda"}}]}])
        assert "Mikael|ScriptQueue|Hello.//Hulda//\r\n" in wire

    def test_talking_to_the_player_names_nobody(self):
        wire = format_turn_response([{
            "agent_id": "Mikael", "utterance": "Hello.",
            "acts": [{"name": "Talk", "category": "effector", "arguments": {"target": "Player"}}]}])
        assert "Mikael|ScriptQueue|Hello.////\r\n" in wire

    def test_the_legacy_switch_restores_the_old_line(self, monkeypatch):
        monkeypatch.setattr(wire_protocol, "SPEECH_WIRE", "dialogue")
        assert format_turn_response([{"agent_id": "Lydia", "utterance": "Aye."}]) == "Lydia|dialogue|Aye.\r\n"


def _audio_request(key: str, prefix: str = "/HerikaServer", method: str = "GET") -> Request:
    path = f"{prefix}/soundcache/{key}.wav"
    return Request({
        "type": "http", "method": method, "path": path, "raw_path": path.encode(), "query_string": b"",
        "headers": [], "scheme": "http", "server": ("falcon", 8000), "client": ("127.0.0.1", 1),
    })


@pytest.fixture
def served(tmp_path, monkeypatch):
    """routes.py with its own soundcache folder, a fast wait limit and a fake synthesiser that writes real files."""
    cache = SoundCache(tmp_path)
    monkeypatch.setattr(routes, "_sound_cache", cache)
    monkeypatch.setattr(routes, "_AUDIO_WAIT_SECONDS", 1.0)
    monkeypatch.setattr(routes, "_tts_lock", asyncio.Lock(), raising=False)
    monkeypatch.setattr(routes, "_ledger", SpeechLedger())
    monkeypatch.setattr(routes, "_tick_accumulator", None)
    monkeypatch.setattr(tts, "SOUNDCACHE_DIR", str(tmp_path))
    release = asyncio.Event()
    written: list[str] = []

    async def fake_synthesize(npc_name, text, output_path, voicetype=None):
        await release.wait()
        with open(output_path, "wb") as f:
            f.write(b"RIFF....WAVEfmt " + text.encode())
        written.append(output_path)
        return output_path

    async def no_keys(turn):
        return None

    monkeypatch.setattr(tts, "synthesize", fake_synthesize)
    monkeypatch.setattr(routes, "_resolve_utterance_keys", no_keys)
    routes._response_queue.clear()
    yield cache, release, written
    routes._response_queue.clear()


class TestServingAudio:
    async def test_the_download_that_beats_the_synthesis_waits_and_gets_the_audio(self, served):
        cache, release, written = served
        turn = TurnResponse(tick_id=uuid4(), responses=[AgentResponse(agent_id="Lydia", utterance="Aye, my lord.")])
        await routes._handle_turn_response(turn)

        # the line is queued; the plugin takes it and asks for the audio before xVASynth has finished
        wire = routes._dequeue_response().body.decode()
        assert wire == "Lydia|ScriptQueue|Aye, my lord.////\r\n"
        key = audio_key("Aye, my lord.")
        request = asyncio.create_task(routes.comm_endpoint_catchall(_audio_request(key)))
        await asyncio.sleep(0.1)
        assert not request.done()  # waiting for the synthesis

        release.set()
        response = await asyncio.wait_for(request, 2.0)
        assert response.status_code == 200 and response.media_type == "audio/x-wav"
        assert response.body.startswith(b"RIFF") and written == [str(cache.path(key))]

    async def test_the_wav_is_named_after_the_text_the_plugin_will_hash(self, served):
        cache, release, written = served
        release.set()
        await routes._handle_turn_response(TurnResponse(tick_id=uuid4(), responses=[
            AgentResponse(agent_id="Lydia", utterance="Hail / and well met|friend")]))
        await asyncio.gather(*routes._tts_tasks)
        wire_text = routes._dequeue_response().body.decode().split("|", 2)[2].split("/")[0]
        assert wire_text == "Hail and well met friend"
        assert cache.path(hashlib.md5(wire_text.encode()).hexdigest()).is_file()

    @pytest.mark.parametrize("prefix", ["/HerikaServer", "", "/", "/a/b"])
    async def test_any_url_prefix_is_served(self, served, prefix):
        cache, _, _ = served
        key = "ab" * 16
        cache.path(key).write_bytes(b"RIFFdata")
        response = await routes.comm_endpoint_catchall(_audio_request(key, prefix))
        assert response.status_code == 200 and response.body == b"RIFFdata"

    async def test_the_hash_may_be_upper_case(self, served):
        cache, _, _ = served
        cache.path("ab" * 16).write_bytes(b"RIFFdata")
        response = await routes.comm_endpoint_catchall(_audio_request(("AB" * 16)))
        assert response.status_code == 200

    async def test_a_download_under_the_hash_of_the_lowercased_text_gets_that_lines_file(self, served, caplog):
        cache, release, _ = served
        release.set()
        await routes._handle_turn_response(TurnResponse(tick_id=uuid4(), responses=[
            AgentResponse(agent_id="Lydia", utterance="Well Met, Friend.")]))
        await asyncio.gather(*routes._tts_tasks)
        lowered = audio_key("well met, friend.")
        assert lowered != audio_key("Well Met, Friend.")
        with caplog.at_level("WARNING", logger="falcon.api.routes"):
            response = await asyncio.wait_for(routes.comm_endpoint_catchall(_audio_request(lowered)), 2.0)
        assert response.status_code == 200 and response.body.endswith(b"Well Met, Friend.")
        assert any("LOWERCASED" in r.message for r in caplog.records)

    async def test_a_miss_names_the_recent_lines_so_a_hash_mismatch_can_be_diagnosed(self, served, caplog):
        cache, release, _ = served
        release.set()
        await routes._handle_turn_response(TurnResponse(tick_id=uuid4(), responses=[
            AgentResponse(agent_id="Lydia", utterance="Something said.")]))
        await asyncio.gather(*routes._tts_tasks)
        with caplog.at_level("WARNING", logger="falcon.api.routes"):
            response = await routes.comm_endpoint_catchall(_audio_request("9" * 32))
        assert response.status_code == 404
        assert any("Something said." in r.message and audio_key("Something said.")[:8] in r.message
                   for r in caplog.records)

    async def test_a_file_that_does_not_exist_is_a_404_not_a_hang(self, served):
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_audio_request("0" * 32)), 2.0)
        assert response.status_code == 404 and response.body == b""

    async def test_a_failed_synthesis_is_a_404_for_the_waiting_download(self, served, monkeypatch):
        cache, release, _ = served

        async def failing(npc_name, text, output_path, voicetype=None):
            return None

        monkeypatch.setattr(tts, "synthesize", failing)
        await routes._handle_turn_response(TurnResponse(tick_id=uuid4(), responses=[
            AgentResponse(agent_id="Lydia", utterance="Never made.")]))
        response = await asyncio.wait_for(
            routes.comm_endpoint_catchall(_audio_request(audio_key("Never made."))), 2.0)
        assert response.status_code == 404

    async def test_a_synthesis_that_raises_still_releases_the_download(self, served, monkeypatch):
        async def exploding(npc_name, text, output_path, voicetype=None):
            raise RuntimeError("xVASynth is down")

        monkeypatch.setattr(tts, "synthesize", exploding)
        await routes._handle_turn_response(TurnResponse(tick_id=uuid4(), responses=[
            AgentResponse(agent_id="Lydia", utterance="Boom.")]))
        response = await asyncio.wait_for(routes.comm_endpoint_catchall(_audio_request(audio_key("Boom."))), 2.0)
        assert response.status_code == 404 and not routes._sound_cache.is_pending(audio_key("Boom."))

    async def test_each_line_is_released_as_it_finishes(self, served):
        cache, release, _ = served
        release.set()
        await routes._handle_turn_response(TurnResponse(tick_id=uuid4(), responses=[
            AgentResponse(agent_id="Lydia", utterance="First."), AgentResponse(agent_id="Hulda", utterance="Second.")]))
        await asyncio.gather(*routes._tts_tasks)
        assert not cache.is_pending(audio_key("First.")) and not cache.is_pending(audio_key("Second."))
        assert cache.path(audio_key("First.")).is_file() and cache.path(audio_key("Second.")).is_file()

    async def test_unrecognised_paths_are_logged_at_info(self, served, caplog):
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        request = Request({
            "type": "http", "method": "GET", "path": "/HerikaServer/something/odd.php", "raw_path": b"",
            "query_string": b"", "headers": [], "scheme": "http", "server": ("f", 1), "client": ("c", 1)}, receive)
        with caplog.at_level("INFO", logger="falcon.api.routes"):
            await routes.comm_endpoint_catchall(request)
        assert any("Unrecognised request" in r.message and "odd.php" in r.message for r in caplog.records)

    async def test_the_stale_speech_filter_knows_the_new_line_type(self, served):
        wire = routes.WireText("Lydia|ScriptQueue|Aye.////\r\nLydia|command|Follow@Player\r\n")
        rest = routes._without_dialogue(wire)
        assert str(rest) == "Lydia|command|Follow@Player\r\n"
