"""Speech ledger evidence mode: the plugin's audio request and the game's own `_speech` report.

Verified in the game on 2026-12-21: the CHIM plugin fetches a line's audio at the moment it starts to
speak it, never asks for a line it silently skips (combat dialogue off), and reports a spoken line back as
`_speech` about 0.15 s after the audio ends.
"""
from __future__ import annotations

import base64
import wave
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from falcon.api import routes
from falcon.src.speech_audio import SoundCache, audio_key
from falcon.src.speech_ledger import (
    ECHO_DELAY_SECONDS, ECHO_GRACE_SECONDS, FETCH_GRACE_SECONDS, GAP_SECONDS, LineInfo, SpeechLedger,
)
from falcon.src.tick_accumulator import TickAccumulator

T0 = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def ledger(clock):
    # 10 characters a second: a 50-character line is estimated at 5 s.
    return SpeechLedger(clock=clock, wall=lambda: T0, chars_per_second=10.0, evidence=True)


def line(agent: str, text: str | None = None, turn=None) -> LineInfo:
    return LineInfo(turn_id=turn or uuid4(), agent_id=agent, text=text or ("word " * 100)[:49] + ".")


def settle_all(ledger):
    settlements, floor = ledger.poll()
    return settlements, floor


class TestSkippedLines:
    def test_a_line_the_game_never_asked_for_is_never_spoken_not_played(self, ledger, clock):
        ledger.deliver([line("Bryst")])
        clock.now += 5.5  # past its estimated end: the old behaviour would call it played
        assert settle_all(ledger)[0] == []  # still within the grace: the plugin may yet ask for it
        clock.now += FETCH_GRACE_SECONDS - 5.0
        settlements, floor = settle_all(ledger)
        assert [(s.agent_id, s.status, s.fraction) for s in settlements] == [("Bryst", "never_spoken", 0.0)]
        assert floor and floor[-1].free

    def test_the_old_mode_still_assumes_played(self, clock):
        old = SpeechLedger(clock=clock, wall=lambda: T0, chars_per_second=10.0)
        old.deliver([line("Bryst")])
        clock.now += 6.0
        assert [s.status for s in old.poll()[0]] == ["played"]

    def test_an_unfetched_line_past_its_end_when_the_player_speaks_is_never_spoken(self, ledger, clock):
        ledger.deliver([line("Bryst")])
        clock.now += 5.5
        ledger.player_spoke()
        assert [s.status for s in settle_all(ledger)[0]] == ["never_spoken"]

    def test_a_line_whose_audio_is_missing_is_settled_at_once(self, ledger, clock):
        info = line("Bryst")
        ledger.deliver([info])
        clock.now += 0.4
        assert ledger.audio_failed(audio_key(info.text))
        settlements, floor = settle_all(ledger)
        assert [s.status for s in settlements] == ["never_spoken"]
        assert floor[-1].free


class TestFetchedLines:
    def test_playback_starts_when_the_audio_is_served_with_its_real_duration(self, ledger, clock):
        info = line("Bryst")
        ledger.deliver([info])
        clock.now += 0.8  # the plugin asks about a second after taking the line
        assert ledger.audio_served(audio_key(info.text), 2.0)
        pending = ledger._pending[0]
        assert (pending.start, pending.end, pending.basis, pending.fetched) == (100.8, 102.8, "wav", True)

    def test_a_fetched_line_is_played_at_its_end_without_waiting_for_the_echo_for_ever(self, ledger, clock):
        info = line("Bryst")
        ledger.deliver([info])
        ledger.audio_served(audio_key(info.text), 2.0)
        clock.now += 2.0 + ECHO_GRACE_SECONDS - 0.1
        assert settle_all(ledger)[0] == []
        clock.now += 0.2
        settlements, _ = settle_all(ledger)
        assert [(s.status, s.basis) for s in settlements] == [("played", "wav")]

    def test_later_unfetched_lines_are_packed_behind_a_fetched_one(self, ledger, clock):
        first, second = line("Bryst", "First line here."), line("Deem-Ja", "Second line here.")
        ledger.deliver([first, second])
        clock.now += 3.0  # the plugin was slow to ask for the first
        ledger.audio_served(audio_key(first.text), 1.0)
        a, b = ledger._pending
        assert a.end == pytest.approx(clock.now + 1.0)
        assert b.start == pytest.approx(a.end + GAP_SECONDS)

    def test_a_key_nobody_waits_for_does_nothing(self, ledger):
        assert not ledger.audio_served("0" * 32, 1.0)
        assert not ledger.audio_failed("0" * 32)


class TestTheGameReportsTheLine:
    def test_the_echo_settles_played_just_before_it_arrived(self, ledger, clock):
        info = line("Bryst", "Hail, traveler.")
        ledger.deliver([info])
        ledger.audio_served(audio_key(info.text), 0.82)
        clock.now += 0.82 + ECHO_DELAY_SECONDS
        assert ledger.speech_echo("Bryst", "Hail, traveler.")
        settlements, floor = settle_all(ledger)
        (settled,) = settlements
        assert (settled.status, settled.basis, settled.fraction) == ("played", "echo", 1.0)
        assert (settled.settled_at - T0).total_seconds() == pytest.approx(0.82)  # the end of the audio, not when the report arrived
        assert floor[-1].free

    def test_matching_ignores_case_and_punctuation_and_the_speaker_must_be_right(self, ledger):
        ledger.deliver([line("Deem-Ja", "By the Eight!")])
        assert not ledger.speech_echo("Bryst", "By the Eight!")
        assert not ledger.speech_echo("Deem-Ja", "Something else entirely.")
        assert ledger.speech_echo("deem-ja", "by the eight")

    def test_the_players_own_speech_matches_nothing(self, ledger):
        ledger.deliver([line("Bryst", "Hail, traveler.")])
        assert not ledger.speech_echo("Ken", "Hail, traveler.")
        assert ledger.pending_count == 1

    def test_an_echo_for_a_line_already_given_up_on_does_nothing(self, ledger, clock):
        ledger.deliver([line("Bryst", "Draw your steel!")])
        clock.now += 20.0
        assert [s.status for s in settle_all(ledger)[0]] == ["never_spoken"]
        assert not ledger.speech_echo("Bryst", "Draw your steel!")

    def test_two_lines_with_the_same_words_are_reported_in_order(self, ledger):
        ledger.deliver([line("Bryst", "Aye."), line("Bryst", "Aye.")])
        assert ledger.speech_echo("Bryst", "Aye.")
        assert ledger.pending_count == 1


# --- the routes: audio requests and `_speech` events reach the ledger ----------------------------

class FakeRequest:
    def __init__(self, raw: str, path: str = "//comm.php") -> None:
        data = base64.b64encode(raw.encode("utf-8")).decode("ascii")
        self.query_params = {"DATA": data}
        self.url = SimpleNamespace(path=path, query=f"DATA={data}")
        self.headers = {}

    async def body(self) -> bytes:
        return b""


@pytest.fixture
def wired(monkeypatch, tmp_path, clock):
    ledger = SpeechLedger(clock=clock, wall=lambda: T0, chars_per_second=10.0, evidence=True)
    monkeypatch.setattr(routes, "_ledger", ledger)
    monkeypatch.setattr(routes, "_sound_cache", SoundCache(tmp_path))
    monkeypatch.setattr(routes, "_recent_texts", routes._recent_texts.__class__(maxlen=100))
    return ledger


def write_wav(directory, key, seconds):
    with wave.open(str(directory / f"{key}.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00" * int(44100 * seconds))


class TestRoutes:
    async def test_serving_the_audio_starts_the_line(self, wired, tmp_path, clock):
        info = line("Bryst", "Hail, traveler.")
        wired.deliver([info])
        key = audio_key(info.text)
        write_wav(tmp_path, key, 0.5)
        clock.now += 0.3
        response = await routes._serve_audio(f"//soundcache/{key}.wav", key)
        assert response.status_code == 200
        pending = wired._pending[0]
        assert pending.fetched and pending.basis == "wav" and pending.end == pytest.approx(clock.now + 0.5)

    async def test_a_head_request_does_not_count_as_playback(self, wired, tmp_path):
        info = line("Bryst", "Hail, traveler.")
        wired.deliver([info])
        key = audio_key(info.text)
        write_wav(tmp_path, key, 0.5)
        await routes._serve_audio(f"//soundcache/{key}.wav", key, count=False)
        assert not wired._pending[0].fetched

    async def test_a_missing_file_settles_the_line_never_spoken(self, wired, monkeypatch):
        monkeypatch.setattr(routes, "_AUDIO_WAIT_SECONDS", 0.0)
        info = line("Bryst", "Hail, traveler.")
        wired.deliver([info])
        key = audio_key(info.text)
        response = await routes._serve_audio(f"//soundcache/{key}.wav", key)
        assert response.status_code == 404
        assert [s.status for s in wired.poll()[0]] == ["never_spoken"]

    async def test_an_npc_speech_event_confirms_the_line_and_still_rides_the_tick(self, wired, monkeypatch, clock):
        events = []

        async def sink(package):
            events.extend(package.events)

        accumulator = TickAccumulator(interval_seconds=60.0, on_package=sink)
        monkeypatch.setattr(routes, "_tick_accumulator", accumulator)
        wired.deliver([line("Bryst", "Hail, traveler.")])
        payload = ('{"companions":["Bryst","Deem-Ja"],"distance":152.9,"listener":"Ken","location":"outdoors",'
                   '"speaker":"Bryst","speech":"Hail, traveler."}')
        await routes._handle_skse_request(FakeRequest(f"_speech|1|4669554|{payload}"))
        settlements, _ = wired.poll()
        assert [(s.agent_id, s.status, s.basis) for s in settlements] == [("Bryst", "played", "echo")]
        await accumulator.force_tick()
        assert any(e.event_type == "_speech" for e in events)

    async def test_the_players_own_speech_event_settles_nothing(self, wired, monkeypatch):
        async def sink(package):
            return None

        monkeypatch.setattr(routes, "_tick_accumulator", TickAccumulator(interval_seconds=60.0, on_package=sink))
        wired.deliver([line("Bryst", "Hail, traveler.")])
        payload = '{"companions":["Bryst"],"distance":1.0,"listener":"Bryst","location":"x","speaker":"Ken","speech":"Hail, traveler."}'
        await routes._handle_skse_request(FakeRequest(f"_speech|1|4669554|{payload}"))
        assert wired.pending_count == 1
