"""
Falcon API routes.

GET|POST /comm.php — SKSE compatibility endpoint (the main interface)
GET|POST /stt.php  — speech-to-text endpoint (CHIM open mic audio)
GET|POST /vsx.php  — SKVA Synth voice placeholder writer (creates the
                    per-voicetype WAV file that SKSE loads for AI dialogue)
GET      /health   — service health check
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import unquote

import base64
import wave
from typing import Iterable
from uuid import UUID

from fastapi import APIRouter, Request, Response

from shared.constants import PLAYER_INPUT_TYPES

from falcon.src.wire_protocol import parse_event, format_turn_response
from falcon.src import progeny_protocol
from falcon.src.event_parsers import parse_gamedata, parse_mmk_scene, parse_typed_data
from falcon.src.gamedata_dump import GamedataDump
from falcon.src.speech_audio import SOUNDCACHE_URL, SoundCache, audio_key, speech_text
from falcon.src.speech_ledger import LineInfo, SpeechLedger
from falcon.src.tick_accumulator import TickAccumulator
from falcon.src import tts as tts_service
from shared.schemas import TypedEvent, TickPackage, TurnResponse
from shared.constants import COLLECTION_NPC_MEMORIES
from shared.config import settings
from mindcore import qdrant_wrapper

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

# SKSE polls with 'request' events. We queue Progeny results here.
# Lost on restart (acceptable — next turn regenerates).
# Bounded: if SKSE stops polling, don't let memory grow unbounded.
_response_queue: deque[str] = deque(maxlen=64)

# Tick accumulator: initialised in startup(), torn down in shutdown().
_tick_accumulator: Optional[TickAccumulator] = None

class WireText(str):
    """A queued wire string that remembers which generated lines it carries (for the speech ledger)
    and which player input's tick it answers (None for an unsolicited line)."""
    lines: tuple = ()
    answers: Optional[UUID] = None


class _Waiter:
    """A player input whose HTTP stream is held open until Progeny answers THAT input's tick.

    `tick_id` is bound in _process_tick, before the tick leaves for Progeny, so an answer can
    never arrive before its waiter knows what to listen for. `done` is set by _release_tick.
    """

    def __init__(self, event: TypedEvent) -> None:
        self.event = event
        self.tick_id: Optional[UUID] = None
        self.done = asyncio.Event()


# Held player-input streams, oldest first. Each is released by the answer to its own tick: the
# first frame that carries a line, or a final frame (TurnResponse.final); never by a frame for
# another tick, an unsolicited line, or an empty frame that says more is coming.
_waiters: list[_Waiter] = []

# Falcon's estimate of what became of each line handed to the game, and who holds the speech floor
# (see speech_ledger.py). The poll loop turns its output into `settlement` and `floor` frames.
_ledger = SpeechLedger(evidence=True)  # production: the plugin's audio requests and `_speech` reports count
_LEDGER_POLL_SECONDS = 0.2

# Generated WAVs, named by the md5 of the wire text; the CHIM plugin downloads them from
# `<prefix>/soundcache/<md5>.wav` (see speech_audio.py). A download that arrives while its line is still
# being synthesized waits at most this long.
_sound_cache = SoundCache()
_AUDIO_WAIT_SECONDS = 30.0
# The last lines spoken, so a download under a DIFFERENT hash of the same text can still be answered. The
# plugin has an `md5low` next to `md5` and what it lowercases is not known; if it asks for the md5 of the
# lowercased text, the file of that line is served and the log says so.
_recent_texts: deque[str] = deque(maxlen=100)
_KNOWN_PATH_ENDINGS = ("comm.php", "streamv2.php", "stt.php", "gamedata.php", "vsx.php")
_ledger_task: Optional[asyncio.Task] = None
# Full copies of the plugin's /gamedata.php bodies, for reading the real field names (see gamedata_dump.py).
_gamedata_dump = GamedataDump()
_announced_connection = 0
# Settlements that could not be sent (the link was down) wait here and go out after the reconnect.
# A late settlement is harmless: Progeny ignores one for a line it has already given up on.
_unsent_settlements: list = []
_MAX_UNSENT_SETTLEMENTS = 64
_floor_resend = False  # a floor change failed to send: announce the current state on the next pump

# TTS runs after the wire text is queued (see _handle_turn_response). xVASynth holds one voice
# model at a time, so synthesis jobs from successive turns take turns on this lock. The set keeps
# the running tasks referenced (asyncio only holds weak references).
_tts_lock = asyncio.Lock()
_tts_tasks: set[asyncio.Task] = set()

# How long a player's input waits for the DLL's matching `_speech` before the tick that
# triggers the turn is forced (see TickAccumulator.wait_for_player_speech). Small against
# the seconds an LLM turn takes; a typed line with no `_speech` pays all of it.
_SPEECH_SETTLE_SECONDS = 0.25

# Event types whose payload is logged at INFO. The generic log line records only the type,
# which left questions about the DLL's `listener` and conversation events unanswerable
# from the logs.
_PAYLOAD_LOGGED_TYPES = frozenset({"_speech", "infonpc_close", "playerinfo"})


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

async def startup() -> None:
    """Initialise the tick accumulator (called from lifespan in server.py).

    Also probes xVASynth so we know up front whether the TTS pipeline is
    available, rather than failing silently mid-turn.
    """
    global _tick_accumulator, _ledger_task
    _tick_accumulator = TickAccumulator(
        interval_seconds=settings.falcon.tick_interval_seconds,
        on_package=_process_tick,
    )
    await _tick_accumulator.start()
    tts_service.voice_hints = _tick_accumulator.get_npc_traits  # gender/race -> a voice per NPC
    _sound_cache.directory.mkdir(parents=True, exist_ok=True)
    pruned = _sound_cache.prune()
    logger.info("Soundcache: %s (%d old file(s) removed)", _sound_cache.directory, pruned)
    _ledger_task = asyncio.create_task(_ledger_loop(), name="falcon_speech_ledger")

    # xVASynth health probe — non-fatal. A miss here means dialogue will
    # still be delivered as text but no audio will be generated.
    try:
        ok = await tts_service.health_check()
        if ok:
            logger.info("xVASynth health: OK (%s)", tts_service.XVASYNTH_URL)
        else:
            logger.warning(
                "xVASynth health: UNREACHABLE (%s) — TTS will be skipped per turn",
                tts_service.XVASYNTH_URL,
            )
    except Exception:
        logger.exception("xVASynth health probe raised")


async def shutdown() -> None:
    """Shut down the tick accumulator (called from lifespan in server.py)."""
    if _ledger_task is not None:
        _ledger_task.cancel()
        await asyncio.gather(_ledger_task, return_exceptions=True)
    if _tick_accumulator is not None:
        await _tick_accumulator.stop()
    for task in list(_tts_tasks):
        task.cancel()
    if _tts_tasks:
        await asyncio.gather(*list(_tts_tasks), return_exceptions=True)


# ---------------------------------------------------------------------------
# SKSE compatibility endpoint
# ---------------------------------------------------------------------------

@router.get("/health")
async def health():
    """Health check — Falcon service status. Registered before catch-all."""
    active_npcs = _tick_accumulator.get_active_npc_count() if _tick_accumulator else 0
    return {
        "status": "ok",
        "service": "falcon",
        "progeny_ws": settings.progeny.ws_url,
        "ws_connected": progeny_protocol._ws is not None,
        "queue_depth": len(_response_queue),
        "active_npcs": active_npcs,
        "tick_interval_s": settings.falcon.tick_interval_seconds,
        "held_streams": len(_waiters),
        "floor_free": _ledger.floor_free,
        "scene_age_s": (None if _tick_accumulator is None else _tick_accumulator.get_scene_age()),
    }


@router.api_route("/comm.php", methods=["GET", "POST"])
async def comm_endpoint(request: Request) -> Response:
    """
    SKSE compatibility endpoint.

    The DLL sends base64-encoded data as GET query params:
        GET /comm.php?DATA=<base64>&profile=<name>
    Also accepts POST for forward compatibility and testing.
    """
    return await _handle_skse_request(request)


@router.api_route("/vsx.php", methods=["GET", "POST"])
async def vsx_endpoint(request: Request) -> Response:
    """CHIM SKVA Synth voice placeholder writer.

    SKVA's `sendAllVoices()` POSTs each NPC's vanilla voice sample at
    session init with query params (`codename=<NPC>`, `oname=<vanilla
    Bethesda voice path>`) and the audio in a multipart body. We:

      1. Extract voicetype from `oname` (e.g. "maleeventoned").
      2. Save the multipart audio to the SKSE replacement path at
         `<AIAGENT_VOICE_DIR>/<voicetype>/<voicetype>.wav` so the file
         exists for SKSE to load when AIAgent.esp dialogue triggers.
      3. Register `npc_name → voicetype` with the tick accumulator so
         later TTS turns know which placeholder path to overwrite.

    On subsequent LLM turns, tts.py overwrites the same placeholder with
    synthesized audio.
    """
    query = dict(request.query_params)
    codename = query.get("codename", "").strip()
    oname = query.get("oname", "").strip()
    content_type = request.headers.get("content-type", "")
    body_len = int(request.headers.get("content-length", 0) or 0)

    voicetype = tts_service.extract_voicetype_from_oname(oname)
    if not voicetype:
        logger.warning(
            "vsx: cannot extract voicetype — oname=%r codename=%r",
            oname, codename,
        )
        return _empty()

    # DISABLED: previously wrote the multipart audio body to
    # AIAgent.esp/<voicetype>/<voicetype>.wav. That broke CHIM's own canned
    # dialogue audio (NPCs lip-sync but produce silence) without enabling
    # LLM dialogue playback. The placeholder mechanism is wrong; pivoting.
    #
    # We keep voicetype registration since the npc->voicetype mapping is
    # still useful for any future delivery path (voicetype-aware xVASynth
    # model selection, etc.).
    logger.info(
        "vsx: SKVA upload (write disabled) — codename=%s voicetype=%s "
        "content-type=%s bytes=%d",
        codename or "?", voicetype, content_type, body_len,
    )

    if codename and _tick_accumulator is not None:
        await _tick_accumulator.register_voicetype(codename, voicetype)

    return _empty()


@router.api_route("/stt.php", methods=["GET", "POST"])
async def stt_endpoint(request: Request) -> Response:
    """
    Speech-to-text endpoint for CHIM open mic.

    CHIM may send audio as raw POST body or as multipart form upload.
    Returns transcribed text as plain text (what CHIM expects).
    """
    from falcon.src.stt import transcribe

    content_type = request.headers.get("content-type", "")
    logger.info("STT request: content-type=%s", content_type)

    audio_bytes = None

    # Try multipart form upload first (CHIM's HTTPUploader likely uses this)
    if "multipart" in content_type:
        form = await request.form()
        for key in form:
            upload = form[key]
            if hasattr(upload, "read"):
                audio_bytes = await upload.read()
                logger.info("STT: extracted %d bytes from multipart field '%s'", len(audio_bytes), key)
                break

    # Fall back to raw body
    if audio_bytes is None:
        audio_bytes = await request.body()
        if audio_bytes:
            logger.info("STT: using raw body (%d bytes)", len(audio_bytes))

    if not audio_bytes:
        logger.warning("STT: no audio data in request")
        return Response(content="", media_type="text/plain")

    try:
        text = transcribe(audio_bytes)
        logger.info("STT result: '%s' (%d bytes audio)", text[:80], len(audio_bytes))
        return Response(content=text, media_type="text/plain")
    except Exception:
        logger.exception("STT transcription failed")
        return Response(content="", media_type="text/plain")


@router.api_route("/{path:path}", methods=["GET", "POST"])
async def comm_endpoint_catchall(request: Request) -> Response:
    """Catch-all for CHIM DLL paths (gamedata.php, streamv2.php, etc.).

    For player input events (ginputtext, ginputtext_s, inputtext, inputtext_s) arriving
    on stream paths, holds the connection open until Progeny responds
    rather than returning empty. This is how CHIM expects stream dialogue
    to work — the response comes back on the same HTTP connection.

    Catch-all hits are logged at DEBUG (every SKSE poll lands here, so INFO
    is too loud). The SKVA tripwire (`/vsx.php`) has its own dedicated route
    above and logs at WARN — that's the signal we still want surfaced.
    """
    request_path = request.url.path
    body_len = int(request.headers.get("content-length", 0) or 0)
    logger.debug(
        "Catchall: path=%s method=%s content-type=%s bytes=%d",
        request_path,
        request.method,
        request.headers.get("content-type", ""),
        body_len,
    )
    audio = SOUNDCACHE_URL.search(request_path)
    if audio is not None and request.method in ("GET", "HEAD"):
        return await _serve_audio(request_path, audio.group(1).lower(), count=request.method == "GET")
    if request_path.endswith("gamedata.php"):
        # Structured actor state (equipment, stats, inventory, spells, furniture) as a JSON body, not a wire event.
        body = (await request.body()).decode("utf-8", errors="replace")
        updates = parse_gamedata(body)
        if not updates:
            logger.warning("gamedata.php: unusable body: %.120s", body)
        else:
            await asyncio.to_thread(_gamedata_dump.record, body, updates)
            if _tick_accumulator is not None:
                _tick_accumulator.update_actor_data(updates)
        return _empty()
    if not request_path.endswith(_KNOWN_PATH_ENDINGS):
        # The plugin's URLs are not all known; whatever it asks for that nothing handles must be visible.
        logger.info("Unrecognised request: %s %s", request.method, request_path)

    raw_body = await _decode_skse_request(request)
    parsed = parse_event(raw_body)

    if parsed is None:
        return _empty()

    # For player input on stream paths: push, force tick, await response
    if parsed.event_type in PLAYER_INPUT_TYPES and _tick_accumulator is not None:
        request_profile = request.query_params.get("profile")
        logger.info("Stream player input: path=%s type=%s profile=%s data=%.80s",
                    request_path, parsed.event_type, request_profile, parsed.data)

        event = TypedEvent(
            event_type=parsed.event_type,
            local_ts=datetime.now(timezone.utc).isoformat(),
            game_ts=parsed.game_ts,
            raw_data=parsed.data,
            parsed_data=parse_typed_data(parsed.event_type, parsed.data),
            request_profile=request_profile,
            request_path=request_path,
        )
        # The player speaking supersedes queued speech and cuts off whatever is playing.
        _player_spoke()
        # Register for the answer to THIS input's tick BEFORE the input can leave: the tick that
        # carries it is bound to the waiter in _process_tick, so a reply (an empty turn comes back
        # in milliseconds) can never be missed, and a reply for some other tick never releases it.
        waiter = _Waiter(event)
        _waiters.append(waiter)
        try:
            await _tick_accumulator.push(event)

            # The DLL sends this utterance's `_speech` (who the player addressed) a few ms after
            # the input; give it a moment so it rides the same tick instead of the next one.
            settled = await _tick_accumulator.wait_for_player_speech(
                parsed.data, timeout=_SPEECH_SETTLE_SECONDS)
            logger.debug("Player input: matching _speech %s", "arrived" if settled else "not seen")

            # Force immediate tick so Progeny gets the input now
            await _tick_accumulator.force_tick()

            # Await Progeny's answer to this tick: no artificial timeout. The LLM takes as long
            # as it takes. The ways out are an answer, a failed send (_process_tick) and a
            # dropped Progeny link (_handle_disconnect). CHIM's own HTTP timeout is the outer
            # safety net; CHIM does NOT poll `request` while the stream is held open.
            await waiter.done.wait()
        finally:
            if waiter in _waiters:
                _waiters.remove(waiter)

        # Return on this connection the line that answers THIS input, not whatever is oldest in
        # the queue (an unsolicited line may have been queued first).
        return _dequeue_response(prefer=waiter.tick_id)

    # All other events: normal fire-and-forget path
    return await _handle_skse_request(request)


async def _handle_skse_request(request: Request) -> Response:
    """Shared SKSE request handler for all comm endpoints."""
    request_profile = request.query_params.get("profile")
    request_path = request.url.path
    raw_body = await _decode_skse_request(request)
    parsed = parse_event(raw_body)

    if parsed is None:
        return _empty()

    # The scene poller (papyrus/MMKSetBehavior.psc) reports every couple of seconds. It is data for
    # Progeny's geometry, not an event: it is kept as the latest snapshot and stamped on ticks, and
    # never queued as an event (an unrouted event would become prompt text).
    scene_payload = _scene_payload(parsed)
    if scene_payload is not None:
        snapshot = parse_mmk_scene(scene_payload)
        if snapshot is not None and _tick_accumulator is not None:
            if _tick_accumulator.update_scene(snapshot):
                await _tick_accumulator.note_player_sex(snapshot["player"].get("sex"))
        return _empty()

    if parsed.event_type in PLAYER_INPUT_TYPES:
        _player_spoke()

    # Diagnostic: log every non-polling event at INFO so addnpc/init visibility
    # is guaranteed regardless of log level.  request events are too frequent.
    if parsed.event_type != "request":
        logger.info("SKSE event: path=%s type=%s game_ts=%.1f session=%s profile=%s",
                    request_path, parsed.event_type, parsed.game_ts,
                    parsed.is_session, request_profile)
        if parsed.event_type in _PAYLOAD_LOGGED_TYPES:
            logger.info("SKSE payload: %s %.400s", parsed.event_type, parsed.data)
    else:
        logger.debug("SKSE poll: request")

    # --- SKSE polling for response ---
    if parsed.event_type == "request":
        return _dequeue_response()

    # --- Chat target not found (Falcon-local) ---
    if parsed.event_type == "chatnf":
        logger.warning("SKSE: NPC not found — %s", parsed.data[:80])
        return _empty()

    # --- Just-say: queue wire output for SKSE polling (also the in-game command probe) ---
    # parse_event strips the payload's trailing CRLF; every line the game normally gets is
    # CRLF-terminated (format_turn_response), so restore it rather than queue a bare last line.
    if parsed.event_type == "just_say":
        if parsed.data:
            _response_queue.append(parsed.data.rstrip("\r\n") + "\r\n")
        return _empty()

    # --- Session lifecycle ---
    if parsed.is_session:
        if parsed.event_type in ("init", "wipe", "playerdied"):
            if _tick_accumulator is not None:
                await _tick_accumulator.clear_npcs()
            _purge_stale_speech("session reset")
            _ledger.reset()
            logger.info("Session reset (%s) — NPC registry cleared", parsed.event_type)
        else:
            logger.info("Session signal: %s", parsed.event_type)
        # Forward session events to tick accumulator so Progeny gets
        # visibility into session boundaries (rollback, diary, Dragon Break).
        if _tick_accumulator is not None:
            event = TypedEvent(
                event_type=parsed.event_type,
                local_ts=datetime.now(timezone.utc).isoformat(),
                game_ts=parsed.game_ts,
                raw_data=parsed.data,
                parsed_data=None,
                request_profile=request_profile,
                request_path=request_path,
            )
            await _tick_accumulator.push(event)
        return _empty()

    # --- All other events: decode structure, push to tick accumulator ---
    if _tick_accumulator is not None:
        parsed_data = parse_typed_data(parsed.event_type, parsed.data)

        # Diagnostic: log addnpc parse results at INFO level
        if parsed.event_type.startswith("addnpc"):
            npc_name = parsed_data.get("name") if parsed_data else None
            logger.info("ADDNPC arrived: path=%s type=%s parsed=%s name=%s profile=%s data=%.120s",
                        request_path, parsed.event_type, parsed_data is not None,
                        npc_name, request_profile, parsed.data)

        if parsed.event_type == "_speech" and parsed_data:
            # The game reports an NPC's line as spoken, about 0.15 s after its audio ended: ground truth
            # for the ledger (the player's own `_speech` matches no generated line and does nothing).
            if _ledger.speech_echo(str(parsed_data.get("speaker") or ""), str(parsed_data.get("speech") or "")):
                logger.info("Line confirmed spoken by the game: %s", str(parsed_data.get("speaker")))

        event = TypedEvent(
            event_type=parsed.event_type,
            local_ts=datetime.now(timezone.utc).isoformat(),
            game_ts=parsed.game_ts,
            raw_data=parsed.data,
            parsed_data=parsed_data,
            request_profile=request_profile,
            request_path=request_path,
        )
        await _tick_accumulator.push(event)
    else:
        logger.warning("TickAccumulator not initialised — dropping %s event",
                       parsed.event_type)

    return _empty()


# ---------------------------------------------------------------------------
# SKSE request decoding
# ---------------------------------------------------------------------------

def _decode_b64_query(value: str) -> str:
    """Decode the base64 the DLL puts in the query string.

    The DLL does not percent-encode it, so a literal `+` arrives as a space after the query string is
    decoded. Python's lenient b64decode silently DROPS spaces, which shifts every byte after the first
    one (garbled text, sometimes with no error at all: seen 2026-12-24, scene reports with a corrupt
    player record). Base64 has no spaces, so any space is a `+`. Missing `=` padding is restored.
    """
    value = value.strip("\r\n").replace(" ", "+")  # not .strip(): a trailing space is a trailing `+`
    value += "=" * (-len(value) % 4)
    return base64.b64decode(value).decode("utf-8", errors="replace")


async def _decode_skse_request(request: Request) -> str:
    """
    Decode SKSE wire data from the HTTP request.

    The DLL sends data as base64 in the query string:
        GET/POST ...?DATA=<base64>&profile=<name>

    Falls back to raw POST body for testing and forward compatibility.
    """
    # Primary: base64-encoded DATA in query string (what the DLL sends)
    data_param = request.query_params.get("DATA") or request.query_params.get("data")
    if data_param:
        try:
            decoded = _decode_b64_query(data_param)
            logger.debug("Decoded base64 DATA from query string (%d bytes)", len(decoded))
            return decoded
        except Exception as exc:
            logger.warning("Failed to base64-decode DATA param: %s", exc)

    # Fallback: check if the full query string is DATA=<base64> without proper parsing
    # (some HTTP clients mangle query params with + chars in base64)
    raw_qs = str(request.url.query)
    if raw_qs.upper().startswith("DATA="):
        # Strip "DATA=" prefix, take up to first & if present
        b64_part = raw_qs[5:]
        amp_pos = b64_part.find("&")
        if amp_pos >= 0:
            b64_part = b64_part[:amp_pos]
        try:
            decoded = _decode_b64_query(unquote(b64_part))
            logger.debug("Decoded base64 from raw query string (%d bytes)", len(decoded))
            return decoded
        except Exception as exc:
            logger.warning("Failed to base64-decode raw query string: %s", exc)

    # Fallback: raw POST body (for testing and forward compatibility)
    body = (await request.body()).decode("utf-8", errors="replace")
    if body:
        logger.debug("Using raw POST body (%d bytes)", len(body))
    return body



# ---------------------------------------------------------------------------
# Tick processing
# ---------------------------------------------------------------------------

def _scene_payload(parsed) -> Optional[str]:
    """The body of an `mmk_scene` report, or None for any other event.

    The Papyrus poller sends it as a `setconf` (`mmk_scene@<payload>`), a transport that is known to
    work; a bare `mmk_scene` event is accepted too.
    """
    if parsed.event_type == "mmk_scene":
        return parsed.data
    if parsed.event_type == "setconf" and parsed.data.startswith("mmk_scene@"):
        return parsed.data[len("mmk_scene@"):]
    return None


async def _serve_audio(request_path: str, key: str, count: bool = True) -> Response:
    """The WAV the plugin asked for, waiting for its synthesis if that is still running."""
    pending = _sound_cache.is_pending(key)
    logger.info("Audio request: %s (key %s, %s)", request_path, key, "synthesis pending" if pending else "not pending")
    path = await _sound_cache.get(key, _AUDIO_WAIT_SECONDS)
    if path is None:
        # Not a name we know: is it another hash of a line we spoke recently (the lowercased text)?
        for text in reversed(_recent_texts):
            if key == audio_key(text.lower()):
                logger.warning("Audio request %s is the md5 of the LOWERCASED text %r; serving that line's file", key, text)
                key = audio_key(text)
                path = await _sound_cache.get(key, _AUDIO_WAIT_SECONDS)
                break
    if path is None:
        logger.warning("Audio request for %s: no such file in %s (recent lines: %s)", key, _sound_cache.directory,
                       "; ".join(f"{audio_key(x)[:8]}={x[:24]!r}" for x in list(_recent_texts)[-3:]) or "none")
        if count:
            _ledger.audio_failed(key)  # asked for and not there: that line cannot be heard
        return Response(content=b"", status_code=404, media_type="text/plain")
    data = await asyncio.to_thread(path.read_bytes)
    logger.info("Audio served: %s (%d bytes)", key, len(data))
    if count:
        # The plugin speaks a line the moment it has its audio: that is when it started.
        _ledger.audio_served(key, _wav_seconds(str(path)))
    return Response(content=data, media_type="audio/x-wav")


def _without_dialogue(wire: str) -> Optional[WireText]:
    """The wire text with its spoken lines removed (commands and dial changes stay), or None if nothing is left.

    A line is `agent|type|payload` (CRLF-terminated). A segment that does not look like one is the
    continuation of a dialogue text that held a line break, and goes with the line before it.
    """
    kept: list[str] = []
    dropping = False
    for segment in (s for s in str(wire).split("\r\n") if s):
        parts = segment.split("|", 2)
        if len(parts) < 3:
            if not dropping:
                kept.append(segment)
            continue
        dropping = parts[1] in ("dialogue", "ScriptQueue")
        if not dropping:
            kept.append(segment)
    if not kept:
        return None
    rest = WireText("\r\n".join(kept) + "\r\n")
    rest.answers = getattr(wire, "answers", None)
    return rest


def _purge_stale_speech(reason: str) -> int:
    """Drop generated speech that is queued but has not been taken by the game. Returns the lines dropped.

    When the player speaks (or the session resets) what NPCs were about to say is stale: it answered or
    followed something the player has now talked over, and playing it late would be wrong. The spoken
    lines go; commands and dial changes in the same bundle stay (an order to attack is not stale chatter),
    and so do `just_say` probes. Each dropped line is reported to Progeny as `never_spoken`, so it knows
    for certain the line was not said (not merely that its fate is unknown).
    """
    dropped: list[LineInfo] = []
    kept: list[str] = []
    for wire in _response_queue:
        lines = getattr(wire, "lines", ())
        if not lines:
            kept.append(wire)
            continue
        dropped.extend(lines)
        remaining = _without_dialogue(wire)
        if remaining is not None:
            kept.append(remaining)
    if dropped:
        _response_queue.clear()
        _response_queue.extend(kept)
        _ledger.discard(dropped)
        logger.info("Dropped %d queued line(s) not yet taken by the game (%s)", len(dropped), reason)
    return len(dropped)


def _player_spoke() -> None:
    """The player started talking."""
    _purge_stale_speech("player spoke")
    _ledger.player_spoke()


def _release_tick(tick_id: UUID) -> None:
    """Release every held input stream whose tick this is."""
    for waiter in _waiters:
        if waiter.tick_id == tick_id:
            waiter.done.set()


def _release_all() -> None:
    for waiter in _waiters:
        waiter.done.set()


async def _process_tick(package: TickPackage) -> None:
    """Send TickPackage to Progeny via WebSocket. Non-blocking, fire-and-forget.

    Response handling happens asynchronously in _handle_turn_response(),
    called by the WebSocket receive loop when Progeny delivers results.
    The tick loop never stalls.
    """
    # Bind each held input to the tick that carries it BEFORE the tick leaves.
    for waiter in _waiters:
        if waiter.tick_id is None and any(event is waiter.event for event in package.events):
            waiter.tick_id = package.tick_id
    sent = False
    try:
        sent = await progeny_protocol.send_tick(package)
    except Exception:
        logger.exception("Failed to send tick package")
    if not sent:
        _release_tick(package.tick_id)  # no answer can come: do not hold the game's stream for one


async def _handle_disconnect() -> None:
    """The Progeny link dropped: any answer still owed is lost, so let the held streams go."""
    if _waiters:
        logger.warning("Progeny link lost with %d input stream(s) held - releasing them", len(_waiters))
    _release_all()


async def _handle_turn_response(turn: TurnResponse) -> None:
    """Callback for WebSocket receive loop: an answer to a player input (a `turn_response` frame).

    Resolves utterance_key references to inline text via Qdrant, formats to CHIM wire protocol and
    enqueues for SKSE polling or stream-hold. It releases the held stream of the tick it answers,
    and only that one: on the first frame that carries a line, or on a frame marked `final` (the
    default, so an empty single-frame turn still releases it when nobody has anything to say).
    A frame with `final=False` and no line never releases it.

    The wire text is queued BEFORE any synthesis and TTS runs afterwards in the
    background: the game never uses the synthesized audio (it goes to a diagnostic
    soundcache folder only), so waiting for it only delayed every line by one
    xVASynth call (about 1.4 to 1.9 s) per utterance in the turn.

    Several frames may arrive for one input. They are handled strictly in arrival
    order; the first one with a line rides the held stream and the rest wait in
    _response_queue for the game's `request` polls, one per poll.
    """
    await _accept_turn(turn, answers_input=True)


async def _handle_unsolicited(turn: TurnResponse) -> None:
    """Callback for an `unsolicited` frame: a line Progeny generated on its own.

    Queued for the game like any other and tracked by the speech ledger, but it answers no input,
    so it never releases a held stream (and the game only polls once that stream has returned).
    """
    await _accept_turn(turn, answers_input=False)


async def _accept_turn(turn: TurnResponse, answers_input: bool) -> None:
    try:
        if turn.responses:
            await _resolve_utterance_keys(turn)

            response_dicts = [r.model_dump() for r in turn.responses]
            # The text that goes on the wire is also what the audio is keyed by (md5), so settle it once here.
            for r in response_dicts:
                r["utterance"] = speech_text(r.get("utterance") or "") or None
            audio_keys = [audio_key(r["utterance"]) for r in response_dicts if r.get("utterance")]
            _recent_texts.extend(r["utterance"] for r in response_dicts if r.get("utterance"))
            for key in audio_keys:
                _sound_cache.expect(key)  # a download that comes before the synthesis waits for it

            wire_output = format_turn_response(response_dicts)
            if wire_output:
                wire = WireText(wire_output)
                wire.answers = turn.tick_id if answers_input else None
                wire.lines = tuple(
                    LineInfo(turn_id=turn.turn_id, agent_id=r["agent_id"], text=r["utterance"],
                             utterance_key=r.get("utterance_key"))
                    for r in response_dicts if r.get("utterance")
                )
                _response_queue.append(wire)
                logger.info("Turn response queued (%d agents, %d chars%s):\n%s",
                            len(turn.responses), len(wire_output),
                            "" if answers_input else ", unsolicited", wire_output)

            # Falcon-owned TTS per Living Doc "TTS - NPC Voice Output", now off the delivery
            # path. Resolve each agent's voicetype from the tick accumulator (populated by
            # SKVA's /vsx.php POSTs at session init) for the diagnostic WAV names. Failures
            # are non-fatal: the text line has already been queued.
            voicetypes: dict[str, str] = {}
            if _tick_accumulator is not None:
                for r in response_dicts:
                    agent = r.get("agent_id")
                    if not agent:
                        continue
                    vt = _tick_accumulator.get_voicetype(agent)
                    if vt:
                        voicetypes[agent] = vt
            _start_tts(response_dicts, voicetypes, turn.turn_id, audio_keys)
        else:
            logger.debug("Empty turn response from Progeny (final=%s)", turn.final)
    except Exception:
        logger.exception("Failed to handle turn response")
    finally:
        if answers_input and (turn.responses or turn.final):
            _release_tick(turn.tick_id)  # Always unblock, even on error


def _start_tts(response_dicts: list[dict], voicetypes: dict[str, str], turn_id: Optional[UUID] = None,
               audio_keys: Iterable[str] = ()) -> None:
    """Synthesize a turn's lines in the background (never blocks delivery of the text)."""
    if not any(r.get("utterance") for r in response_dicts):
        return
    task = asyncio.create_task(_synthesize_turn(response_dicts, voicetypes, turn_id, audio_keys), name="falcon_tts")
    _tts_tasks.add(task)
    task.add_done_callback(_tts_tasks.discard)


def _wav_seconds(path: str) -> Optional[float]:
    """Duration of a WAV from its header, or None if it cannot be read."""
    try:
        with wave.open(path, "rb") as wf:
            rate = wf.getframerate()
            return wf.getnframes() / rate if rate else None
    except (wave.Error, OSError, EOFError):
        return None


async def _synthesize_turn(response_dicts: list[dict], voicetypes: dict[str, str],
                           turn_id: Optional[UUID] = None, audio_keys: Iterable[str] = ()) -> None:
    """Run xVASynth for one turn. Turns queue on _tts_lock (one voice model is loaded at a time).

    Each line releases the download waiting for it as soon as it is done; whatever happens, every key of
    the turn is released at the end (a failed synthesis means a 404 for the plugin, never a hang).
    """
    keys = list(audio_keys)
    try:
        async with _tts_lock:
            await _run_synthesis(response_dicts, voicetypes, turn_id)
    finally:
        for key in keys:
            _sound_cache.done(key)


async def _run_synthesis(response_dicts: list[dict], voicetypes: dict[str, str], turn_id: Optional[UUID]) -> None:
    """One turn through xVASynth (the caller holds the lock). Never raises except on cancellation."""
    t_synth = time.perf_counter()
    try:
        tts_results = await tts_service.synthesize_responses(
            response_dicts, voicetypes=voicetypes, on_line=lambda key, path: _sound_cache.done(key),
        )
        tts_elapsed_ms = (time.perf_counter() - t_synth) * 1000
        ok_count = sum(1 for v in tts_results.values() if v)
        logger.info(
            "TTS turn complete: %d/%d agents synthesized in %.0fms (voicetypes resolved=%d)",
            ok_count, len(tts_results), tts_elapsed_ms, len(voicetypes),
        )
        if turn_id is not None:
            # A real duration beats the characters-per-second estimate, if the line has not
            # finished by now (the ledger ignores lines it has already settled).
            for agent_id, path in tts_results.items():
                seconds = _wav_seconds(path) if path else None
                if seconds:
                    _ledger.set_wav_seconds(turn_id, agent_id, seconds)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("TTS synthesis raised - the text line was already delivered")


# ---------------------------------------------------------------------------
# Speech ledger -> Progeny (settlement and floor frames)
# ---------------------------------------------------------------------------

async def _ledger_loop() -> None:
    """Every fraction of a second: settle lines whose estimated end has passed, tell Progeny."""
    while True:
        await asyncio.sleep(_LEDGER_POLL_SECONDS)
        try:
            await _pump_ledger()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Speech ledger pump failed")


async def _pump_ledger() -> None:
    """Send the ledger's settlements and floor changes. After a (re)connect, announce the floor again.

    Settlements that cannot be sent (link down) are kept, up to a limit, and go out after the
    reconnect. A floor change that cannot be sent is not replayed; the CURRENT state is announced on
    the next pump instead, which is all a consumer needs.
    """
    global _announced_connection, _floor_resend
    settlements, floor_changes = _ledger.poll()
    connected = progeny_protocol._ws is not None
    if connected and progeny_protocol.connect_count != _announced_connection:
        _announced_connection = progeny_protocol.connect_count
        floor_changes = [_ledger.floor()]  # the current state supersedes any older change
        if _tick_accumulator is not None:
            _tick_accumulator.mark_actor_data_dirty()  # a reconnected Progeny has none of it
        _floor_resend = False
    elif connected and _floor_resend and not floor_changes:
        floor_changes = [_ledger.floor()]
        _floor_resend = False

    outgoing = _unsent_settlements + settlements
    _unsent_settlements.clear()
    for i, settlement in enumerate(outgoing):
        if not await progeny_protocol.send_frame("settlement", settlement.model_dump(mode="json")):
            _unsent_settlements.extend(outgoing[i:])
            del _unsent_settlements[:-_MAX_UNSENT_SETTLEMENTS]
            break
    for change in floor_changes:
        if not await progeny_protocol.send_frame("floor", change.model_dump(mode="json")):
            _floor_resend = True
            break


async def _resolve_utterance_keys(turn: TurnResponse) -> None:
    """Resolve utterance_key → inline utterance text via Qdrant read.

    For each AgentResponse that has utterance_key but no utterance,
    read the text from Qdrant and set it inline. Wire formatting
    only sees utterance text — keys are transparent at this layer.
    """
    from falcon.api.server import qdrant_client
    if qdrant_client is None:
        return

    for resp in turn.responses:
        if resp.utterance_key and not resp.utterance:
            text = await qdrant_wrapper.read_text(
                qdrant_client, COLLECTION_NPC_MEMORIES, resp.utterance_key,
            )
            if text:
                resp.utterance = text
            else:
                logger.warning(
                    "Failed to resolve utterance_key %s for %s",
                    resp.utterance_key, resp.agent_id,
                )


# ---------------------------------------------------------------------------
# Response queue management
# ---------------------------------------------------------------------------

def _dequeue_response(prefer: Optional[UUID] = None) -> Response:
    """Dequeue the next pending response for SKSE, or return empty.

    `prefer` is a tick id: the oldest entry that answers that tick goes first, else the oldest entry.
    """
    if _response_queue:
        index = 0
        if prefer is not None:
            index = next((i for i, w in enumerate(_response_queue)
                          if getattr(w, "answers", None) == prefer), 0)
        wire_text = _response_queue[index]
        del _response_queue[index]
        logger.debug("Dequeuing response (%d chars, %d remaining)",
                     len(wire_text), len(_response_queue))
        lines = getattr(wire_text, "lines", ())
        if lines:
            _ledger.deliver(list(lines))  # the game has the text now: it is (estimated to be) speaking
        return Response(content=wire_text, media_type="text/plain")
    return _empty()


def _empty() -> Response:
    """Return empty response (SKSE interprets as 'nothing to do')."""
    return Response(content="", media_type="text/plain")


