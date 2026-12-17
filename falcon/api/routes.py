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

import base64

from fastapi import APIRouter, Request, Response

from shared.constants import PLAYER_INPUT_TYPES

from falcon.src.wire_protocol import parse_event, format_turn_response
from falcon.src import progeny_protocol
from falcon.src.event_parsers import parse_typed_data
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

# Signal for stream-hold: set when a turn response is queued.
# Stream handlers await this instead of returning empty immediately.
_response_ready = asyncio.Event()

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
    global _tick_accumulator
    _tick_accumulator = TickAccumulator(
        interval_seconds=settings.falcon.tick_interval_seconds,
        on_package=_process_tick,
    )
    await _tick_accumulator.start()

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

    For player input events (ginputtext, inputtext, inputtext_s) arriving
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
        # Arm the wait BEFORE the input can leave for Progeny. The timer tick may ship it during
        # the settle wait below, and a turn with nothing to say comes back in milliseconds;
        # clearing after force_tick() could wipe that answer and hang this stream until CHIM's
        # HTTP timeout (CHIM does not poll while the stream is held).
        _response_ready.clear()
        await _tick_accumulator.push(event)

        # The DLL sends this utterance's `_speech` (who the player addressed) a few ms after
        # the input; give it a moment so it rides the same tick instead of the next one.
        settled = await _tick_accumulator.wait_for_player_speech(
            parsed.data, timeout=_SPEECH_SETTLE_SECONDS)
        logger.debug("Player input: matching _speech %s", "arrived" if settled else "not seen")

        # Force immediate tick so Progeny gets the input now
        await _tick_accumulator.force_tick()

        # Await Progeny's response — no artificial timeout.
        # The LLM takes as long as it takes. The only hard cap is a
        # connection-level failure (WebSocket drop, Progeny crash),
        # which surfaces as _response_ready never being set.
        # CHIM's own HTTP timeout provides the outer safety net;
        # CHIM does NOT poll `request` while the stream is held open.
        await _response_ready.wait()

        # Dequeue and return on this connection
        return _dequeue_response()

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
            decoded = base64.b64decode(data_param).decode("utf-8", errors="replace")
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
            decoded = base64.b64decode(b64_part).decode("utf-8", errors="replace")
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

async def _process_tick(package: TickPackage) -> None:
    """Send TickPackage to Progeny via WebSocket. Non-blocking, fire-and-forget.

    Response handling happens asynchronously in _handle_turn_response(),
    called by the WebSocket receive loop when Progeny delivers results.
    The tick loop never stalls.
    """
    try:
        await progeny_protocol.send_tick(package)
    except Exception:
        logger.exception("Failed to send tick package")


async def _handle_turn_response(turn: TurnResponse) -> None:
    """Callback for WebSocket receive loop: process a completed TurnResponse.

    Resolves utterance_key references to inline text via Qdrant, formats
    to CHIM wire protocol, and enqueues for SKSE polling or stream-hold.
    Always signals _response_ready so stream handlers unblock — even for
    empty responses (0 agents scheduled). Otherwise the stream handler
    hangs until timeout when Progeny has no agents to schedule.

    The wire text is queued BEFORE any synthesis and TTS runs afterwards in the
    background: the game never uses the synthesized audio (it goes to a diagnostic
    soundcache folder only), so waiting for it only delayed every line by one
    xVASynth call (about 1.4 to 1.9 s) per utterance in the turn.

    Several frames may arrive for one input. They are handled strictly in arrival
    order. The first non-empty frame releases a held stream; the rest wait in
    _response_queue for the game's `request` polls, one per poll. An EMPTY frame
    releases a held stream too, so a sender must not follow real frames with a
    trailing empty one: it would release the next input's held stream early.
    """
    if not turn.responses:
        logger.debug("Empty turn response from Progeny")
        _response_ready.set()  # Unblock stream handler — empty is still an answer
        return

    try:
        await _resolve_utterance_keys(turn)

        response_dicts = [r.model_dump() for r in turn.responses]

        wire_output = format_turn_response(response_dicts)
        if wire_output:
            _response_queue.append(wire_output)
            logger.info("Turn response queued (%d agents, %d chars):\n%s",
                        len(turn.responses), len(wire_output), wire_output)

        # Falcon-owned TTS per Living Doc "TTS — NPC Voice Output", now off the delivery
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
        _start_tts(response_dicts, voicetypes)
    except Exception:
        logger.exception("Failed to handle turn response")
    finally:
        _response_ready.set()  # Always unblock, even on error


def _start_tts(response_dicts: list[dict], voicetypes: dict[str, str]) -> None:
    """Synthesize a turn's lines in the background (never blocks delivery of the text)."""
    if not any(r.get("utterance") for r in response_dicts):
        return
    task = asyncio.create_task(_synthesize_turn(response_dicts, voicetypes), name="falcon_tts")
    _tts_tasks.add(task)
    task.add_done_callback(_tts_tasks.discard)


async def _synthesize_turn(response_dicts: list[dict], voicetypes: dict[str, str]) -> None:
    """Run xVASynth for one turn. Turns queue on _tts_lock (one voice model is loaded at a time)."""
    async with _tts_lock:
        t_synth = time.perf_counter()
        try:
            tts_results = await tts_service.synthesize_responses(
                response_dicts, voicetypes=voicetypes,
            )
            tts_elapsed_ms = (time.perf_counter() - t_synth) * 1000
            ok_count = sum(1 for v in tts_results.values() if v)
            logger.info(
                "TTS turn complete: %d/%d agents synthesized in %.0fms (voicetypes resolved=%d)",
                ok_count, len(tts_results), tts_elapsed_ms, len(voicetypes),
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("TTS synthesis raised — the text line was already delivered")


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

def _dequeue_response() -> Response:
    """Dequeue the next pending response for SKSE, or return empty."""
    if _response_queue:
        wire_text = _response_queue.popleft()
        logger.debug("Dequeuing response (%d chars, %d remaining)",
                     len(wire_text), len(_response_queue))
        return Response(content=wire_text, media_type="text/plain")
    return _empty()


def _empty() -> Response:
    """Return empty response (SKSE interprets as 'nothing to do')."""
    return Response(content="", media_type="text/plain")


