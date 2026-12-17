"""
Falcon ↔ Progeny WebSocket client.

Persistent bidirectional channel: Falcon sends tick frames, Progeny
sends back ack/turn_response frames asynchronously. The tick loop
never blocks on Progeny — send_tick() is fire-and-forget.

Auto-reconnects with exponential backoff on disconnect. NPCs continue
on engine AI while disconnected (graceful degradation).
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Awaitable, Callable, Optional

import websockets
from websockets.asyncio.client import ClientConnection

from shared.schemas import TickPackage, TurnResponse
from shared.config import settings

logger = logging.getLogger(__name__)

# Module-level state
_ws: Optional[ClientConnection] = None
_receive_task: Optional[asyncio.Task] = None
_reconnect_task: Optional[asyncio.Task] = None
_on_turn_response: Optional[Callable[[TurnResponse], Awaitable[None]]] = None
_on_unsolicited: Optional[Callable[[TurnResponse], Awaitable[None]]] = None
_on_disconnect: Optional[Callable[[], Awaitable[None]]] = None
_closing = False
# Counts successful connections; the speech-floor loop re-announces its state when it changes.
connect_count = 0

# Reconnect parameters
_BASE_BACKOFF = 1.0
_MAX_BACKOFF = 30.0


async def connect(
    on_turn_response: Callable[[TurnResponse], Awaitable[None]],
    on_unsolicited: Optional[Callable[[TurnResponse], Awaitable[None]]] = None,
    on_disconnect: Optional[Callable[[], Awaitable[None]]] = None,
) -> None:
    """Establish WebSocket to Progeny and start the receive loop.

    Args:
        on_turn_response: async callback invoked when Progeny delivers a
            TurnResponse frame (an answer to a player input). Falcon's routes.py
            provides this to resolve utterance keys, format wire output, and
            enqueue for SKSE.
        on_unsolicited: callback for `unsolicited` frames: a line Progeny
            generated on its own (nobody spoke to it). Queued for the game like
            any other, but it never releases a held input stream.
        on_disconnect: callback run when the link drops, so a player input held
            open for an answer that can no longer come is released.
    """
    global _on_turn_response, _on_unsolicited, _on_disconnect, _closing
    _on_turn_response = on_turn_response
    _on_unsolicited = on_unsolicited
    _on_disconnect = on_disconnect
    _closing = False
    await _establish_connection()


async def _establish_connection() -> None:
    """Open the WebSocket and start the background receive loop."""
    global _ws, _receive_task, connect_count

    url = settings.progeny.ws_url
    try:
        _ws = await websockets.connect(url, ping_interval=30, ping_timeout=60)
        connect_count += 1
        logger.info("Connected to Progeny WebSocket at %s", url)
        _receive_task = asyncio.create_task(
            _receive_loop(), name="progeny_ws_receive"
        )
    except (OSError, websockets.exceptions.WebSocketException) as exc:
        logger.warning("Progeny WebSocket connect failed (%s) — will retry", exc)
        _ws = None
        _schedule_reconnect()


async def send_frame(frame_type: str, data: dict) -> bool:
    """Send one JSON frame to Progeny. True if it went out, False if it was dropped.

    Frames Falcon sends: `tick` (a TickPackage), `settlement` (a LineSettlement) and `floor`
    (a FloorState). A dropped frame is not retried: ticks degrade gracefully (NPCs continue on
    engine AI) and the floor state is re-announced after the next reconnect.
    """
    if _ws is None:
        logger.debug("Progeny not connected - dropping %s frame", frame_type)
        return False
    try:
        await _ws.send(json.dumps({"type": frame_type, "data": data}))
        return True
    except websockets.exceptions.ConnectionClosed:
        logger.warning("Progeny WebSocket closed during send - reconnecting")
        _schedule_reconnect()
    except Exception:
        logger.exception("Failed to send %s frame", frame_type)
    return False


async def send_tick(package: TickPackage) -> bool:
    """Send a tick frame to Progeny. Non-blocking, fire-and-forget.

    Returns whether it was sent. If the WebSocket is not connected the tick is dropped
    (graceful degradation: NPCs continue on engine AI), and the caller knows no answer is coming.
    """
    return await send_frame("tick", package.model_dump(mode="json"))


async def _receive_loop() -> None:
    """Background task: read frames from Progeny and dispatch."""
    global _ws
    assert _ws is not None

    try:
        async for raw in _ws:
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Invalid JSON from Progeny: %s", raw[:120])
                continue

            frame_type = frame.get("type")

            if frame_type == "turn_response":
                turn = TurnResponse.model_validate(frame["data"])
                if _on_turn_response:
                    try:
                        await _on_turn_response(turn)
                    except Exception:
                        logger.exception("Error in turn_response callback")

            elif frame_type == "unsolicited":
                turn = TurnResponse.model_validate(frame["data"])
                if _on_unsolicited:
                    try:
                        await _on_unsolicited(turn)
                    except Exception:
                        logger.exception("Error in unsolicited callback")

            elif frame_type == "ack":
                logger.debug(
                    "Progeny ack: tick %s",
                    frame.get("data", {}).get("tick_id"),
                )

            elif frame_type == "heartbeat":
                pass  # keepalive handled by websockets ping/pong

            else:
                logger.warning("Unknown frame type from Progeny: %s", frame_type)

    except websockets.exceptions.ConnectionClosed:
        logger.warning("Progeny WebSocket closed — reconnecting")
    except asyncio.CancelledError:
        return
    except Exception:
        logger.exception("Receive loop error")
    finally:
        _ws = None
        if _on_disconnect is not None and not _closing:
            try:
                await _on_disconnect()
            except Exception:
                logger.exception("Error in disconnect callback")
        if not _closing:
            _schedule_reconnect()


def _schedule_reconnect() -> None:
    """Schedule a background reconnection attempt with exponential backoff."""
    global _reconnect_task
    if _closing:
        return
    if _reconnect_task and not _reconnect_task.done():
        return  # reconnect already scheduled
    _reconnect_task = asyncio.create_task(
        _reconnect_with_backoff(), name="progeny_ws_reconnect"
    )


async def _reconnect_with_backoff() -> None:
    """Attempt to reconnect with exponential backoff."""
    backoff = _BASE_BACKOFF
    while not _closing:
        logger.info("Reconnecting to Progeny in %.1fs...", backoff)
        await asyncio.sleep(backoff)
        try:
            await _establish_connection()
            if _ws is not None:
                return  # success
        except Exception:
            logger.debug("Reconnect attempt failed")
        backoff = min(backoff * 2, _MAX_BACKOFF)


async def close() -> None:
    """Shut down the WebSocket connection cleanly."""
    global _ws, _receive_task, _reconnect_task, _closing
    _closing = True

    if _reconnect_task and not _reconnect_task.done():
        _reconnect_task.cancel()
        try:
            await _reconnect_task
        except asyncio.CancelledError:
            pass

    if _receive_task and not _receive_task.done():
        _receive_task.cancel()
        try:
            await _receive_task
        except asyncio.CancelledError:
            pass

    if _ws is not None:
        await _ws.close()
        _ws = None

    logger.info("Progeny WebSocket client closed")
