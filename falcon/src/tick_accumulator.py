"""
Falcon tick-based event accumulator.

Buffers incoming TypedEvents and fires a TickPackage to a callback
on a configurable interval. Background asyncio task; HTTP handlers push
events via push(), which is awaited directly (fast lock + append).

active_npc_ids is derived from addnpc events and cleared on world-reset
session signals (init / wipe / playerdied).
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Awaitable, Callable, Optional

from falcon.src.speech_merge import SpeechMerger, speech_text_key
from shared.schemas import ActorDataUpdate, SceneSnapshot, TickPackage, TypedEvent

logger = logging.getLogger(__name__)

# A scene poll older than this is not stamped on ticks: the poller has stopped (game paused, script
# off, or a load) and positions this old describe a different moment.
SCENE_MAX_AGE_SECONDS = 60.0


# How many (actor, kind) states Falcon keeps; the oldest is forgotten beyond this.
MAX_ACTOR_DATA_ENTRIES = 2000

class TickAccumulator:
    """
    Accumulates TypedEvents and fires TickPackages on a tick cadence.

    start() / stop() are called from the FastAPI lifespan (server.py).
    push() is called from HTTP handler coroutines — awaiting it is safe and
    fast (just a lock + list append).
    clear_npcs() is called on session-reset events (init / wipe / playerdied).
    get_active_npc_count() is sync best-effort for the health endpoint (no lock).
    """

    def __init__(
        self,
        interval_seconds: float,
        on_package: Callable[[TickPackage], Awaitable[None]],
    ) -> None:
        self._interval = interval_seconds
        self._on_package = on_package
        self._lock = asyncio.Lock()
        self._buffer: list[TypedEvent] = []
        self._active_npc_ids: set[str] = set()
        # NPC name -> Bethesda voicetype (e.g. "maleeventoned"), sourced from
        # SKVA Synth's /vsx.php POSTs at session init. Used by the TTS path to
        # write generated WAVs to the placeholder SKSE reads from.
        self._npc_voicetypes: dict[str, str] = {}
        # NPC name -> {"gender", "race"} from `addnpc`, for picking a TTS voice when no voicetype is
        # known. Facts about the NPC, so unlike the registry it is NOT cleared on init/wipe (addnpc
        # fires on cell entry, not on every load).
        self._npc_traits: dict[str, dict[str, str]] = {}
        # The player character's own name, read from the game's `playerinfo` event (sent once per
        # load, just BEFORE `init`). Stamped on every TickPackage. Deliberately not cleared with
        # the NPC registry: clear_npcs() runs on that `init`, after the name has arrived.
        self._player_name: Optional[str] = None
        # The player's sex, from the scene poll (the game's own `playerinfo` has none). Announced to Progeny
        # as a synthetic `playerinfo` event carrying `sex`, the key Progeny already reads.
        self._player_sex: Optional[str] = None
        # Latest structured state per (actor, kind) from /gamedata.php, and which of it still has to ride a tick.
        # Kept across init and wipe (equipment does not change with a load); sent again after Progeny reconnects.
        self._actor_data: dict[tuple[str, str], ActorDataUpdate] = {}
        self._actor_dirty: set[tuple[str, str]] = set()
        # Hostile name -> in_combat as last logged, so a change is logged once (answers whether
        # Actor.IsInCombat works on creatures, which `infonpc` never marks).
        self._hostile_logged: dict[str, bool] = {}
        # The latest in-game scene poll (`mmk_scene`), kept OUT of the event buffer: it is data for
        # Progeny's geometry, never prompt text, and it arrives every couple of seconds.
        self._scene: Optional[SceneSnapshot] = None
        self._scene_at: float = 0.0
        self._task: Optional[asyncio.Task] = None
        self._last_tick_time: float = 0.0
        # The CHIM DLL sends every player `_speech` twice (resolved + `#HERIKA_NPC1#`
        # placeholder). The merger keeps the resolved one — see speech_merge.py.
        self._speech_merger = SpeechMerger()

    async def start(self) -> None:
        """Start the background tick loop task."""
        self._last_tick_time = time.monotonic()
        self._task = asyncio.create_task(self._tick_loop(), name="tick_accumulator")
        logger.info("TickAccumulator started (interval=%.1fs)", self._interval)

    async def force_tick(self) -> None:
        """Force an immediate tick fire, bypassing the timer.

        Used when a player input event arrives on a stream connection
        and needs to reach Progeny immediately rather than waiting for
        the next scheduled tick.
        """
        await self._fire_tick()

    async def wait_for_player_speech(self, player_text: str, timeout: float = 0.25) -> bool:
        """Wait until the DLL's resolved `_speech` for this player utterance is buffered.

        The player's input arrives on its own connection and forces a tick at once, but the
        DLL sends the matching `_speech` events a few milliseconds LATER (June 9 log: 0-8 ms
        after the input in 85 of 111 utterances, about 100 ms in 8). Without this wait the
        `_speech` (listener, distance, companions: who the player is talking to) misses the
        tick that triggers the turn and lands in the next one. Call it after push() and
        before force_tick(). Returns True if the `_speech` is buffered, False on timeout
        (typed input, or an utterance with no `_speech`, simply pays the timeout).
        """
        key = speech_text_key(player_text)
        if not key:
            return False
        deadline = time.monotonic() + timeout
        while True:
            async with self._lock:
                for event in self._buffer:
                    if (
                        event.event_type == "_speech"
                        and event.parsed_data
                        and speech_text_key(str(event.parsed_data.get("speech") or "")) == key
                    ):
                        return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.01, remaining))

    async def stop(self) -> None:
        """Cancel the background tick task cleanly."""
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("TickAccumulator stopped")

    async def push(self, event: TypedEvent) -> None:
        """
        Push a TypedEvent into the buffer.

        Updates active_npc_ids when an addnpc event arrives with a parsed
        NPC name.  Uses prefix matching (startswith) to mirror HerikaServer's
        strpos-based dispatch — the DLL may send addnpc variants.
        """
        async with self._lock:
            if not self._speech_merger.offer(event):
                return  # held for its resolved partner, or discarded as the duplicate
            self._buffer.append(event)
            if event.event_type == "playerinfo" and event.parsed_data:
                name = str(event.parsed_data.get("name") or "").strip()
                if name and name != self._player_name:
                    logger.info("Player name from playerinfo: %s (was %s)", name, self._player_name)
                    self._player_name = name
            if event.event_type.startswith("addnpc") and event.parsed_data:
                npc_name = event.parsed_data.get("name")
                if npc_name:
                    self._active_npc_ids.add(npc_name)
                    self._npc_traits[npc_name] = {
                        "gender": str(event.parsed_data.get("gender") or ""),
                        "race": str(event.parsed_data.get("race") or ""),
                    }
                    logger.info("NPC registered: %s (active=%d)",
                                npc_name, len(self._active_npc_ids))
                else:
                    logger.warning("addnpc event has parsed_data but no 'name' key: %s",
                                   event.parsed_data)
            elif event.event_type.startswith("addnpc"):
                logger.warning("addnpc event arrived with parsed_data=None — "
                               "parser may have failed. raw=%.120s",
                               event.raw_data)

    async def clear_npcs(self) -> None:
        """Clear the NPC registry (called on init / wipe / playerdied)."""
        async with self._lock:
            prev_count = len(self._active_npc_ids)
            prev_names = list(self._active_npc_ids) if prev_count <= 10 else []
            self._active_npc_ids.clear()
            self._npc_voicetypes.clear()
            self._speech_merger.reset()
            self._scene = None  # positions belong to the world that was just reset
        logger.info("NPC registry cleared (was %d NPCs: %s)", prev_count, prev_names)

    async def register_voicetype(self, npc_name: str, voicetype: str) -> None:
        """Register a voicetype for an NPC (sourced from SKVA's /vsx.php upload).

        Only logs when the mapping changes — SKVA may POST the same vanilla
        sample multiple times per session.
        """
        async with self._lock:
            previous = self._npc_voicetypes.get(npc_name)
            self._npc_voicetypes[npc_name] = voicetype
        if previous != voicetype:
            logger.info("Voicetype registered: %s -> %s", npc_name, voicetype)

    def get_npc_traits(self, npc_name: str) -> dict[str, str]:
        """Gender and race the game reported for an NPC (`addnpc`); empty if it never has."""
        return dict(self._npc_traits.get(npc_name, {}))

    def get_voicetype(self, npc_name: str) -> Optional[str]:
        """Best-effort sync getter for an NPC's voicetype, or None if unknown.

        No lock taken — dict reads are atomic in CPython and the worst case is
        a stale read on the same tick, which TTS handles via its fallback path.
        """
        return self._npc_voicetypes.get(npc_name)

    def update_scene(self, snapshot: dict) -> bool:
        """Keep the latest scene poll (a dict from event_parsers.parse_mmk_scene). False if invalid.

        Sync and lock-free on purpose: a single reference swap, called from the event loop only.
        """
        try:
            self._scene = SceneSnapshot.model_validate(snapshot)
        except Exception:
            logger.warning("mmk_scene: snapshot rejected: %.120s", snapshot)
            return False
        self._scene_at = time.monotonic()
        self._log_hostiles(self._scene)
        return True

    def _log_hostiles(self, scene: SceneSnapshot) -> None:
        """Log each hostile when first seen and whenever its in-combat state changes."""
        current = {h.name: h for h in scene.hostiles}
        for name, hostile in current.items():
            if self._hostile_logged.get(name) != hostile.in_combat:
                logger.info("Hostile in scene: %s at %.0f units, in_combat=%s player_sees=%s targets_player=%s target=%s",
                            name, hostile.distance, hostile.in_combat, hostile.player_sees,
                            hostile.targets_player, hostile.target or "-")
        self._hostile_logged = {name: hostile.in_combat for name, hostile in current.items()}

    async def note_player_sex(self, sex: Optional[str]) -> bool:
        """The scene poll reports the player's sex: keep it, and tell Progeny once (and again if it changes).

        Progeny reads `sex` from a parsed `playerinfo`, so the news rides the tick as one, with the name
        when known. Returns True when something was announced.
        """
        if sex not in ("male", "female"):
            return False
        async with self._lock:
            if sex == self._player_sex:
                return False
            self._player_sex = sex
            parsed = {"sex": sex}
            if self._player_name:
                parsed["name"] = self._player_name
            self._buffer.append(TypedEvent(
                event_type="playerinfo", local_ts=datetime.now(timezone.utc).isoformat(), game_ts=0.0,
                raw_data=f'sex:"{sex}"', parsed_data=parsed,
            ))
        logger.info("Player sex from the scene poll: %s", sex)
        return True

    def update_actor_data(self, updates: list[dict]) -> int:
        """Keep the latest equipment/stats/inventory/spells/furniture the plugin reported. Returns how many CHANGED.

        A post whose data is identical to what is kept (the plugin repeats itself: an empty `furniture` 54 times in one
        session) is not news: it is not sent again, and does not disturb what is already waiting for the next tick.

        Sync and lock-free like update_scene (one event loop); _fire_tick reads and clears the dirty set in one step.
        """
        kept = 0
        for raw in updates:
            try:
                update = ActorDataUpdate.model_validate(raw)
            except Exception:
                logger.warning("gamedata: update rejected: %.120s", raw)
                continue
            key = (update.actor_name, update.kind)
            if key not in self._actor_data:
                logger.info("Actor data: %s %s (first report)", update.actor_name, update.kind)
                if len(self._actor_data) >= MAX_ACTOR_DATA_ENTRIES:  # bounded: forget the oldest
                    oldest = next(iter(self._actor_data))
                    del self._actor_data[oldest]
                    self._actor_dirty.discard(oldest)
            previous = self._actor_data.get(key)
            if previous is not None and previous.data == update.data and previous.actor_type == update.actor_type:
                continue
            self._actor_data[key] = update
            self._actor_dirty.add(key)
            kept += 1
        return kept

    def mark_actor_data_dirty(self) -> None:
        """Send everything kept again on the next tick (Progeny reconnected and has lost its copy)."""
        self._actor_dirty = set(self._actor_data)

    def get_player_sex(self) -> Optional[str]:
        return self._player_sex

    def get_scene_age(self) -> Optional[float]:
        """Seconds since the latest scene poll, or None if there is none (for /health)."""
        return None if self._scene is None else time.monotonic() - self._scene_at

    def get_player_name(self) -> Optional[str]:
        """The player character's name as the game reported it, or None before the first `playerinfo`."""
        return self._player_name

    def get_active_npc_count(self) -> int:
        """Best-effort sync count for the health endpoint (no lock taken)."""
        return len(self._active_npc_ids)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _tick_loop(self) -> None:
        """Background loop: sleep interval then fire a tick, forever."""
        while True:
            await asyncio.sleep(self._interval)
            await self._fire_tick()

    async def _fire_tick(self) -> None:
        """Atomically snapshot the buffer and ship a TickPackage if non-empty."""
        now = time.monotonic()

        async with self._lock:
            # Lone placeholder `_speech` events whose grace period expired ride this tick.
            events = self._buffer + self._speech_merger.release_due()
            if not events:
                return  # Skip empty ticks
            self._buffer.clear()
            active_ids = list(self._active_npc_ids)
            player_name = self._player_name
            scene = self._scene
            scene_age = now - self._scene_at
            actor_data = [self._actor_data[key] for key in self._actor_dirty if key in self._actor_data]
            self._actor_dirty.clear()

        elapsed_ms = int((now - self._last_tick_time) * 1000)
        self._last_tick_time = now

        package = TickPackage(
            events=events,
            tick_interval_ms=elapsed_ms,
            active_npc_ids=active_ids,
            player_name=player_name,
            actor_data=actor_data,
            scene=(scene.model_copy(update={"age_ms": int(scene_age * 1000)})
                   if scene is not None and scene_age <= SCENE_MAX_AGE_SECONDS else None),
        )

        logger.debug(
            "Tick fired: %d events, npcs=%d",
            len(events), len(active_ids),
        )

        try:
            await self._on_package(package)
        except Exception:
            logger.exception("Error in tick package callback")
