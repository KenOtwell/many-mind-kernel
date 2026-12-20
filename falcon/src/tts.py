"""
xVASynth TTS integration for Falcon.

Converts NPC dialogue text to WAV audio via xVASynth's HTTP API.
The generated WAV is saved to the soundcache directory where CHIM's
SKSE plugin expects to find it for in-game playback.

xVASynth v3 API:
  POST /loadModel  - load a voice model (once per voice type)
  POST /synthesize - generate WAV from text

Voice choice per NPC: resolve_voice() uses a voice made for the character, else the Bethesda
voicetype, else gender and race (from addnpc), else a default (MaleNord).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import wave
from pathlib import Path
from typing import Callable, Optional

import httpx
import numpy as np

from falcon.src import speech_audio

logger = logging.getLogger(__name__)

# xVASynth server config
XVASYNTH_HOST = os.environ.get("XVASYNTH_HOST", "127.0.0.1")
XVASYNTH_PORT = int(os.environ.get("XVASYNTH_PORT", "8008"))
XVASYNTH_URL = f"http://{XVASYNTH_HOST}:{XVASYNTH_PORT}"

# Voice models directory
XVASYNTH_MODELS_DIR = os.environ.get(
    "XVASYNTH_MODELS_DIR",
    r"C:\Users\Ken\Projects\xVASynth v3.0.0\v3.0.0\resources\app\models\skyrim",
)

# Soundcache: where generated WAVs go, named `<md5 of the wire text>.wav`. Falcon serves this folder at
# `<prefix>/soundcache/<md5>.wav`: the CHIM plugin downloads the audio of each ScriptQueue line from there
# and plays it itself (see speech_audio.py). It was `xVASynth\resources\app\soundcache` and a debug-only
# copy until 2026-12-20; set SOUNDCACHE_DIR or FALCON_SOUNDCACHE_DIR to move it.
SOUNDCACHE_DIR = str(speech_audio.default_cache_dir())

# AIAgent voice replacement directory — the path SKSE actually reads from
# when AIAgent.esp dialogue triggers. CHIM's SKVA Synth plugin POSTs vanilla
# voice samples to /vsx.php at session init; we save each to
# `<AIAGENT_VOICE_DIR>/<voicetype>/<voicetype>.wav` so the file exists for
# SKSE to load. On each LLM turn we overwrite that same file with the
# synthesized audio. Same filename per voicetype, content updated per turn.
AIAGENT_VOICE_DIR = os.environ.get(
    "AIAGENT_VOICE_DIR",
    r"C:\Modlists\PandasSovngarde\mods\AIAgent\Sound\Voice\AIAgent.esp",
)

# Voice for an NPC nothing else matches (and for a male of unknown race)
DEFAULT_VOICE_ID = "sk_malenord"

# Track which model is currently loaded (xVASynth loads one at a time)
_current_model: Optional[str] = None

# NPC name -> voiceId: explicit choices (set_npc_voice) beat everything resolve_voice infers.
_npc_voice_map: dict[str, str] = {}

# Set by the routes at startup: NPC name -> {"gender": "female", "race": "Argonian"}, the facts the game
# sends in `addnpc`. Left None where there is no accumulator (tests, scripts).
voice_hints: Optional[Callable[[str], dict]] = None

# Race -> the xVASynth voices that sound like it, per gender, best first. A key is matched as a substring
# of the race with everything but letters removed and lowercased, so "Dark Elf", "DarkElf" and "Dunmer"
# all find the dark elves, and "Nord Vampire" is a vampire before it is a Nord. Only voices that are
# installed are used (voice_exists).
_RACE_VOICES: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (("vampire",), ("sk_malevampire",), ("sk_femalevampire",)),
    (("argonian",), ("sk_maleargonian",), ("sk_femaleargonian",)),
    (("khajiit",), ("sk_malekhajiit",), ("sk_femalekhajiit",)),
    (("orc", "orsimer"), ("sk_maleorc",), ("sk_femaleorc",)),
    (("darkelf", "dunmer"), ("sk_maledarkelfcommoner", "sk_maledarkelfcynical"), ("sk_femaledarkelf",)),
    (("highelf", "altmer", "woodelf", "bosmer"), ("sk_maleelfhaughty",), ("sk_femaleelfhaughty",)),
    (("nord",), ("sk_malenord",), ("sk_femalenord",)),
    (("breton", "imperial", "redguard"), ("sk_malecommoner",), ("sk_femalecommoner",)),
)
_FEMALE_FALLBACK = "sk_femalecommoner"

_exists_cache: dict[tuple[str, str], bool] = {}
_chosen_logged: dict[str, str] = {}


def _slug(text: str) -> str:
    """Lowercase letters and digits only: "Dark Elf" -> "darkelf", "Deem-Ja" -> "deemja"."""
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def voice_exists(voice_id: str) -> bool:
    """True if xVASynth has this voice installed (weights and JSON sidecar). Cached per models folder."""
    key = (XVASYNTH_MODELS_DIR, voice_id)
    found = _exists_cache.get(key)
    if found is None:
        found = Path(f"{_model_path_no_ext(voice_id)}.pt").exists() and Path(_model_json_path(voice_id)).exists()
        _exists_cache[key] = found
    return found


def _voices_for_race(gender: str, race: str) -> list[str]:
    """Candidate voices for a gender ("male"/"female") and a race name, best first."""
    female = gender.strip().lower().startswith("f")
    male = gender.strip().lower().startswith("m")
    if not (female or male):
        return []
    race_slug = _slug(race)
    for keys, male_voices, female_voices in _RACE_VOICES:
        if any(key in race_slug for key in keys):
            return list(female_voices if female else male_voices)
    return []


def resolve_voice(npc_name: str, voicetype: Optional[str] = None, gender: str = "", race: str = "") -> str:
    """Pick an installed xVASynth voice for an NPC, from the most specific knowledge to the least.

    1. An explicit choice (set_npc_voice).
    2. A voice made for this very character: the name, or its first word, is a model ("Serana" ->
       sk_serana, "Ulfric Stormcloak" -> sk_ulfric).
    3. The Bethesda voicetype the game uses for the NPC (CHIM's /vsx.php upload): "maleeventoned" ->
       sk_maleeventoned.
    4. Gender and race from `addnpc` (see _RACE_VOICES).
    5. Gender alone; else DEFAULT_VOICE_ID.
    Whatever is not installed is skipped, so this always returns a voice that can load, unless even the
    default is missing (the load then fails as it always did).
    """
    explicit = _npc_voice_map.get(npc_name)
    if explicit:
        return explicit

    candidates: list[tuple[str, str]] = []
    words = (npc_name or "").split()
    full_slug = _slug(npc_name)
    first_slug = _slug(words[0]) if words else ""
    for slug in dict.fromkeys(s for s in (full_slug, first_slug) if s):
        candidates.append((f"sk_{slug}", "character"))
    if voicetype:
        candidates.append((f"sk_{_slug(voicetype)}", "voicetype"))
    for voice_id in _voices_for_race(gender, race):
        candidates.append((voice_id, "race"))
    if gender.strip().lower().startswith("f"):
        candidates.append((_FEMALE_FALLBACK, "gender"))

    chosen, basis = DEFAULT_VOICE_ID, "default"
    for voice_id, why in candidates:
        if voice_exists(voice_id):
            chosen, basis = voice_id, why
            break
    if _chosen_logged.get(npc_name) != chosen:
        _chosen_logged[npc_name] = chosen
        logger.info("Voice for %s: %s (%s; voicetype=%s gender=%s race=%s)",
                    npc_name, chosen, basis, voicetype or "?", gender or "?", race or "?")
    return chosen


# Skyrim's voice engine reads voice files at this sample rate. xVASynth
# outputs 22050 Hz, so synthesized WAVs must be upsampled before SKSE will
# accept them. Confirmed by inspection: every shipped AIAgent voice
# placeholder is 44.1 kHz mono 16-bit PCM.
SKSE_VOICE_RATE_HZ = 44100


def _resample_wav_inplace(path: str, target_rate: int = SKSE_VOICE_RATE_HZ) -> None:
    """Resample a WAV file in place to `target_rate` if it's not already there.

    Linear interpolation via numpy. Adequate for voice; trades a touch of
    high-frequency aliasing for stdlib-only operation (no scipy dependency).
    Assumes 16-bit PCM mono input — the format xVASynth always produces.
    """
    try:
        with wave.open(path, "rb") as wf:
            src_rate = wf.getframerate()
            if src_rate == target_rate:
                return  # already correct, nothing to do
            nchan = wf.getnchannels()
            sampw = wf.getsampwidth()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except (wave.Error, FileNotFoundError) as exc:
        logger.warning("resample: cannot open %s: %s", path, exc)
        return

    if sampw != 2:
        logger.warning(
            "resample: unexpected sample width %d at %s — skipping",
            sampw, path,
        )
        return

    samples = np.frombuffer(raw, dtype=np.int16)
    if nchan > 1:
        samples = samples.reshape(-1, nchan)

    ratio = target_rate / src_rate
    in_len = samples.shape[0]
    out_len = int(round(in_len * ratio))
    x_new = np.arange(out_len, dtype=np.float64) / ratio
    x_old = np.arange(in_len, dtype=np.float64)

    if samples.ndim == 1:
        ups = np.interp(x_new, x_old, samples).astype(np.int16)
    else:
        ups = np.empty((out_len, nchan), dtype=np.int16)
        for c in range(nchan):
            ups[:, c] = np.interp(x_new, x_old, samples[:, c]).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(nchan)
        wf.setsampwidth(sampw)
        wf.setframerate(target_rate)
        wf.writeframes(ups.tobytes())


def voice_placeholder_path(voicetype: str) -> str:
    """Return the path SKSE reads when AIAgent.esp dialogue triggers.

    Format: `<AIAGENT_VOICE_DIR>/<voicetype>/<voicetype>.wav`. CHIM ships a
    handful of these placeholders for vanilla voicetypes; the rest are
    created on the fly when SKVA Synth POSTs the vanilla sample to /vsx.php
    at session init. Falcon overwrites the same file with synthesized audio
    on each LLM turn for the NPC of that voicetype.
    """
    return str(Path(AIAGENT_VOICE_DIR) / voicetype / f"{voicetype}.wav")


def extract_voicetype_from_oname(oname: str) -> Optional[str]:
    """Pull the voicetype out of a Bethesda voice path.

    Examples:
      `Sound\\Voice\\Skyrim.esm\\maleeventoned\\<line>.fuz` -> "maleeventoned"
      `Sound/Voice/Skyrim.esm/malecommoner/<line>.fuz`      -> "malecommoner"

    The voicetype is always the parent directory of the audio filename in
    Bethesda's layout, so we take the second-to-last path segment.
    """
    if not oname:
        return None
    parts = [p for p in oname.replace("/", "\\").split("\\") if p]
    if len(parts) < 2:
        return None
    return parts[-2]


def _model_path_no_ext(voice_id: str) -> str:
    """Return the model path WITHOUT extension.

    xVASynth's /loadModel handler appends '.pt' to whatever string is sent
    (server.py: `models_manager.load_model(modelType, ckpt+".pt", ...)`),
    and the JSON sidecar is read off the same stem. Sending the .json path
    here was the bug that produced silently-broken model loads.
    """
    return str(Path(XVASYNTH_MODELS_DIR) / voice_id)


def _model_json_path(voice_id: str) -> str:
    """Path to the model's JSON sidecar (used only to confirm the voice exists)."""
    return str(Path(XVASYNTH_MODELS_DIR) / f"{voice_id}.json")


def get_voice_id(npc_name: str, voicetype: Optional[str] = None) -> str:
    """Get the xVASynth voiceId for an NPC (see resolve_voice).

    Voice IDs are like 'sk_malenord', 'sk_femalecommoner', 'sk_serana'. Gender and race come from
    `voice_hints` when the routes have set it.
    """
    hints: dict = {}
    if voice_hints is not None:
        try:
            hints = voice_hints(npc_name) or {}
        except Exception:
            logger.exception("voice_hints failed for %s", npc_name)
    return resolve_voice(npc_name, voicetype, hints.get("gender", ""), hints.get("race", ""))


def set_npc_voice(npc_name: str, voice_id: str) -> None:
    """Register a voice mapping for an NPC."""
    _npc_voice_map[npc_name] = voice_id
    logger.info("Voice mapping: %s -> %s", npc_name, voice_id)


async def load_model(voice_id: str) -> bool:
    """Load a voice model in xVASynth. Returns True on success.

    Sends the model path WITHOUT extension; xVASynth appends .pt for the
    weights and reads the .json sidecar from the same stem. The sidecar is
    where `self.base_emb` (used by the synth path) gets populated, so a
    correct path here is what makes synthesis produce real audio rather
    than noise.

    No separate vocoder load is needed for xVAPitch — the acoustic model
    bundles its own vocoder, and the UI confirms this by sending
    `vocoder: "n/a"` for xVAPitch in /synthesize calls.

    Logs every transition (including same-model no-ops) at INFO so we can
    detect parallel callers (e.g. CHIM SKVA Synth) thrashing the single
    loaded-model slot.
    """
    global _current_model

    if _current_model == voice_id:
        logger.debug("xVASynth model already loaded: %s (no-op)", voice_id)
        return True

    previous = _current_model
    bare_path = _model_path_no_ext(voice_id)
    pt_path = f"{bare_path}.pt"
    if not Path(pt_path).exists():
        logger.error("Voice model weights not found: %s", pt_path)
        return False
    if not Path(_model_json_path(voice_id)).exists():
        logger.error("Voice model JSON sidecar not found: %s",
                     _model_json_path(voice_id))
        return False

    data = {
        "model": bare_path,           # xVASynth appends ".pt" itself
        "modelType": "xVAPitch",
        "base_lang": "en",
        "pluginsContext": "{}",
    }

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{XVASYNTH_URL}/loadModel", json=data)
            resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        _current_model = voice_id
        logger.info("xVASynth model load: %s (was: %s) in %.0fms",
                    voice_id, previous, elapsed_ms)
        return True
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.error("xVASynth model load FAILED: %s (was: %s) after %.0fms: %s",
                     voice_id, previous, elapsed_ms, exc)
        return False


async def synthesize(
    npc_name: str,
    text: str,
    output_path: str,
    voicetype: Optional[str] = None,
) -> Optional[str]:
    """Synthesize speech for an NPC and save to the given path.

    Args:
        npc_name: NPC name (for voice model lookup).
        text: Dialogue text to synthesize.
        output_path: Absolute path where the WAV should be written. Caller
            decides whether this is the SKSE placeholder path (in-game
            playback) or a soundcache diagnostic path (offline only).
        voicetype: The NPC's Bethesda voicetype, if known (helps pick the voice).

    Returns:
        Absolute path to the generated WAV file, or None on failure.
    """
    if not text or not text.strip():
        return None

    voice_id = get_voice_id(npc_name, voicetype)
    chars = len(text)

    # Load model if needed (and the .json sidecar that sets self.base_emb)
    if not await load_model(voice_id):
        return None

    # Ensure the output directory exists (handles both AIAgent.esp/<voicetype>/
    # and soundcache/ targets without special-casing)
    save_path = output_path
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    # Mirror xVASynth UI's /synthesize payload (script.js:769-785).
    # For xVAPitch:
    #   * vocoder is "n/a" — the acoustic model bundles its own.
    #   * base_emb is empty — the model uses self.base_emb populated from the
    #     .json sidecar during /loadModel. Sending a non-empty value would
    #     override it (used only for style-embedding selection in the UI).
    data = {
        "modelType": "xVAPitch",
        "sequence": f" {text.strip()} ",  # pad with spaces to avoid cutoffs
        "pace": 1.0,
        "outfile": save_path,
        "vocoder": "n/a",
        "base_lang": "en",
        "base_emb": "",
        "useSR": 0,
        "useCleanup": 0,
        "pluginsContext": json.dumps({}),
    }

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{XVASYNTH_URL}/synthesize", json=data)
            resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        # Confirm the file actually landed and capture its size.
        out_path = Path(save_path)
        if not out_path.exists():
            logger.warning(
                "TTS synth claimed success but file missing: %s voice=%s chars=%d -> %s (%.0fms)",
                npc_name, voice_id, chars, save_path, elapsed_ms,
            )
            return save_path

        # Upsample 22050 -> 44100 Hz in place so SKSE's voice engine accepts
        # the file. This is a real prerequisite for in-game playback, not a
        # quality knob — Skyrim rejects voice files at non-standard rates.
        t_rs = time.perf_counter()
        _resample_wav_inplace(save_path)
        resample_ms = (time.perf_counter() - t_rs) * 1000

        size_bytes = out_path.stat().st_size
        logger.info(
            "TTS synth done: %s voice=%s chars=%d -> %s (%d bytes, synth=%.0fms resample=%.0fms)",
            npc_name, voice_id, chars, save_path, size_bytes, elapsed_ms, resample_ms,
        )
        return save_path
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.error(
            "TTS synth FAILED: %s voice=%s chars=%d after %.0fms: %s",
            npc_name, voice_id, chars, elapsed_ms, exc,
        )
        return None


async def synthesize_responses(
    responses: list[dict],
    voicetypes: Optional[dict[str, str]] = None,
    on_line=None,
) -> dict[str, Optional[str]]:
    """Synthesize audio for all agent responses that have utterances.

    Each WAV is written to `SOUNDCACHE_DIR/<md5 of the wire text>.wav`: the CHIM plugin hashes the text of
    every ScriptQueue line it receives and downloads exactly that file from Falcon (speech_audio.py). The
    text is the utterance as `speech_audio.speech_text` renders it, which is what the wire carries.

    Args:
        responses: List of AgentResponse dicts.
        voicetypes: Optional mapping of agent_id -> Bethesda voicetype (e.g. "maleeventoned"), from the
            tick accumulator's registry (SKVA's /vsx.php POSTs). One input to the voice choice.
        on_line: Optional callable(key, path_or_None) run as each line finishes (or fails), so a download
            waiting for that line is released without waiting for the rest of the turn.

    Returns:
        Dict mapping agent_id -> output WAV path (or None if synth failed).
    """
    results: dict[str, Optional[str]] = {}

    for resp in responses:
        agent_id = resp.get("agent_id", "Unknown")
        utterance = speech_audio.speech_text(resp.get("utterance") or "")

        if not utterance:
            continue

        key = speech_audio.audio_key(utterance)
        output_path = str(Path(SOUNDCACHE_DIR) / f"{key}.wav")

        wav_path = await synthesize(agent_id, utterance, output_path, voicetype=(voicetypes or {}).get(agent_id))
        results[agent_id] = wav_path
        if on_line is not None:
            try:
                on_line(key, wav_path)
            except Exception:
                logger.exception("TTS on_line callback failed for %s", key)

    return results


async def health_check() -> bool:
    """Check if xVASynth is reachable."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{XVASYNTH_URL}/api/health")
            return resp.status_code == 200
    except Exception:
        return False
