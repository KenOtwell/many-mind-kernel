"""Make one NPC say one line in the game, with no Progeny and no LLM: the in-game test of the speech path.

    python scripts/speak_probe.py Lisette "Welcome to the Winking Skeever, friend."
    python scripts/speak_probe.py Lisette "Hello." --wav C:\\path\\to\\any.wav     # skip xVASynth
    python scripts/speak_probe.py Lisette "Hello." --no-audio                     # only the line

What it does (the same two things Falcon does for a real turn; see falcon/src/speech_audio.py):
  1. Synthesizes the text with xVASynth (or copies --wav) to <soundcache>/<md5 of the text>.wav, the file
     name the CHIM plugin derives from the text of a ScriptQueue line.
  2. Sends Falcon a `just_say` carrying `NPC|ScriptQueue|text////`, which Falcon queues and the game takes on
     its next `request` poll.

Falcon must be running (default http://127.0.0.1:8000) and use the same soundcache folder (it does unless
FALCON_SOUNDCACHE_DIR / SOUNDCACHE_DIR differ between the two shells). Then watch Falcon's log:

  "Audio request: <path> ..."        the plugin asked for the WAV; the PATH shows exactly what it requests
  "Audio served: <md5> (N bytes)"    Falcon gave it the file
  "Unrecognised request: GET <path>" the plugin asked for something Falcon does not serve: that path is the news

and the plugin's own log (Documents\\My Games\\Skyrim VR\\SKSE\\AIAgent.log): "[SpeakManager] Queueing new
line", "DownloadAndPlay", "Loading WAV". If the NPC's mouth moves and you hear nothing, the line was parsed and
the download is what failed.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from falcon.src import speech_audio, tts  # noqa: E402


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npc", help="the NPC's name as CHIM knows it (e.g. Lisette)")
    ap.add_argument("text", help="what the NPC says")
    ap.add_argument("--falcon", default="http://127.0.0.1:8000", help="Falcon's base URL")
    ap.add_argument("--wav", help="use this WAV instead of synthesizing")
    ap.add_argument("--no-audio", action="store_true", help="send the line only (to see what the plugin asks for)")
    ap.add_argument("--listener", default="", help="who the NPC speaks to (a name), if anyone")
    args = ap.parse_args()

    text = speech_audio.speech_text(args.text)
    if not text:
        print("nothing to say")
        return 2
    key = speech_audio.audio_key(text)
    target = speech_audio.default_cache_dir() / f"{key}.wav"
    print(f"text   : {text}\nmd5    : {key}\nfile   : {target}")

    if not args.no_audio:
        target.parent.mkdir(parents=True, exist_ok=True)
        if args.wav:
            shutil.copyfile(args.wav, target)
            print("audio  : copied from", args.wav)
        else:
            path = await tts.synthesize(args.npc, text, str(target))
            if not path or not target.is_file():
                print("audio  : xVASynth did not produce a file (is it running? .\\launch-voiceTTS.ps1). "
                      "Use --wav to supply one, or --no-audio.")
                return 1
            print(f"audio  : synthesized, {target.stat().st_size} bytes")

    line = f"{args.npc}|ScriptQueue|{text}//{speech_audio.speech_text(args.listener)}//"
    payload = f"just_say|0|0|{line}"
    data = base64.b64encode(payload.encode("utf-8")).decode("ascii")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{args.falcon}/comm.php", params={"DATA": data})
    except httpx.TransportError as exc:
        print(f"Falcon is not reachable at {args.falcon} ({exc.__class__.__name__}). Start it: .\\launch-falcon.ps1")
        return 3
    print(f"sent   : {line}   (Falcon answered {resp.status_code})")
    print("Now the game takes it on its next poll. Watch Falcon's log.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
