# MMK Startup & Debugging Guide

*Updated 2026-12-03 (Qdrant cutover). Replaces the March/April bring-up notes. Current status and the TODO list live in the Living Doc: "Status & TODO (2026-12-03)".*

## Machines and ports

Machines are addressed by **router DNS names** (each has a DHCP-reserved address on the router). Never put IPs in committed files. Per-machine overrides go in a gitignored `.env` next to the launch scripts (copy `.env.example`); `launch-falcon.ps1` and `launch-progeny.sh` load it.

**Falcon** — Gaming PC "StealthVI", 9950X3D, `Falcon.kenos.one`.

* Falcon (SKSE relay) — `:8000`
* xVASynth voice server — `:8008`
* **Dedicated Qdrant 1.20.1 (what MMK uses)** — REST `:6433` / gRPC `:6434`, LAN-bound, API key required, `C:\Tools\qdrant-mmk\qdrant-1.20.1-windows\qdrant.exe`
* Shared Qdrant 1.12.1 for OTHER projects — `:6333` / `:6334`, `C:\Tools\qdrant\` (`launch-qdrant.ps1`). MMK no longer talks to it.
* Docs/dev Qdrant 1.12.1 (`mmk_docs`) — `:6335` / `:6336`, binary `C:\Tools\qdrant-mmk\qdrant.exe` (older instance sharing the folder; see Historical notes)

**Progeny** — Beelink 395AI, `Progeny.kenos.one`: Progeny `:8001`, llama-server `:8080`.

## One-time setup (done on Falcon 2026-12-03; repeat only on a new machine)

1. **API key.** `C:\Users\Ken\.mmk\qdrant_api_key` (ACL: your account only). It is read by `launch-qdrant2.ps1` (server side, passed as `QDRANT__SERVICE__API_KEY` and removed from the session) and by `launch-falcon.ps1` (client side, `QDRANT_API_KEY`). Copy the same file to the Beelink as `~/.mmk/qdrant_api_key` (`chmod 600`); `launch-progeny.sh` reads it there. Never put the key in the repo, in `.env` or in a YAML file.
2. **Firewall (needs an ELEVATED PowerShell on Falcon).** The LAN adapter is classified *Public* and the new binary has no rule, so Progeny cannot reach Qdrant until you run this (Windows firewall rules take addresses, not names, so it resolves Progeny's address when you run it):
   ```powershell
   $progeny = (Resolve-DnsName Progeny.kenos.one -Type A).IPAddress
   New-NetFirewallRule -DisplayName "Qdrant MMK 1.20 (Progeny only)" -Direction Inbound -Action Allow `
     -Protocol TCP -LocalPort 6433,6434 -RemoteAddress $progeny -Profile Any
   ```
   Then from the Beelink: `curl http://Falcon.kenos.one:6433/readyz` (needs no key). If the Beelink's reserved address ever changes, update the rule.
3. **Seed data** (lore 238 entries, NPC profiles 1,372) was imported into the new instance. To redo it (safe: deterministic IDs, overwrites in place):
   ```powershell
   $env:QDRANT_API_KEY = (Get-Content $env:USERPROFILE\.mmk\qdrant_api_key -Raw).Trim()
   $env:QDRANT_REST_PORT = "6433"
   python scripts\import_seed_data.py
   ```
4. Collections and their payload indexes are created by Progeny on startup (`ensure_collections`, only for collections that do not exist yet).

## Launch order

1. **Qdrant** (Falcon): `.\launch-qdrant2.ps1` — refuses to start a second copy, loads the key, pins the process to CCD1 (logical processors 16–31, the 32 MB-L3 CCD) so CCD0 (96 MB V-cache) stays free for Skyrim. Dashboard: `http://localhost:6433/dashboard` (it has an API-key field; use the key from the file above).
2. **Voice** (Falcon): `.\launch-voiceTTS.ps1` — starts xVASynth on CCD1, refuses a second copy. (`restartVoice.ps1` is the manual restart variant.) **Required to hear NPCs** (changed 2026-12-20): the CHIM plugin downloads each line's WAV from Falcon (`<prefix>/soundcache/<md5 of the text>.wav`) and plays it itself. Falcon sends the text first and runs synthesis after, and holds the plugin's download until the file exists. Without xVASynth the NPC's text is delivered and nothing is heard. Speech playback was heard in the game on 2026-12-20 (`speak_probe`). Each NPC's voice is chosen from its name, voicetype, gender and race (`falcon/src/tts.py` `resolve_voice`); the Falcon log line `Voice for <NPC>: ...` says what was picked and why. Per-NPC voices are not yet heard in the game.
3. **Progeny** (Beelink): `./launch-progeny.sh [QDRANT_HOST]` — starts llama-server and Progeny. Qdrant defaults to `Falcon.kenos.one:6433` (override with `.env` or the argument; `QDRANT_PORT` overrides the port). NOTE: the script still launches Mistral Nemo 12B with `LLM_PROFILE=mistral-nemo`; the model choice from the bake-off is not applied yet (see Living Doc, open decisions). It warns if Qdrant is unreachable.
4. **Falcon**: `.\launch-falcon.ps1` — loads `.env`, sets the Progeny address (default `Progeny.kenos.one`) and the Qdrant host/port/key (defaults: this PC, 6433), logs to `falcon-<timestamp>.log`. Wait ~12 s for model loading.
5. **Skyrim** — launch from MO2 at `C:\Modlists\PandasSovngarde`. AIAgent + Papyrus mods enabled; `AIAgent.ini` at `mods\AIAgent\SKSE\Plugins\AIAgent.ini` → `SERVER=127.0.0.1 PORT=8000 PATH=/comm.php POLINT=1`. After loading a save `active_npcs` should climb in Falcon's health.

## Health checks

```powershell
"Falcon:";  Invoke-RestMethod http://127.0.0.1:8000/health
"Progeny:"; Invoke-RestMethod http://Progeny.kenos.one:8001/health
"Qdrant:";  Invoke-RestMethod http://127.0.0.1:6433/readyz            # open; /collections needs the key:
$k = (Get-Content $env:USERPROFILE\.mmk\qdrant_api_key -Raw).Trim()
(Invoke-RestMethod http://127.0.0.1:6433/collections -Headers @{ 'api-key' = $k }).result.collections.name
```

Falcon health fields: `ws_connected` (WebSocket to Progeny alive?), `active_npcs` (NPCs registered via `addnpc`), `queue_depth` (responses waiting for SKSE to poll), `held_streams` (player inputs waiting for Progeny's answer), `floor_free` (Falcon's estimate that no generated line is being spoken), `scene_age_s` (seconds since the last `mmk_scene` poll from the game, `null` when the poller is not reporting).

## Qdrant client notes

* `QDRANT_HOST`, `QDRANT_REST_PORT`, `QDRANT_GRPC_PORT`, `QDRANT_API_KEY` configure every client (Falcon, Progeny, `scripts/import_seed_data.py`). Blank/unset key = no auth.
* `qdrant-client` silently switches to HTTPS whenever an API key is given, so the code passes `https` explicitly: plain HTTP by default, `QDRANT_HTTPS=1` to opt in. On this LAN the key therefore travels unencrypted: it keeps casual and accidental access out; it is not strong transport security.
* Verified 2026-12-03: the installed `qdrant-client` 1.15.1 works against server 1.20.1 for the calls the code makes (RRF prefetch/fusion, filtered named-vector queries, native `order_by`, retrieve, scroll). Qdrant recommends keeping the client within one minor version of the server; upgrade the client in a dedicated Windows venv if you hit API skew (the global user site-packages are shared with other projects).
* Native Windows cannot run Qdrant's filesystem safety check ("Filesystem type check is not supported on this platform"). A hard-kill/restart test passed, but treat storage as probably-fine, not proven: take snapshots and copy them off this volume (not scheduled yet).

## Test scripts

```powershell
# Direct WebSocket round-trip (bypasses Falcon, talks to Progeny directly; uses PROGENY_HOST/PROGENY_PORT):
python scripts/test_ws_roundtrip.py

# Simple data-only tick (no LLM):
python scripts/test_ws_simple.py

# Manual player input injection (through Falcon):
$data = "inputtext|$(Get-Date -Format 'yyyyMMddHHmmss')|13333334|Hello there"
$b64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($data))
Invoke-WebRequest -Uri "http://127.0.0.1:8000/comm.php?DATA=$b64" -Method Get
```

Unit tests: `python -m pytest -q --ignore=scripts` (1270 pass, 2026-12-17; `test_llm_client::test_connection_error_raises_llm_error` fails on Windows because of platform-specific httpx behaviour (a timeout instead of a connection error) — known, not a regression).

## Known working (last live session 2026-06-09, Falcon logs)

* SKSE event parsing; STT input arrives as `inputtext_s` via `/streamv2.php`; GET+POST routing; WebSocket round-trip; NPC dialogue plus `SetBehavior` commands (Mood / Confidence / Assistance).
* Everything since then (layer-hygiene refactor, Act schema, 15d emotional vectors, lore in the system prompt, the Qdrant cutover) is covered by unit tests only — **no live session since June 9**.

## First live session since June 9 (checklist, 2026-12-17)

Nothing in Progeny, the queue frames, the scene poller or the new Papyrus handlers has run against the game yet. In order:

1. Start Qdrant, then xVASynth (optional), then Progeny (Beelink; `launch-progeny.sh` has never been run for real), then Falcon. Check both `/health` endpoints.
2. Deploy the compiled handler: build `papyrus/MMKSetBehavior.psc` (Living Doc, "Papyrus Build Toolchain"; add the PapyrusUtil, PowerOfThree's Papyrus Extender and Bard Instrumentals source folders to the import list) and copy the `.pex` over `C:\Modlists\PandasSovngarde\mods\AIAgent\Scripts\MMKSetBehavior.pex` (keep the old one as `.ORIGINAL`). Not needed for plain dialogue; needed for `PlaySong`, `FreeRoam` and the scene poller. **The `.pex` was copied 2026-12-23 (previous build kept as `MMKSetBehavior.pex.2026-12-08`), but a script does nothing until a Quest carries it, and no plugin in the modlist does (checked 2026-12-23).** Create the quest first (Creation Kit, steps in the `.psc` header), enable `MMKSetBehavior.esp`, then load a save; Falcon's log then shows `Player sex from the scene poll` and `Hostile in scene: ...` lines.
3. **Speech first, with no Progeny**: stand near an NPC CHIM has registered and run `python scripts\speak_probe.py <NPC name> "Welcome, friend."` (xVASynth and Falcon running). **Verified 2026-12-20:** the plugin asks for `//soundcache/<md5>.wav` and plays what Falcon serves. Falcon's log shows `Audio request: <path>` and `Audio served`; if it shows `Unrecognised request: GET <path>` or `no such file`, that line is what to send back. The plugin's `AIAgent.log` (`Documents\My Games\Skyrim VR\SKSE\AIAgent.log`) should show `[SpeakManager] Queueing new line`, `DownloadAndPlay`, `Loading WAV`. Then load a save and talk to one NPC for real.
4. Probe the game-side commands without Progeny: Falcon queues a `just_say` payload and the game takes it on its next poll. PowerShell, Falcon on :8000 (the same snippet is in the header of `papyrus/MMKSetBehavior.psc`):
   ```powershell
   $l = "just_say|0|0|Lisette|command|PlaySong@Lute`r`n"   # also: FreeRoam, SceneWatch@on, Follow@Player, WaitHere
   $d = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($l))
   Invoke-RestMethod "http://localhost:8000/comm.php?DATA=$([uri]::EscapeDataString($d))"
   ```
   A `[MMK] ...` notification proves custom commands reach Papyrus (the fallback is in the `.psc` header if not).
5. After the session read `falcon-<timestamp>.log`: the `SKSE payload: _speech` and `infonpc_close` lines say what the DLL's `listener` is and when canned NPC lines fire; `Turn response queued` lines show what went to the game; `scene_age_s` on `/health` shows whether the poller reports.

**Reminders for this session:**
* **Player sex:** the scene poller reports `GetSex()`, but it only runs once a Quest carries `MMKSetBehavior` (none does yet: see the Living Doc, 2026-12-23 evening entry, and the Creation Kit steps in the header of `papyrus/MMKSetBehavior.psc`). When it works Falcon logs `Player sex from the scene poll: <sex>`; until then every prompt says `male`. Interim: `MMK_PLAYER_SEX=female` in Progeny's `.env` if the player character is female.
* Suggested Progeny settings for the first session (WARP-Progeny's advice): `MMK_IDLE_HEARTBEAT_SECONDS=20`, `MMK_IDLE_CHAIN_MAX=4`. Switches if something misbehaves: `MMK_IDLE_OVERHEAR=0`, `MMK_IDLE_CLOSING_LINE=0`, `MMK_ABSENT_AFTER_LISTS=0`.
* Falcon now drops generated speech that is queued but not yet taken by the game when you speak, and reports it to Progeny as never spoken; look for `Dropped N queued line(s)` in Falcon's log.

Order does not have to match between machines: an older Progeny only logs warnings for Falcon's new `floor` and `settlement` frames and ignores `TickPackage.scene`; an older Falcon never sends them.

## Architecture quick reference

```
SKSE DLL (GET /comm.php?DATA=<base64>) → Falcon (parse, accumulate, tick)
    → WebSocket ws://progeny:8001/ws → Progeny (ingest, LLM, respond)
    → WebSocket turn_response → Falcon (_handle_turn_response → wire format → queue)
    → SKSE polls request → dequeue → NPC speaks
```

* Falcon: `C:\Users\Ken\Projects\many-mind-kernel\falcon\` · Progeny: runs on the Beelink (`Progeny.kenos.one`)
* MO2: `C:\Modlists\PandasSovngarde` · CHIM mod: `C:\Modlists\PandasSovngarde\mods\AIAgent`
* Papyrus compiler: see Living Doc → Papyrus Build Toolchain
* AIAgent.log: `%USERPROFILE%\Documents\My Games\Skyrim VR\SKSE\AIAgent.log`

## Historical notes

* **`active_npcs` stays 0 (April 2026).** Suspected causes at the time: `init` clearing the NPC registry after `addnpc` events, or `addnpc` payload parsing. The June 9 live logs show NPCs registered and answering, so it no longer blocks play, but the root cause was never confirmed and the March `OPS_GUIDE.md` list of "known bugs" has not been re-verified.
* **`C:\Tools\qdrant-mmk` holds two installs.** The root `qdrant.exe` (1.12.1) with `storage\` and `config.yaml` is the older docs/dev instance (`mmk_docs`, ports 6335/6336). The dedicated MMK instance lives beside it in `qdrant-1.20.1-windows\` with `config-1.20.yaml` and `storage-1.20\`. Always start the new one with `launch-qdrant2.ps1`; running the root `qdrant.exe` with no arguments binds the default port 6333 and can silently share it with the shared server.
* **Voice launcher.** The old `launch-voiceTTS.ps1` used `cmd /c start "" /affinity FF00 ...`, which Windows PowerShell 5.1 mangles (it drops the empty title argument, so `start` opens a bare `cmd` instead of the server) and whose mask FF00 lay inside the V-cache CCD. It now uses `Start-Process` plus an explicit CCD1 mask.
