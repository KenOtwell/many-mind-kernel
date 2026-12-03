# Many-Mind Kernel

Skyrim AI Companion — full HerikaServer replacement using a Falcon/Progeny two-service architecture.

**Falcon** (Gaming PC) — SKSE relay: decodes wire events into typed ticks, queues responses back to SKSE, and owns TTS (xVASynth); reads utterance text from Qdrant by key.

**Progeny** (Beelink 395AI) — stateful mind engine and owner of all cognitive work: embedding and emotional projection, harmonic buffers, Many-Mind scheduling, prompts, LLM interaction, and every Qdrant write (RAW/MOD/MAX/RECON).

They communicate via a single API contract (`POST /ingest`). See `falcon/REQUIREMENTS.md` and `progeny/REQUIREMENTS.md`.

## Quick Start

```bash
pip install -e ".[dev]"

# Run stub Progeny (mock, no Beelink needed)
uvicorn scripts.stub_progeny:app --port 8001

# Run Falcon
uvicorn falcon.api.server:app --port 8000

# Run tests
pytest
```

## Running the live stack

See `docs/STARTUP.md` for the full procedure (machines, ports, API key, firewall, health checks). Launch scripts in the repo root:

* `launch-qdrant2.ps1` (Falcon) — dedicated Qdrant 1.20.1, :6433/:6434, API key, pinned to CCD1
* `launch-voiceTTS.ps1` (Falcon) — xVASynth voice server, :8008, pinned to CCD1
* `launch-progeny.sh [FALCON_IP]` (Beelink) — llama-server + Progeny, :8080/:8001
* `launch-falcon.ps1` (Falcon) — Falcon, :8000 (Qdrant host/port/key from the environment)
* `launch-qdrant.ps1` (Falcon) — the SHARED Qdrant 1.12.1 for other projects (:6333); not used by MMK

Current status and the TODO list: `docs/The_Many_Mind_Kernel_Living_Doc.md` → "Status & TODO".

## Architecture

See `docs/The_Many_Mind_Kernel_Living_Doc.md` for the full design.

Co-Authored-By: Oz <oz-agent@warp.dev>
