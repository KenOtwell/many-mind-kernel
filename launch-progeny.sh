#!/usr/bin/env bash
# Launch the MMK Progeny stack: llama-server (Qwen3.6-35B-A3B) + Progeny FastAPI service
#
# Usage:  ./launch-progeny.sh [QDRANT_HOST]
#
# Per-machine overrides come from a gitignored .env next to this script
# (copy .env.example). A QDRANT_HOST argument wins over .env.
#
# Defaults:
#   Qdrant:  Falcon.kenos.one:6433 (router DNS name for the Gaming PC / StealthVI;
#            the dedicated Qdrant 1.20.1, API key required)
#   LLM:     Qwen3.6-35B-A3B UD-Q6_K (hybrid MoE, thinking off) on llama-server :8080, 4 slots
#   Progeny: FastAPI on :8001
#   Python:  ~/mmk-venv (this checkout, installed editable)
#
# Paths default to the Progeny box layout and can be overridden in .env:
#   MMK_PYTHON, MMK_LLM_MODEL, MMK_LLAMA_SERVER, MMK_LOG_DIR,
#   MMK_LLM_PROFILE, MMK_LLM_ARGS, MMK_LLM_TEMPLATE_KWARGS (see below), MMK_DRY_RUN=1 (print and exit)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a; . "$SCRIPT_DIR/.env"; set +a
fi
QDRANT_HOST="${1:-${QDRANT_HOST:-Falcon.kenos.one}}"
# Port: QDRANT_PORT, else QDRANT_REST_PORT (from .env), else the dedicated instance's 6433.
QDRANT_PORT="${QDRANT_PORT:-${QDRANT_REST_PORT:-6433}}"

# API key: copy ~/.mmk/qdrant_api_key from Falcon (C:\Users\Ken\.mmk\qdrant_api_key) to the same path here.
QDRANT_KEY_FILE="$HOME/.mmk/qdrant_api_key"
if [ -r "$QDRANT_KEY_FILE" ]; then
    QDRANT_API_KEY="$(tr -d '[:space:]' < "$QDRANT_KEY_FILE")"
else
    echo "WARNING: no Qdrant API key file at $QDRANT_KEY_FILE - connecting without auth"
    QDRANT_API_KEY=""
fi
# The Vulkan build used for the Qwen3.6 measurements (llama.cpp 59b7165). The older ~/llama.cpp build
# predates this model and the --load-mode flag.
LLAMA_SERVER="${MMK_LLAMA_SERVER:-$HOME/llama.cpp-latest/build/bin/llama-server}"
MODEL="${MMK_LLM_MODEL:-$HOME/models/gguf/Qwen3.6-35B-A3B-UD-Q6_K.gguf}"
VENV="${MMK_PYTHON:-$HOME/mmk-venv/bin/python}"
PROJECT="$SCRIPT_DIR"   # the checkout this script lives in
LOG_DIR="${MMK_LOG_DIR:-$HOME/logs}"

# Fail fast, before anything is killed or started, if a path is wrong.
for f in "$LLAMA_SERVER" "$MODEL" "$VENV"; do
    [ -e "$f" ] || { echo "Missing: $f (override in .env: MMK_LLAMA_SERVER / MMK_LLM_MODEL / MMK_PYTHON)" >&2; exit 1; }
done

# --- LLM profile and llama-server arguments -------------------------------------------------
# The profile (shared/config.py MODEL_PROFILES) sets sampling and whether prompts may use two user
# messages. To serve Mistral Nemo instead: MMK_LLM_PROFILE=mistral-nemo, MMK_LLM_MODEL=<its gguf>,
# MMK_LLM_ARGS="-ngl 99 -c 8192 --no-mmap" and MMK_LLM_TEMPLATE_KWARGS="" in .env.
LLM_PROFILE_NAME="${MMK_LLM_PROFILE:-qwen36-35b-a3b}"
# Defaults for Qwen3.6: full offload, flash attention, weights read straight into memory, four slots
# sharing one 32k KV pool (about 4k tokens of prompt plus a reply per NPC), the model's own chat template.
DEFAULT_LLM_ARGS="-ngl 99 -fa on --load-mode none -np 4 -kvu -c 32768 -b 2048 -ub 512 --jinja"
read -r -a LLM_ARGS <<< "${MMK_LLM_ARGS:-$DEFAULT_LLM_ARGS}"
# Thinking OFF: with it on, Qwen3.6 spends 4-6x the tokens. llm_client does not send this per request.
LLM_TEMPLATE_KWARGS='{"enable_thinking":false}'
if [ -n "${MMK_LLM_TEMPLATE_KWARGS+x}" ]; then LLM_TEMPLATE_KWARGS="$MMK_LLM_TEMPLATE_KWARGS"; fi
TEMPLATE_ARGS=()
if [ -n "$LLM_TEMPLATE_KWARGS" ]; then TEMPLATE_ARGS=(--chat-template-kwargs "$LLM_TEMPLATE_KWARGS"); fi

if [ "${MMK_DRY_RUN:-0}" = "1" ]; then
    echo "[dry run] $LLAMA_SERVER -m $MODEL --host 0.0.0.0 --port 8080 ${LLM_ARGS[*]} ${TEMPLATE_ARGS[*]}"
    echo "[dry run] LLM_PROFILE=$LLM_PROFILE_NAME LLM_HOST=127.0.0.1 LLM_PORT=8080 $VENV -m uvicorn progeny.api.server:app --port 8001 (in $PROJECT)"
    exit 0
fi

# Ensure log directory exists
mkdir -p "$LOG_DIR"
LLAMA_LOG="$LOG_DIR/llama-server.log"
PROGENY_LOG="$LOG_DIR/progeny.log"

echo "=== MMK Progeny Stack ==="
echo "  Qdrant:  $QDRANT_HOST:$QDRANT_PORT"
echo "  LLM:     $(basename "$MODEL") (profile $LLM_PROFILE_NAME) → :8080"
echo "  Progeny: FastAPI → :8001"
echo ""

# --- Qdrant reachability (readyz needs no key) ---
if ! curl -s -m 3 -o /dev/null "http://$QDRANT_HOST:$QDRANT_PORT/readyz"; then
    echo "WARNING: Qdrant not reachable at $QDRANT_HOST:$QDRANT_PORT (check the DNS name, launch-qdrant2.ps1 on Falcon, Windows firewall)"
fi

# --- Kill any existing instances ---
pkill -f "llama-server.*8080" 2>/dev/null || true
pkill -f "uvicorn progeny.api.server" 2>/dev/null || true
sleep 1

# --- Launch llama-server ---
echo "[1/2] Starting llama-server... (log: $LLAMA_LOG)"
"$LLAMA_SERVER" \
    -m "$MODEL" \
    --host 0.0.0.0 \
    --port 8080 \
    "${LLM_ARGS[@]}" \
    "${TEMPLATE_ARGS[@]}" \
    >> "$LLAMA_LOG" 2>&1 &
LLAMA_PID=$!
echo "  llama-server PID: $LLAMA_PID"

# Wait for llama-server to be ready
echo "  Waiting for LLM to load..."
for i in $(seq 1 120); do   # a cold 27 GB load can take a few minutes
    if curl -s http://127.0.0.1:8080/health > /dev/null 2>&1; then
        echo "  LLM ready."
        break
    fi
    sleep 2
done

# --- Launch Progeny ---
echo "[2/2] Starting Progeny... (log: $PROGENY_LOG)"
cd "$PROJECT"
QDRANT_HOST="$QDRANT_HOST" \
QDRANT_REST_PORT="$QDRANT_PORT" \
QDRANT_API_KEY="$QDRANT_API_KEY" \
LLM_PROFILE="$LLM_PROFILE_NAME" \
LLM_HOST=127.0.0.1 \
LLM_PORT=8080 \
"$VENV" -m uvicorn progeny.api.server:app \
    --host 0.0.0.0 \
    --port 8001 \
    >> "$PROGENY_LOG" 2>&1 &
PROGENY_PID=$!
echo "  Progeny PID: $PROGENY_PID"

sleep 3

# --- Health check ---
echo ""
echo "=== Health Check ==="
curl -s http://127.0.0.1:8001/health 2>/dev/null || echo "  Progeny not responding yet (may still be loading)"
echo ""
echo ""
echo "=== Stack Running ==="
echo "  llama-server: PID $LLAMA_PID (port 8080)"
echo "  Progeny:      PID $PROGENY_PID (port 8001)"
echo ""
echo "To stop: kill $LLAMA_PID $PROGENY_PID"
echo "Or:      pkill -f llama-server; pkill -f 'uvicorn progeny'"
echo ""
echo "Logs:"
echo "  tail -f $PROGENY_LOG"
echo "  tail -f $LLAMA_LOG"

# Keep script alive so both background processes stay running
wait
