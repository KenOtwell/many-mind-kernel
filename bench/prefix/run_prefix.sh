#!/usr/bin/env bash
# Usage: run_prefix.sh <label> [extra llama-server flags...]
# Starts llama-server (Qwen3.6-35B-A3B UD-Q6_K, 4 slots, unified 32k KV) on :8090,
# runs prefix_reuse.py against it, then stops the server. Log: ~/bench/logs/prefix_<label>.server.log
LABEL="$1"; shift
BIN="$HOME/llama.cpp-latest/build/bin/llama-server"
MODEL="${MODEL:-$HOME/models/gguf/Qwen3.6-35B-A3B-UD-Q6_K.gguf}"
LOG="$HOME/bench/logs/prefix_${LABEL}.server.log"
OUT="$HOME/bench/prefix/results/${LABEL}.txt"
mkdir -p "$HOME/bench/logs" "$HOME/bench/prefix/results"

"$BIN" -m "$MODEL" --host 127.0.0.1 --port 8090 -ngl 99 -fa on --load-mode none \
    -np 4 -kvu -c 32768 -b 2048 -ub 512 --jinja "$@" > "$LOG" 2>&1 &
SPID=$!
echo "server pid $SPID, flags: $*"
for i in $(seq 1 180); do
    if curl -s -m 2 http://127.0.0.1:8090/health | grep -q '"ok"'; then break; fi
    if ! kill -0 "$SPID" 2>/dev/null; then echo "server died; see $LOG"; exit 1; fi
    sleep 2
done
cd "$HOME/many-mind-kernel" || exit 1
"$HOME/mmk-venv/bin/python" "${SCRIPT:-$HOME/bench/prefix/prefix_reuse.py}" --label "$LABEL" $PYARGS > "$OUT" 2>&1
cat "$OUT"
kill "$SPID" 2>/dev/null
wait "$SPID" 2>/dev/null
echo "done; server log: $LOG"
