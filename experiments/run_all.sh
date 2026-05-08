#!/usr/bin/env bash
# Start server and run a bench in one command.
# Usage: bash experiments/run_all.sh <batched|paged|paged-compile|paged-page512> [throughput|accuracy|both]

set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-}"
ACTION="${2:-both}"

if [[ -z "$MODE" ]]; then
    echo "usage: bash experiments/run_all.sh <mode> [throughput|accuracy|both]" >&2
    echo "  modes: batched | paged | paged-compile | paged-page512" >&2
    exit 1
fi

PORT="${PORT:-8000}"
BASE_URL="http://localhost:${PORT}"

case "$MODE" in
    batched)
        # expandable_segments avoids OOM at conc=16 on the L4.
        export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
        START_CMD=(bash experiments/start_scripts/start_batched.sh)
        ;;
    paged)
        START_CMD=(bash experiments/start_scripts/start_paged.sh)
        ;;
    paged-compile)
        START_CMD=(bash experiments/start_scripts/start_paged_compile.sh)
        ;;
    paged-page512)
        export PAGE_SIZE=512
        START_CMD=(bash experiments/start_scripts/start_paged_compile.sh)
        ;;
    *)
        echo "unknown mode: $MODE" >&2
        echo "  modes: batched | paged | paged-compile | paged-page512" >&2
        exit 1
        ;;
esac

mkdir -p logs experiments/results
TS="$(date +%Y%m%d-%H%M%S)"
SERVER_LOG="logs/server-run_all-${MODE}-${TS}.log"

echo "[run_all] mode=$MODE  action=$ACTION  port=$PORT"
echo "[run_all] starting server  log=$SERVER_LOG"

"${START_CMD[@]}" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[run_all] stopping server (pid=$SERVER_PID)"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# Wait up to 5 min for /health (covers model load + compile warmup).
echo "[run_all] waiting for server  ${BASE_URL}/health"
for i in $(seq 1 300); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[run_all] server exited before becoming ready — see $SERVER_LOG" >&2
        tail -n 30 "$SERVER_LOG" >&2 || true
        exit 1
    fi
    if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
        echo "[run_all] server ready after ${i}s"
        break
    fi
    sleep 1
done

if ! curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
    echo "[run_all] server did not become ready in 300s — see $SERVER_LOG" >&2
    tail -n 30 "$SERVER_LOG" >&2 || true
    exit 1
fi

# Sanity-check that the server came up in the requested config.
.venv/bin/python -c "
import json, sys, urllib.request
info = json.load(urllib.request.urlopen('${BASE_URL}/v1/server-info'))
print(f\"[run_all] server-info: mode={info.get('mode')} compile={info.get('torch_compile')} \"
      f\"page_size={info.get('page_size','-')} num_pages={info.get('kv_pool_num_pages','-')}\")
"

SUFFIX=""
[[ "$MODE" == "paged-page512" ]] && SUFFIX="page512"

run_throughput() {
    if [[ "$MODE" == "batched" ]]; then
        bash experiments/bench_baseline.sh ${SUFFIX:+"$SUFFIX"}
    else
        bash experiments/bench.sh ${SUFFIX:+"$SUFFIX"}
    fi
}

run_accuracy() {
    bash experiments/bench_accuracy.sh ${SUFFIX:+"$SUFFIX"}
}

case "$ACTION" in
    throughput) run_throughput ;;
    accuracy)   run_accuracy ;;
    both)       run_throughput && run_accuracy ;;
    *)
        echo "unknown action: $ACTION" >&2
        echo "  actions: throughput | accuracy | both" >&2
        exit 1
        ;;
esac

echo "[run_all] done — mode=$MODE action=$ACTION"
