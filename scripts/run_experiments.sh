#!/usr/bin/env bash
# Run the dynamic batching experiment matrix on the GPU host.
#
# Matrix: MAX_BATCH_SIZE 1/4/8 x MAX_WAIT_MS 5/20 x concurrency 1/8/32/64, 3 repeats each
# (24 configurations, 72 runs, about 90 minutes). The API is restarted before every run so
# the peak GPU memory gauge and the queue start fresh. Raw runs are appended to
# reports/batching_runs.csv; finished runs are skipped, so the script can be resumed.
# When the matrix is done, scripts/summarize_results.py writes reports/batching_results.csv,
# reports/batching_summary.md and the plots.
#
# Usage:
#   scripts/run_experiments.sh                    # full matrix, API started with uvicorn
#   MODE=docker scripts/run_experiments.sh        # API started from the Docker image on the GPU
#   DURATION=5 WARMUP=2 REPEATS=1 CONCURRENCIES="1 8" RUNS_CSV=/tmp/smoke.csv \
#       scripts/run_experiments.sh                # quick smoke test
#
# Environment overrides: BATCH_SIZES, WAIT_MS, CONCURRENCIES, REPEATS, WARMUP, DURATION,
# MODE (local|docker), IMAGE, PORT, RUNS_CSV, OUT_DIR, MODEL_PATH, PYTHON, SKIP_SUMMARY.

set -euo pipefail

cd "$(dirname "$0")/.."

BATCH_SIZES=${BATCH_SIZES:-"1 4 8"}
WAIT_MS=${WAIT_MS:-"5 20"}
CONCURRENCIES=${CONCURRENCIES:-"1 8 32 64"}
REPEATS=${REPEATS:-3}
WARMUP=${WARMUP:-10}
DURATION=${DURATION:-60}
MODE=${MODE:-local}
IMAGE=${IMAGE:-vision-batch-serving:latest}
PORT=${PORT:-8000}
OUT_DIR=${OUT_DIR:-reports}
RUNS_CSV=${RUNS_CSV:-$OUT_DIR/batching_runs.csv}
MODEL_PATH=${MODEL_PATH:-artifacts/model.pt}
PYTHON=${PYTHON:-python}
LOG_DIR=runtime/experiment_logs
URL="http://localhost:$PORT"
CONTAINER=vbs-experiment

mkdir -p "$LOG_DIR" "$(dirname "$RUNS_CSV")"
SERVER_PID=""

stop_server() {
    if [[ "$MODE" == docker ]]; then
        docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    elif [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
}
trap stop_server EXIT INT TERM

start_server() {
    local batch=$1 wait_ms=$2 log=$3
    if [[ "$MODE" == docker ]]; then
        docker run -d --rm --name "$CONTAINER" --gpus all -p "$PORT:8000" \
            -e MAX_BATCH_SIZE="$batch" -e MAX_WAIT_MS="$wait_ms" \
            -e MODEL_PATH=/artifacts/model.pt \
            -v "$PWD/artifacts:/artifacts:ro" \
            -v "${HOME}/.cache/torch:/root/.cache/torch" \
            "$IMAGE" >/dev/null
        (docker logs -f "$CONTAINER" >"$log" 2>&1 &)
    else
        MAX_BATCH_SIZE="$batch" MAX_WAIT_MS="$wait_ms" MODEL_PATH="$MODEL_PATH" \
            "$PYTHON" -m uvicorn src.serve:app --host 127.0.0.1 --port "$PORT" \
            --workers 1 --log-level warning >"$log" 2>&1 &
        SERVER_PID=$!
    fi
    for _ in $(seq 1 180); do
        if curl -sf "$URL/health" >/dev/null 2>&1; then
            return 0
        fi
        if [[ "$MODE" == local ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "server exited during startup, see $log" >&2
            return 1
        fi
        sleep 1
    done
    echo "server did not become healthy in 180 s, see $log" >&2
    return 1
}

if [[ "$MODE" == local ]] && ! "$PYTHON" -c "import torch, src.serve" 2>/dev/null; then
    echo "cannot import src.serve with $PYTHON; activate the project environment" >&2
    exit 1
fi
if curl -sf "$URL/health" >/dev/null 2>&1; then
    echo "something is already serving on port $PORT; stop it first" >&2
    exit 1
fi

if [[ ! -f "$MODEL_PATH" ]]; then
    echo "warning: $MODEL_PATH not found, the API will serve the placeholder model" >&2
fi

total=0
for _ in $BATCH_SIZES; do for _ in $WAIT_MS; do for _ in $CONCURRENCIES; do
    total=$((total + REPEATS))
done; done; done

echo "matrix: batch [$BATCH_SIZES] x wait [$WAIT_MS] ms x concurrency [$CONCURRENCIES]" \
    "x $REPEATS repeats = $total runs, ${WARMUP}s warm-up + ${DURATION}s each, mode=$MODE"
echo "results: $RUNS_CSV"

run=0
for batch in $BATCH_SIZES; do
    for wait_ms in $WAIT_MS; do
        for concurrency in $CONCURRENCIES; do
            for repeat in $(seq 1 "$REPEATS"); do
                run=$((run + 1))
                run_id="b${batch}_w${wait_ms}_c${concurrency}_r${repeat}"
                if [[ -f "$RUNS_CSV" ]] && grep -q "^${run_id}," "$RUNS_CSV"; then
                    echo "[$run/$total] $run_id already recorded, skipping"
                    continue
                fi
                echo "[$run/$total] $run_id"
                log="$LOG_DIR/$run_id.log"
                start_server "$batch" "$wait_ms" "$log"
                "$PYTHON" scripts/load_test.py --url "$URL" \
                    --concurrency "$concurrency" --warmup "$WARMUP" --duration "$DURATION" \
                    --csv "$RUNS_CSV" \
                    --tag run_id="$run_id" --tag max_batch_size="$batch" \
                    --tag max_wait_ms="$wait_ms" --tag repeat="$repeat" \
                    --tag mode="$MODE" \
                    --tag git_sha="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" \
                    | sed 's/^/    /'
                stop_server
            done
        done
    done
done

if [[ -z "${SKIP_SUMMARY:-}" ]]; then
    "$PYTHON" scripts/summarize_results.py --runs "$RUNS_CSV" --out-dir "$OUT_DIR"
fi
