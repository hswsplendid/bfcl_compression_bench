#!/usr/bin/env bash
# ============================================================
# BFCL Compression Benchmark — Quick Start Script
#
# Runs the full pipeline: generate → evaluate → compare
# for both baseline and compressed modes.
#
# Prerequisites:
#   - bfcl_eval package installed (pip install -e /root/gorilla/berkeley-function-call-leaderboard)
#   - vLLM serving the target model
#   - python-dotenv installed (pip install python-dotenv)
#
# Usage:
#   # Default: multi_turn_base with Qwen3-30B-A3B
#   ./run_all.sh
#
#   # Custom model and category
#   MODEL=Qwen3-235B-A22B CATEGORIES="multi_turn_base multi_turn_long_context" ./run_all.sh
#
#   # Custom compression settings
#   COMPRESS_AFTER_TURN=1 KEEP_RECENT_TURNS=2 ./run_all.sh
#
#   # Only run specific step
#   STEP=generate ./run_all.sh
#   STEP=evaluate ./run_all.sh
#   STEP=compare ./run_all.sh
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ---- Configuration (override with env vars) ----
MODEL="${MODEL:-Qwen3-30B-A3B}"
CATEGORIES="${CATEGORIES:-multi_turn_base}"
COMPRESS_AFTER_TURN="${COMPRESS_AFTER_TURN:-2}"
KEEP_RECENT_TURNS="${KEEP_RECENT_TURNS:-1}"
COMPRESS_MODE="${COMPRESS_MODE:-turn}"
TOKEN_THRESHOLD="${TOKEN_THRESHOLD:-2000}"
STEP="${STEP:-all}"

# vLLM endpoint
export VLLM_API_BASE="${VLLM_API_BASE:-http://localhost:8005/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
# Optional: proxy URL for remote access
# export PROXY_URL="http://39.107.121.24:16003/v1"

# ---- Derived settings ----
CATEGORY_ARGS=""
for cat in $CATEGORIES; do
    CATEGORY_ARGS="$CATEGORY_ARGS --test-category $cat"
done

COMPRESS_ARGS="--compress-after-turn $COMPRESS_AFTER_TURN --keep-recent-turns $KEEP_RECENT_TURNS --compress-mode $COMPRESS_MODE --token-threshold $TOKEN_THRESHOLD"

echo "============================================================"
echo "  BFCL Compression Benchmark"
echo "============================================================"
echo "  Model:               $MODEL"
echo "  Categories:          $CATEGORIES"
echo "  Compress after turn: $COMPRESS_AFTER_TURN"
echo "  Keep recent turns:   $KEEP_RECENT_TURNS"
echo "  Compress mode:       $COMPRESS_MODE"
echo "  vLLM API:            $VLLM_API_BASE"
echo "  Step:                $STEP"
echo "============================================================"
echo ""

run_generate() {
    echo "[1/3] Generating responses (baseline + compressed)..."
    python run.py generate \
        --model "$MODEL" \
        $CATEGORY_ARGS \
        --mode both \
        $COMPRESS_ARGS \
        --allow-overwrite
}

run_evaluate() {
    echo "[2/3] Evaluating results..."
    python run.py evaluate \
        --model "$MODEL" \
        $CATEGORY_ARGS \
        --mode both \
        $COMPRESS_ARGS
}

run_compare() {
    echo "[3/3] Comparing results..."
    python run.py compare \
        --model "$MODEL" \
        $CATEGORY_ARGS \
        --mode both \
        $COMPRESS_ARGS
}

case "$STEP" in
    generate)  run_generate ;;
    evaluate)  run_evaluate ;;
    compare)   run_compare ;;
    all)
        run_generate
        run_evaluate
        run_compare
        ;;
    *)
        echo "Unknown step: $STEP (use generate|evaluate|compare|all)"
        exit 1
        ;;
esac

echo ""
echo "============================================================"
echo "  Done! Results are in: $SCRIPT_DIR/results/"
echo "============================================================"
