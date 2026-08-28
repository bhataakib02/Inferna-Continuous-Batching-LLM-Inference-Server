#!/usr/bin/env bash
# demo_burst.sh — Fire 20 concurrent requests at Inferna to demonstrate continuous batching.
# Usage: ./scripts/demo_burst.sh [BASE_URL] [API_KEY]
#
# Defaults:
#   BASE_URL = http://localhost:8000
#   API_KEY  = $INFERNA_API_KEY or "demo"

set -euo pipefail

BASE_URL="${1:-http://localhost:8000}"
API_KEY="${2:-${INFERNA_API_KEY:-demo}}"
ENDPOINT="${BASE_URL}/generate"
NUM_REQUESTS=20

PROMPTS=(
  "The capital of France is"
  "Explain quantum computing in one sentence:"
  "Write a haiku about servers:"
  "The largest ocean on Earth is"
  "def fibonacci(n):"
  "Translate to Spanish: Hello, world"
  "What is continuous batching?"
  "The speed of light is approximately"
  "In machine learning, overfitting means"
  "A linked list differs from an array because"
  "The year the Internet was invented:"
  "Explain the CAP theorem briefly:"
  "What causes a segmentation fault?"
  "The chemical formula for water is"
  "Name three sorting algorithms:"
  "What is a transformer model?"
  "The boiling point of water in Celsius is"
  "Explain TCP vs UDP in one line:"
  "What does GPU stand for?"
  "The first programming language was"
)

echo "=============================================="
echo " Inferna Demo Burst — ${NUM_REQUESTS} Concurrent Requests"
echo "=============================================="
echo "Endpoint: ${ENDPOINT}"
echo "API Key:  ${API_KEY:0:4}****"
echo ""
echo "Launching ${NUM_REQUESTS} requests in parallel..."
echo ""

START_TIME=$(date +%s%N)

PIDS=()
TMPDIR_BURST=$(mktemp -d)

for i in $(seq 0 $((NUM_REQUESTS - 1))); do
  PROMPT="${PROMPTS[$i]}"
  (
    RESP=$(curl -s -w "\n%{time_total}" -X POST "${ENDPOINT}" \
      -H "Authorization: Bearer ${API_KEY}" \
      -H "Content-Type: application/json" \
      -d "{\"prompt\": \"${PROMPT}\", \"max_tokens\": 32}" 2>&1)
    echo "${RESP}" > "${TMPDIR_BURST}/resp_${i}.txt"
  ) &
  PIDS+=($!)
done

# Wait for all requests to complete
FAILURES=0
for PID in "${PIDS[@]}"; do
  if ! wait "$PID"; then
    FAILURES=$((FAILURES + 1))
  fi
done

END_TIME=$(date +%s%N)
ELAPSED_MS=$(( (END_TIME - START_TIME) / 1000000 ))

echo "----------------------------------------------"
echo " Results"
echo "----------------------------------------------"
echo "Total wall-clock time: ${ELAPSED_MS} ms"
echo "Requests sent:         ${NUM_REQUESTS}"
echo "Failures:              ${FAILURES}"
echo ""

# Show individual response times
echo "Per-request latencies (seconds):"
for i in $(seq 0 $((NUM_REQUESTS - 1))); do
  if [ -f "${TMPDIR_BURST}/resp_${i}.txt" ]; then
    LATENCY=$(tail -1 "${TMPDIR_BURST}/resp_${i}.txt")
    printf "  Request %2d: %s s\n" "$((i + 1))" "${LATENCY}"
  fi
done

echo ""
echo "Key insight: With continuous batching, all ${NUM_REQUESTS} requests"
echo "are served concurrently — check Grafana for batch_size and GPU util."
echo "=============================================="

# Cleanup
rm -rf "${TMPDIR_BURST}"
