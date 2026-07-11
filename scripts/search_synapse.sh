#!/bin/bash
# SYNAPSE Search Script
# Usage: bash search_synapse.sh [index_suffix] [result_suffix]
# Example: bash search_synapse.sh _cs5k _cs5k

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# Parameters
INDEX_SUFFIX=${1:-""}           # Default: empty, override with first argument
RESULT_SUFFIX=${2:-"${INDEX_SUFFIX}"}  # Default: same as index_suffix
DATASET="webvid-2.5M"
DIST="$(dataset_dist "${DATASET}")"
NUM_THREADS=1
L_VALUES="10 20 50 100 200 500 1000"
K=10

# Data paths
KEY_DATA="${SYNAPSE_DATA_ROOT}/clip-webvid-2.5M/base.2.5M.fbin"
QUERY_DATA="${SYNAPSE_DATA_ROOT}/clip-webvid-2.5M/query.10k.fbin"
GT_DATA="${SYNAPSE_DATA_ROOT}/clip-webvid-2.5M/gt.10k.ibin"
INDEX_PATH="${SYNAPSE_ROOT}/data/synapse${INDEX_SUFFIX}.index"
RESULT_CSV="${SYNAPSE_RESULT_DIR}/synapse${RESULT_SUFFIX}_T${NUM_THREADS}.csv"

ensure_dir "${SYNAPSE_RESULT_DIR}"

echo "============================================"
echo "SYNAPSE Search (index=${INDEX_SUFFIX})"
echo "============================================"
echo "Start time: $(date)"
echo "Distance: ${DIST}"
echo "Index: ${INDEX_PATH}"
echo "Result: ${RESULT_CSV}"
echo "L values: ${L_VALUES}"
echo ""

cd "${SYNAPSE_BUILD_DIR}"

./tests/test_search_synapse \
  --data_type float \
  --dist "${DIST}" \
  --key_data_path "${KEY_DATA}" \
  --query_path "${QUERY_DATA}" \
  --index_path "${INDEX_PATH}" \
  --gt_path "${GT_DATA}" \
  --evaluation_save_path "${RESULT_CSV}" \
  --L_pq ${L_VALUES} \
  --k ${K} \
  -T ${NUM_THREADS}

echo ""
echo "Search done: $(date)"
echo "Results saved to: ${RESULT_CSV}"
