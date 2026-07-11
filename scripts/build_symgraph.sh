#!/bin/bash
# SYMGRAPH Index Building Script
# Usage: bash build_symgraph.sh [cold_start_size] [output_suffix]
# Example: bash build_symgraph.sh 5000 _cs5k

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# Parameters (modify these as needed)
COLD_START_SIZE=${1:-1000}      # Default: 1000, override with first argument
OUTPUT_SUFFIX=${2:-""}           # Default: empty, override with second argument
DATASET="webvid-2.5M"
DIST="$(dataset_dist "${DATASET}")"
M_BRIDGE=100
M_PJBP=35
BUILD_M_PJBP=$((M_PJBP / 2))
if [ "${BUILD_M_PJBP}" -lt 1 ]; then
    BUILD_M_PJBP=1
fi
L_PJPQ=500
NUM_THREADS=32

# Data paths
KEY_DATA="${SYMGRAPH_DATA_ROOT}/clip-webvid-2.5M/base.2.5M.fbin"
QUERY_DATA="${SYMGRAPH_DATA_ROOT}/clip-webvid-2.5M/query.train.slice10.fbin"
INDEX_OUTPUT="${SYMGRAPH_ROOT}/data/symgraph${OUTPUT_SUFFIX}.index"

ensure_dir "${SYMGRAPH_ROOT}/data"

echo "============================================"
echo "SYMGRAPH Build (cold_start=${COLD_START_SIZE})"
echo "============================================"
echo "Start time: $(date)"
echo "Distance: ${DIST}"
echo "Key data: ${KEY_DATA}"
echo "Query data: ${QUERY_DATA}"
echo "Output index: ${INDEX_OUTPUT}"
echo "Cold start size: ${COLD_START_SIZE}"
echo "Build M_pjbp: ${BUILD_M_PJBP}"
echo ""

cd "${SYMGRAPH_BUILD_DIR}"

./tests/test_build_symgraph \
  --data_type float \
  --dist "${DIST}" \
  --key_data_path "${KEY_DATA}" \
  --query_data_path "${QUERY_DATA}" \
  --index_save_path "${INDEX_OUTPUT}" \
  --M_bridge ${M_BRIDGE} \
  --M_pjbp ${BUILD_M_PJBP} \
  --L_pjpq ${L_PJPQ} \
  --cold_start_size ${COLD_START_SIZE} \
  -T ${NUM_THREADS}

echo ""
echo "Build done: $(date)"
