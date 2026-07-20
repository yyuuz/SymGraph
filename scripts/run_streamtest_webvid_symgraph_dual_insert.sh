#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

ROOT="${SYMGRAPH_ROOT}"
BUILD_DIR="${SYMGRAPH_BUILD_DIR}"
INPUT_ROOT="${SYMGRAPH_DATA_ROOT}"
STREAM_INPUT_ROOT="${INPUT_ROOT}/streamtest/webvid"
RUNS_ROOT="${ROOT}/data/streamtest/webvid/symgraph/dual_runs"
LATEST_LINK="${ROOT}/data/streamtest/webvid/symgraph/dual_latest"

RUN_ID=${1:-$(date +%Y%m%d_%H%M%S)}
BUILD_THREADS=${2:-64}
SEARCH_THREADS=${3:-64}
OUTPUT_ROOT="${RUNS_ROOT}/${RUN_ID}"
CSV_PATH="${OUTPUT_ROOT}/symgraph_webvid_dual_stream.csv"
LOG_PATH="${OUTPUT_ROOT}/symgraph_webvid_dual_stream.log"

K0_PATH="${STREAM_INPUT_ROOT}/K0.fbin"
KSTREAM_PATH="${STREAM_INPUT_ROOT}/Kstream.fbin"
QUERY_TRAIN_PATH="${INPUT_ROOT}/clip-webvid-2.5M/query.train.slice50.fbin"
QUERY_EVAL_PATH="${INPUT_ROOT}/clip-webvid-2.5M/query.10k.fbin"
GT_DIR="${STREAM_INPUT_ROOT}/gt"

DATA_TYPE="float"
DATASET="webvid-2.5M"
DIST="$(dataset_dist "${DATASET}")"
INITIAL_QUERY_SIZE=625085
M_BRIDGE=100
M_PJBP=35
L_PJPQ=500
COLD_START_SIZE=1000
K=10
PROGRESS_INTERVAL=25000
CHECKPOINT_BASE_SIZES=(1250000 1375500 1501000 1626500 1877500 2128500 2505000)
CHECKPOINT_QUERY_SIZES=(625085 729266 833447 937628 1041809 1145990 1250170)
L_VALUES=(50 60 70 80 90 100 120 150 200 260 320 400 500)

for value in "${BUILD_THREADS}" "${SEARCH_THREADS}"; do
  if ! [[ "${value}" =~ ^[0-9]+$ ]] || [[ "${value}" -le 0 ]]; then
    echo "Thread counts must be positive integers; got: ${value}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_ROOT}"
mkdir -p "${OUTPUT_ROOT}/checkpoints"
ln -sfn "${OUTPUT_ROOT}" "${LATEST_LINK}"

if [[ ! -x "${BUILD_DIR}/tests/test_streaming_dual_insert_symgraph" ]]; then
  echo "Missing binary: ${BUILD_DIR}/tests/test_streaming_dual_insert_symgraph" >&2
  exit 1
fi

for path in "${K0_PATH}" "${KSTREAM_PATH}" "${QUERY_TRAIN_PATH}" "${QUERY_EVAL_PATH}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing required file: ${path}" >&2
    exit 1
  fi
done

{
  echo "============================================"
  echo "SYMGRAPH WebVid Dual-Stream Insert"
  echo "============================================"
  echo "Start time: $(date)"
  echo "Run ID: ${RUN_ID}"
  echo "Build threads: ${BUILD_THREADS}"
  echo "Search threads: ${SEARCH_THREADS}"
  echo "K0: ${K0_PATH}"
  echo "Kstream: ${KSTREAM_PATH}"
  echo "Train query: ${QUERY_TRAIN_PATH}"
  echo "Eval query: ${QUERY_EVAL_PATH}"
  echo "GT dir: ${GT_DIR}"
  echo "Output dir: ${OUTPUT_ROOT}"
  echo "Latest link: ${LATEST_LINK}"
  echo "CSV: ${CSV_PATH}"
  echo "Checkpoint base sizes: ${CHECKPOINT_BASE_SIZES[*]}"
  echo "Checkpoint query sizes: ${CHECKPOINT_QUERY_SIZES[*]}"
  echo "L values: ${L_VALUES[*]}"
  echo ""

  cd "${BUILD_DIR}"

  ./tests/test_streaming_dual_insert_symgraph \
    --data_type "${DATA_TYPE}" \
    --dist "${DIST}" \
    --key_init_path "${K0_PATH}" \
    --key_stream_path "${KSTREAM_PATH}" \
    --query_train_path "${QUERY_TRAIN_PATH}" \
    --query_eval_path "${QUERY_EVAL_PATH}" \
    --gt_dir "${GT_DIR}" \
    --output_dir "${OUTPUT_ROOT}" \
    --csv_path "${CSV_PATH}" \
    --initial_query_size "${INITIAL_QUERY_SIZE}" \
    --checkpoint_base_sizes "${CHECKPOINT_BASE_SIZES[@]}" \
    --checkpoint_query_sizes "${CHECKPOINT_QUERY_SIZES[@]}" \
    --L_pq "${L_VALUES[@]}" \
    --M_bridge "${M_BRIDGE}" \
    --M_pjbp "${M_PJBP}" \
    --L_pjpq "${L_PJPQ}" \
    --cold_start_size "${COLD_START_SIZE}" \
    --k "${K}" \
    --build_threads "${BUILD_THREADS}" \
    --search_threads "${SEARCH_THREADS}" \
    --progress_interval "${PROGRESS_INTERVAL}"

  echo ""
  echo "End time: $(date)"
  echo "Log saved to: ${LOG_PATH}"
  echo "CSV saved to: ${CSV_PATH}"
  echo "Run dir: ${OUTPUT_ROOT}"
} 2>&1 | tee "${LOG_PATH}"
