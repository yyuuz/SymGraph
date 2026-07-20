#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

ROOT="${SYMGRAPH_ROOT}"
BUILD_DIR="${SYMGRAPH_BUILD_DIR}"
INPUT_ROOT="${SYMGRAPH_DATA_ROOT}"
STREAM_INPUT_ROOT="${INPUT_ROOT}/streamtest/webvid"
RUNS_ROOT="${ROOT}/data/streamtest/webvid/symgraph/runs"
GT_DIR="${STREAM_INPUT_ROOT}/gt"

RUN_ID=${1:-$(date +%Y%m%d_%H%M%S)}
INSERT_THREADS=${2:-64}
SEARCH_THREADS=${3:-1}
OUTPUT_ROOT="${RUNS_ROOT}/${RUN_ID}"
LATEST_LINK="${ROOT}/data/streamtest/webvid/symgraph/latest"
RESUME_CHECKPOINT_DIR="${ROOT}/data/streamtest/webvid/symgraph/run/checkpoints/base_1250000"
RESUME_INDEX_PATH="${RESUME_CHECKPOINT_DIR}/symgraph.index"
RESUME_BASE_SIZE=1250000
RESUME_INSERT_SECONDS=0
RESUME_SETUP_SECONDS=0

K0_PATH="${STREAM_INPUT_ROOT}/K0.fbin"
KSTREAM_PATH="${STREAM_INPUT_ROOT}/Kstream.fbin"
QUERY_TRAIN_PATH="${INPUT_ROOT}/clip-webvid-2.5M/query.train.slice50.fbin"
QUERY_EVAL_PATH="${INPUT_ROOT}/clip-webvid-2.5M/query.10k.fbin"

DATA_TYPE="float"
DATASET="webvid-2.5M"
DIST="$(dataset_dist "${DATASET}")"
M_BRIDGE=100
M_PJBP=35
L_PJPQ=500
COLD_START_SIZE=1000
BATCH_SIZE=25000
K=10
CHECKPOINTS=(1250000 1375500 1501000 1626500 1877500 2128500 2505000)
L_VALUES=(50 60 70 80 90 100 120 150 200 260 320 400 500)

CSV_PATH="${OUTPUT_ROOT}/symgraph_webvid_streaming_insert.csv"
LOG_PATH="${OUTPUT_ROOT}/symgraph_webvid_streaming_insert.log"

for value_name in INSERT_THREADS SEARCH_THREADS; do
  value="${!value_name}"
  if ! [[ "${value}" =~ ^[0-9]+$ ]] || [[ "${value}" -le 0 ]]; then
    echo "${value_name} must be a positive integer; got: ${value}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_ROOT}"
mkdir -p "${OUTPUT_ROOT}/checkpoints"
ln -sfn "${OUTPUT_ROOT}" "${LATEST_LINK}"

if [[ ! -x "${BUILD_DIR}/tests/test_streaming_insert_symgraph" ]]; then
  echo "Missing binary: ${BUILD_DIR}/tests/test_streaming_insert_symgraph. Build the repository first." >&2
  exit 1
fi
if [[ ! -f "${RESUME_INDEX_PATH}" ]]; then
  echo "Resume checkpoint does not exist: ${RESUME_INDEX_PATH}" >&2
  exit 1
fi

echo "============================================"
echo "SYMGRAPH WebVid Streaming Insert"
echo "============================================"
echo "Start time: $(date)"
echo "Run ID: ${RUN_ID}"
echo "Resume mode: on"
echo "Resume checkpoint: ${RESUME_INDEX_PATH}"
echo "Resume base size: ${RESUME_BASE_SIZE}"
echo "Resume setup seconds: ${RESUME_SETUP_SECONDS}"
echo "K0: ${K0_PATH}"
echo "Kstream: ${KSTREAM_PATH}"
echo "Train query: ${QUERY_TRAIN_PATH}"
echo "Eval query: ${QUERY_EVAL_PATH}"
echo "GT dir: ${GT_DIR}"
echo "Output dir: ${OUTPUT_ROOT}"
echo "Latest link: ${LATEST_LINK}"
echo "CSV: ${CSV_PATH}"
echo "Insert/setup threads: ${INSERT_THREADS}"
echo "Search threads: ${SEARCH_THREADS}"
echo "Checkpoints: ${CHECKPOINTS[*]}"
echo "L values: ${L_VALUES[*]}"
echo ""

cd "${BUILD_DIR}"

./tests/test_streaming_insert_symgraph \
  --data_type "${DATA_TYPE}" \
  --dist "${DIST}" \
  --key_init_path "${K0_PATH}" \
  --key_stream_path "${KSTREAM_PATH}" \
  --query_train_path "${QUERY_TRAIN_PATH}" \
  --query_eval_path "${QUERY_EVAL_PATH}" \
  --gt_dir "${GT_DIR}" \
  --output_dir "${OUTPUT_ROOT}" \
  --csv_path "${CSV_PATH}" \
  --resume_index_path "${RESUME_INDEX_PATH}" \
  --resume_base_size "${RESUME_BASE_SIZE}" \
  --resume_insert_seconds "${RESUME_INSERT_SECONDS}" \
  --resume_setup_seconds "${RESUME_SETUP_SECONDS}" \
  --checkpoint_base_sizes "${CHECKPOINTS[@]}" \
  --L_pq "${L_VALUES[@]}" \
  --M_bridge "${M_BRIDGE}" \
  --M_pjbp "${M_PJBP}" \
  --L_pjpq "${L_PJPQ}" \
  --cold_start_size "${COLD_START_SIZE}" \
  --batch_size "${BATCH_SIZE}" \
  --k "${K}" \
  --search_threads "${SEARCH_THREADS}" \
  -T "${INSERT_THREADS}" | tee "${LOG_PATH}"

echo ""
echo "End time: $(date)"
echo "Log saved to: ${LOG_PATH}"
echo "CSV saved to: ${CSV_PATH}"
echo "Run dir: ${OUTPUT_ROOT}"
