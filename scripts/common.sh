#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYNAPSE_ROOT="${SYNAPSE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
SYNAPSE_BUILD_DIR="${BUILD_DIR:-${SYNAPSE_ROOT}/build}"
SYNAPSE_DATA_ROOT="${DATA_ROOT:-${SYNAPSE_ROOT}/datasets}"
SYNAPSE_LOG_DIR="${LOG_DIR:-${SYNAPSE_ROOT}/logs}"
SYNAPSE_RESULT_DIR="${RESULT_DIR:-${SYNAPSE_ROOT}/result}"

ensure_dir() {
    mkdir -p "$1"
}

dataset_dist() {
    local dataset="$1"
    case "${dataset}" in
        t2i-10M)
            echo "ip"
            ;;
        webvid-2.5M|laion-10M|laion-25M)
            echo "cosine"
            ;;
        *)
            echo "unsupported dataset for distance metric: ${dataset}" >&2
            return 1
            ;;
    esac
}
