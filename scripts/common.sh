#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYMGRAPH_ROOT="${SYMGRAPH_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
SYMGRAPH_BUILD_DIR="${BUILD_DIR:-${SYMGRAPH_ROOT}/build}"
SYMGRAPH_DATA_ROOT="${DATA_ROOT:-${SYMGRAPH_ROOT}/datasets}"
SYMGRAPH_LOG_DIR="${LOG_DIR:-${SYMGRAPH_ROOT}/logs}"
SYMGRAPH_RESULT_DIR="${RESULT_DIR:-${SYMGRAPH_ROOT}/result}"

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
