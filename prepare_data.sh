#!/bin/bash

set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Please provide the dataset name with t2i-10M | laion-10M | webvid-2.5M"
    exit 1
fi

dataset="$1"
if [ "${dataset}" != "t2i-10M" ] && [ "${dataset}" != "laion-10M" ] && [ "${dataset}" != "webvid-2.5M" ]; then
    echo "Invalid dataset name in [t2i-10M, laion-10M, webvid-2.5M]"
    exit 1
fi

mkdir -p data

download_if_missing() {
    local url="$1"
    local output="$2"
    mkdir -p "$(dirname "${output}")"
    if [ -f "${output}" ]; then
        echo "Skip existing file: ${output}"
        return
    fi
    echo "Downloading ${url}"
    curl -L -o "${output}" "${url}"
}

download_range_if_missing() {
    local url="$1"
    local output="$2"
    local end_byte="$3"
    mkdir -p "$(dirname "${output}")"
    if [ -f "${output}" ]; then
        echo "Skip existing file: ${output}"
        return
    fi
    echo "Downloading byte range 0-${end_byte}: ${url}"
    curl -L -r "0-${end_byte}" -o "${output}" "${url}"
}

if [ "${dataset}" = "t2i-10M" ]; then
    prefix="data/t2i-10M"
    mkdir -p "${prefix}"
    need_size=$((200 * 4 * 10000000 + 8 - 1))
    query_10k_size=$((200 * 4 * 10000 + 8 - 1))
    download_range_if_missing "https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.10M.fbin" "${prefix}/base.10M.fbin" "${need_size}"
    download_range_if_missing "https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/query.learn.50M.fbin" "${prefix}/query.train.10M.fbin" "${need_size}"
    download_range_if_missing "https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/query.public.100K.fbin" "${prefix}/query.10k.fbin" "${query_10k_size}"
    download_if_missing "https://zenodo.org/records/11090378/files/t2i.gt.10k.ibin?download=1" "${prefix}/gt.10k.ibin"
elif [ "${dataset}" = "laion-10M" ]; then
    prefix="data/laion-10M"
    mkdir -p "${prefix}"
    echo "LAION-10M base and training-query fbin files are usually generated from LAION embedding shards."
    echo "Use tools/export_fbin_from_npy.py or provide prepared files as:"
    echo "  ${prefix}/base.10M.fbin"
    echo "  ${prefix}/query.train.10M.fbin"
    download_if_missing "https://zenodo.org/records/11090378/files/laion.query.10k.fbin?download=1" "${prefix}/query.10k.fbin"
    download_if_missing "https://zenodo.org/records/11090378/files/laion.gt.10k.ibin?download=1" "${prefix}/gt.10k.ibin"
elif [ "${dataset}" = "webvid-2.5M" ]; then
    prefix="data/clip-webvid-2.5M"
    mkdir -p "${prefix}"
    download_if_missing "https://zenodo.org/records/11090378/files/clip.webvid.base.2.5M.fbin?download=1" "${prefix}/base.2.5M.fbin"
    download_if_missing "https://zenodo.org/records/11090378/files/webvid.query.train.2.5M.fbin?download=1" "${prefix}/query.train.2.5M.fbin"
    download_if_missing "https://zenodo.org/records/11090378/files/webvid.query.10k.fbin?download=1" "${prefix}/query.10k.fbin"
    download_if_missing "https://zenodo.org/records/11090378/files/webvid.gt.10k.ibin?download=1" "${prefix}/gt.10k.ibin"
fi

echo "Dataset preparation finished: ${dataset}"
