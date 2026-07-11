import argparse
import glob
import os
import re
import struct

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stream NPY shards into a single FBIN file without loading all shards into memory."
    )
    parser.add_argument("--input_glob", required=True, help="Glob for input NPY shards.")
    parser.add_argument("--output_fbin", required=True, help="Output .fbin path.")
    parser.add_argument("--expected_dim", type=int, default=512, help="Expected vector dimension.")
    parser.add_argument("--start_shard", type=int, default=None, help="Inclusive shard id lower bound.")
    parser.add_argument("--end_shard", type=int, default=None, help="Inclusive shard id upper bound.")
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32"],
        help="Output dtype. Only float32 is supported by current pipeline.",
    )
    return parser.parse_args()


def extract_shard_id(path):
    match = re.search(r"_(\d+)\.npy$", os.path.basename(path))
    if match is None:
        raise ValueError(f"Cannot parse shard id from filename: {path}")
    return int(match.group(1))


def discover_shards(input_glob, start_shard, end_shard):
    shards = sorted(glob.glob(input_glob))
    if not shards:
        raise FileNotFoundError(f"No shards matched: {input_glob}")

    if start_shard is None and end_shard is None:
        return shards

    filtered = []
    for path in shards:
        shard_id = extract_shard_id(path)
        if start_shard is not None and shard_id < start_shard:
            continue
        if end_shard is not None and shard_id > end_shard:
            continue
        filtered.append(path)

    if not filtered:
        raise FileNotFoundError(
            f"No shards remained after filtering {input_glob} with range [{start_shard}, {end_shard}]"
        )

    return filtered


def inspect_shards(shards, expected_dim):
    total = 0
    detected_dim = None

    for path in shards:
        arr = np.load(path, mmap_mode="r")
        if arr.ndim != 2:
            raise ValueError(f"Shard must be 2D: {path}, got shape {arr.shape}")

        rows, dim = arr.shape
        if detected_dim is None:
            detected_dim = dim
        elif detected_dim != dim:
            raise ValueError(
                f"Dimension mismatch: expected consistent dim={detected_dim}, got {dim} in {path}"
            )

        if expected_dim is not None and dim != expected_dim:
            raise ValueError(f"Unexpected dim in {path}: got {dim}, expected {expected_dim}")

        total += rows

    return total, detected_dim


def write_fbin(shards, output_fbin, total_rows, dim):
    os.makedirs(os.path.dirname(output_fbin), exist_ok=True)

    with open(output_fbin, "wb") as f:
        f.write(struct.pack("II", total_rows, dim))

        written_rows = 0
        for idx, path in enumerate(shards):
            arr = np.load(path, mmap_mode="r")
            arr = np.asarray(arr, dtype=np.float32, order="C")
            arr.tofile(f)
            written_rows += arr.shape[0]
            print(
                f"[{idx + 1}/{len(shards)}] wrote {path} rows={arr.shape[0]} cumulative_rows={written_rows}"
            )


def main():
    args = parse_args()
    shards = discover_shards(args.input_glob, args.start_shard, args.end_shard)
    total_rows, dim = inspect_shards(shards, args.expected_dim)

    print(f"shards={len(shards)} total_rows={total_rows} dim={dim}")
    write_fbin(shards, args.output_fbin, total_rows, dim)
    print(f"done: {args.output_fbin}")


if __name__ == "__main__":
    main()
