#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


NUMERIC_COLUMNS = ["QPS", "avg_cmps", "mean_latency_ms", "avg_hops"]


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def stddev(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / len(values))


def recall_column(headers: list[str]) -> str:
    for header in headers:
        if header.startswith("recall@"):
            return header
    raise SystemExit("No recall column found in CSV header.")


def average_rows(rows_list: list[list[dict[str, str]]]) -> tuple[list[str], list[dict[str, str]]]:
    if not rows_list or not rows_list[0]:
        raise SystemExit("Empty CSV rows; cannot average.")

    headers = list(rows_list[0][0].keys())
    for rows in rows_list[1:]:
        other_headers = list(rows[0].keys())
        if other_headers != headers:
            raise SystemExit("CSV headers differ across runs.")
        if len(rows) != len(rows_list[0]):
            raise SystemExit("CSV row counts differ across runs.")

    recall_key = recall_column(headers)
    averaged_rows: list[dict[str, str]] = []
    for idx in range(len(rows_list[0])):
        l_value = rows_list[0][idx]["L_pq"]
        if any(rows[idx]["L_pq"] != l_value for rows in rows_list[1:]):
            raise SystemExit(f"L_pq mismatch detected at row {idx}.")

        out_row: dict[str, str] = {"L_pq": l_value}

        recall_values = [float(rows[idx][recall_key]) for rows in rows_list]
        out_row[recall_key] = f"{mean(recall_values):.6f}"
        out_row[f"{recall_key}_std"] = f"{stddev(recall_values):.6f}"

        for key in NUMERIC_COLUMNS:
            values = [float(rows[idx][key]) for rows in rows_list]
            out_row[key] = f"{mean(values):.6f}"
            out_row[f"{key}_std"] = f"{stddev(values):.6f}"

        averaged_rows.append(out_row)

    output_headers = [
        "L_pq",
        "QPS",
        "QPS_std",
        "avg_cmps",
        "avg_cmps_std",
        "mean_latency_ms",
        "mean_latency_ms_std",
        recall_key,
        f"{recall_key}_std",
        "avg_hops",
        "avg_hops_std",
    ]
    return output_headers, averaged_rows


def write_csv(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, csv_paths: list[Path], rows_list: list[list[dict[str, str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run", "csv_path", "avg_qps"])
        for run_id, (csv_path, rows) in enumerate(zip(csv_paths, rows_list), start=1):
            avg_qps = mean([float(row["QPS"]) for row in rows])
            writer.writerow([run_id, str(csv_path), f"{avg_qps:.6f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Average repeated SYMGRAPH search CSV runs.")
    parser.add_argument("--output-csv", required=True, help="Path of averaged output CSV")
    parser.add_argument("--summary-csv", required=True, help="Path of per-run summary CSV")
    parser.add_argument("csv_paths", nargs=3, help="Three raw CSV files from repeated runs")
    args = parser.parse_args()

    csv_paths = [Path(path).resolve() for path in args.csv_paths]
    rows_list = [load_rows(path) for path in csv_paths]
    headers, averaged_rows = average_rows(rows_list)
    write_csv(Path(args.output_csv).resolve(), headers, averaged_rows)
    write_summary(Path(args.summary_csv).resolve(), csv_paths, rows_list)


if __name__ == "__main__":
    main()
