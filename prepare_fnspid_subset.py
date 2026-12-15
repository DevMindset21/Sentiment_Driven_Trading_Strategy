"""Stream a compact, reproducible FNSPID news sample from Hugging Face Parquet."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_url


SOURCE_REPO = "sabareesh88/FNSPID_nasdaq"
START_DATE = "2004-01-01"
END_DATE_EXCLUSIVE = "2024-01-01"
SAMPLE_RATE = 1.0
SAMPLE_SEED = "fnspid-2004-2023-v1"
STREAM_BATCH_SIZE = 10_000
OUTPUT_PATH = Path("Data/FNSPID/Stock_news/fnspid_2004_2023_sample.csv.gz")
MANIFEST_PATH = Path("Data/FNSPID/Stock_news/fnspid_2004_2023_manifest.json")
COLUMNS = ["Date", "Article_title", "Stock_symbol"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a date-filtered, three-column FNSPID sample without fetching the full CSV."
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--sample-rate", type=float, default=SAMPLE_RATE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.sample_rate <= 1:
        raise ValueError("--sample-rate must be greater than 0 and at most 1")

    api = HfApi()
    revision = api.dataset_info(SOURCE_REPO).sha
    files = api.list_repo_files(SOURCE_REPO, repo_type="dataset", revision=revision)
    parquet_paths = [
        path for path in files if path.lower().endswith(".parquet") and "/data/" in f"/{path.lower()}"
    ]
    if not parquet_paths:
        raise RuntimeError(f"No Parquet shards found in {SOURCE_REPO}@{revision}")
    parquet_urls = [
        hf_hub_url(
            repo_id=SOURCE_REPO,
            filename=path,
            repo_type="dataset",
            revision=revision,
        )
        for path in parquet_paths
    ]

    # The Parquet reader projects the requested fields and applies row-group filters
    # remotely where the file metadata supports it. The client rechecks every date.
    stream = load_dataset(
        "parquet",
        data_files={"train": parquet_urls},
        split="train",
        streaming=True,
        columns=COLUMNS,
        filters=[
            ("Date", ">=", START_DATE),
            ("Date", "<", END_DATE_EXCLUSIVE),
        ],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    source_rows_in_window = 0
    sampled_rows = 0
    first_date: str | None = None
    last_date: str | None = None
    seed = int.from_bytes(
        hashlib.blake2b(SAMPLE_SEED.encode("utf-8"), digest_size=8).digest(),
        byteorder="big",
    )
    rng = np.random.default_rng(seed)
    scanned_rows = 0

    with gzip.open(args.output, "wt", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        for batch in stream.iter(batch_size=STREAM_BATCH_SIZE):
            frame = pd.DataFrame(batch)
            row_count = len(frame)
            date_values = frame["Date"].fillna("").astype(str).str.strip()
            date_keys = date_values.str.slice(0, 10)
            dates = pd.to_datetime(date_keys, format="%Y-%m-%d", errors="coerce")
            titles = frame["Article_title"].fillna("").astype(str).str.strip()
            tickers = frame["Stock_symbol"].fillna("").astype(str).str.strip().str.upper()
            valid = (
                (dates >= pd.Timestamp(START_DATE))
                & (dates < pd.Timestamp(END_DATE_EXCLUSIVE))
                & titles.ne("")
                & tickers.ne("")
            )
            source_rows_in_window += int(valid.sum())
            selected = valid.to_numpy()
            if args.sample_rate < 1.0:
                selected &= rng.random(row_count) < args.sample_rate
            if selected.any():
                selected_indexes = np.flatnonzero(selected)
                for index in selected_indexes:
                    writer.writerow(
                        {
                            "Date": date_values.iat[index],
                            "Article_title": titles.iat[index],
                            "Stock_symbol": tickers.iat[index],
                        }
                    )
                sampled_rows += int(len(selected_indexes))
            if valid.any():
                batch_first = str(date_keys[valid].min())
                batch_last = str(date_keys[valid].max())
                first_date = batch_first if first_date is None else min(first_date, batch_first)
                last_date = batch_last if last_date is None else max(last_date, batch_last)
            scanned_rows += row_count
            if scanned_rows % 500_000 < row_count:
                print(
                    f"Scanned {scanned_rows:,} source rows; "
                    f"{source_rows_in_window:,} eligible in range; {sampled_rows:,} retained"
                )

    manifest = {
        "source_dataset": SOURCE_REPO,
        "source_revision": revision,
        "date_start_inclusive": START_DATE,
        "date_end_exclusive": END_DATE_EXCLUSIVE,
        "actual_date_start": first_date,
        "actual_date_end": last_date,
        "columns": COLUMNS,
        "sample_rate": args.sample_rate,
        "sample_seed": SAMPLE_SEED if args.sample_rate < 1.0 else None,
        "eligible_rows_in_date_window": source_rows_in_window,
        "rows_retained": sampled_rows,
        "output": str(args.output),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
