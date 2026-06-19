#!/usr/bin/env python3
"""
merge_parquet_parts.py
----------------------
Concatenate partial parquet files produced by parallel format_to_parquet.py
workers into a single, event-shuffled output.

Usage
-----
    python merge_parquet_parts.py \\
        --output RMDC26_Experienced_Data.parquet \\
        --n-workers 16

Expects files named:
    RMDC26_Experienced_Data.part000.parquet
    RMDC26_Experienced_Data.part001.parquet
    ...
    RMDC26_Experienced_Data.part015.parquet

and corresponding *_name_manifest.csv files.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import yaml


def main():
    parser = argparse.ArgumentParser(description="Merge partial parquet outputs from parallel format_to_parquet workers.")
    parser.add_argument("--config", default=None,
                        help="Path to YAML config file (reads 'output' and 'full_output' keys).")
    parser.add_argument("--output", default=None,
                        help="Final output parquet path (overrides YAML).")
    parser.add_argument("--full-output", default=None,
                        help="Optional final output path for the full unfiltered parquet dataframe.")
    parser.add_argument("--n-workers", type=int, required=True,
                        help="Number of workers (array size) used in the parallel run.")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for event-level shuffle (default: 42).")
    args = parser.parse_args()

    # Read output paths from YAML if not provided on CLI
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            yaml_cfg = yaml.safe_load(f)
        if args.output is None:
            args.output = yaml_cfg.get('output')
        if args.full_output is None:
            args.full_output = yaml_cfg.get('full_output') or args.output

    base, ext = os.path.splitext(args.output)
    part_paths = [f"{base}.part{i:03d}{ext}" for i in range(args.n_workers)]
    manifest_paths = [f"{base}.part{i:03d}_name_manifest.csv" for i in range(args.n_workers)]

    # Check all parts exist
    missing = [p for p in part_paths if not os.path.exists(p)]
    if missing:
        print(f"ERROR: {len(missing)} part file(s) missing:")
        for p in missing:
            print(f"  {p}")
        sys.exit(1)
        
    full_part_paths = []
    if args.full_output:
        full_base, full_ext = os.path.splitext(args.full_output)
        full_part_paths = [f"{full_base}.part{i:03d}{full_ext}" for i in range(args.n_workers)]
        missing_full = [p for p in full_part_paths if not os.path.exists(p)]
        if missing_full:
            print(f"ERROR: {len(missing_full)} full output part file(s) missing:")
            for p in missing_full:
                print(f"  {p}")
            sys.exit(1)

    # Load and concatenate
    print(f"Merging {args.n_workers} parts into {args.output} ...")
    dfs = []
    manifests = []
    for i, (pp, mp) in enumerate(zip(part_paths, manifest_paths)):
        df = pd.read_parquet(pp, engine="pyarrow")
        dfs.append(df)
        print(f"  part {i:03d}: {len(df['name'].unique())} events, {len(df)} rows")
        if os.path.exists(mp):
            manifests.append(pd.read_csv(mp))

    final_df = pd.concat(dfs, ignore_index=True)

    # Shuffle at event level (observations within each event stay together)
    unique_names = final_df["name"].unique()
    rng = np.random.default_rng(seed=args.seed)
    rng.shuffle(unique_names)
    name_order = {name: idx for idx, name in enumerate(unique_names)}
    final_df = final_df.iloc[
        final_df["name"].map(name_order).argsort(kind="stable")
    ].reset_index(drop=True)

    final_df.to_parquet(args.output, engine="pyarrow")
    print(f"\nSaved {len(final_df)} rows ({len(unique_names)} events) to {args.output}")

    # Merge manifests
    if manifests:
        merged_manifest = pd.concat(manifests, ignore_index=True)
        manifest_out = f"{base}_name_manifest.csv"
        merged_manifest.to_csv(manifest_out, index=False)
        print(f"Merged name manifest written to {manifest_out}")

    print("Done.")


if __name__ == "__main__":
    main()
