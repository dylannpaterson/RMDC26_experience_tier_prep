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
        if yaml_cfg:
            # Check if there is a section for this script and merge it
            script_name = os.path.basename(sys.argv[0]).split('.')[0]
            script_cfg = yaml_cfg.get(script_name, {})
            if isinstance(script_cfg, dict):
                merged_cfg = yaml_cfg.copy()
                merged_cfg.update(script_cfg)
                yaml_cfg = merged_cfg
        if args.output is None:
            args.output = yaml_cfg.get('output')
        if args.full_output is None:
            args.full_output = yaml_cfg.get('full_output') or args.output

    base, ext = os.path.splitext(args.output)
    part_paths = [f"{base}.part{i:03d}{ext}" for i in range(args.n_workers)]
    manifest_paths = [f"{base}.part{i:03d}_name_manifest.csv" for i in range(args.n_workers)]

    # Check all parts exist (warn on missing, skip empty workers)
    missing = [p for p in part_paths if not os.path.exists(p)]
    if missing:
        print(f"WARNING: {len(missing)} part file(s) missing (workers with no data):")
        for p in missing:
            print(f"  {p}")
        # Remove missing from the list so we don't try to read them
        part_paths = [p for p in part_paths if os.path.exists(p)]
        manifest_paths = [mp for mp in manifest_paths if os.path.exists(mp)]

    full_part_paths = []
    if args.full_output:
        full_base, full_ext = os.path.splitext(args.full_output)
        full_part_paths = [f"{full_base}.part{i:03d}{full_ext}" for i in range(args.n_workers)]
        missing_full = [p for p in full_part_paths if not os.path.exists(p)]
        if missing_full:
            print(f"WARNING: {len(missing_full)} full output part file(s) missing (workers with no data):")
            for p in missing_full:
                print(f"  {p}")
            # Remove missing full parts
            full_part_paths = [p for p in full_part_paths if os.path.exists(p)]

    # Load and concatenate
    print(f"Merging {len(part_paths)} part file(s) into {args.output} ...")
    dfs = []
    manifests = []
    for i, pp in enumerate(part_paths):
        df = pd.read_parquet(pp, engine="pyarrow")
        dfs.append(df)
        n_events = len(df['name'].unique()) if len(df) > 0 else 0
        print(f"  part {i:03d}: {n_events} events, {len(df)} rows")
    # Merge manifests (may be fewer than parts if some workers had no data)
    for mp in manifest_paths:
        if os.path.exists(mp):
            manifests.append(pd.read_csv(mp))

    final_df = pd.concat(dfs, ignore_index=True)

    # Shuffle at event level (observations within each event stay together)
    unique_names = np.array(final_df["name"].unique())
    rng = np.random.default_rng(seed=args.seed)
    rng.shuffle(unique_names)
    name_order = {name: idx for idx, name in enumerate(unique_names)}
    final_df = final_df.iloc[
        final_df["name"].map(name_order).argsort(kind="stable")
    ].reset_index(drop=True)

    final_df.to_parquet(args.output, engine="pyarrow")
    print(f"\nSaved {len(final_df)} rows ({len(unique_names)} events) to {args.output}")

    # Merge full (secrets) output
    if args.full_output and full_part_paths:
        print(f"Merging {len(full_part_paths)} full output parts into {args.full_output} ...")
        full_dfs = []
        for i, pp in enumerate(full_part_paths):
            df = pd.read_parquet(pp, engine="pyarrow")
            full_dfs.append(df)
            n_events = len(df['name'].unique()) if len(df) > 0 else 0
            print(f"  full part {i:03d}: {n_events} events, {len(df)} rows")
        full_df = pd.concat(full_dfs, ignore_index=True)
        # Apply the same global event-level shuffle so names/rows align with the main parquet file
        full_df = full_df.iloc[
            full_df["name"].map(name_order).argsort(kind="stable")
        ].reset_index(drop=True)
        full_df.to_parquet(args.full_output, engine="pyarrow")
        print(f"\nSaved {len(full_df)} rows ({len(full_df['name'].unique())} events) to {args.full_output}")
    elif args.full_output:
        print(f"\nWARNING: No full output parts found for {args.full_output}")

    # Merge manifests
    if manifests:
        merged_manifest = pd.concat(manifests, ignore_index=True)
        manifest_out = f"{base}_name_manifest.csv"
        merged_manifest.to_csv(manifest_out, index=False)
        print(f"Merged name manifest written to {manifest_out}")

    print("Done.")


if __name__ == "__main__":
    main()
