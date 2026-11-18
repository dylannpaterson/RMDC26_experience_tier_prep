#!/usr/bin/env python3
"""
copy_selected_lc_files.py
-------------------------
Copy selected .det.lc files from the cluster into a local folder
organized by simulation.

Uses the manifest CSV to determine which events made it into the
final parquet, then copies their .det.lc files from the gulls_out_dir.

Usage
-----
    python copy_selected_lc_files.py \
        --manifest data/RMDC26_Experienced_Data_name_manifest.csv \
        --output /path/to/output/folder

The output folder will have this structure:
    output/
        RMDC26_CPSQ12101/
            RMDC26_CPSQ12101_407_674_45.det.lc
            RMDC26_CPSQ12101_510_759_4.det.lc
            ...
        RMDC26_CPSQ611101/
            ...
        RMDC26_SPMA03111/
            ...
"""

import argparse
import os
import shutil
import sys

import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Copy selected .det.lc files organized by simulation."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to the name manifest CSV (e.g. data/RMDC26_Experienced_Data_name_manifest.csv)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output folder where simulation subfolders will be created",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be copied without actually copying",
    )
    args = parser.parse_args()

    # ── Load manifest ──────────────────────────────────────────────────
    print(f"Loading manifest: {args.manifest}")
    df = pd.read_csv(args.manifest)
    print(f"  {len(df)} events in manifest")

    # ── Group by simulation ────────────────────────────────────────────
    sims = df.groupby("runname")
    print(f"\n  Simulations found: {len(sims)}")
    for name, group in sims:
        print(f"    {name}: {len(group)} events")

    # ── Copy files ─────────────────────────────────────────────────────
    total_copied = 0
    total_skipped = 0
    total_missing = 0

    for runname, group in sims:
        out_dir = os.path.join(args.output, runname)
        os.makedirs(out_dir, exist_ok=True)

        # All events in this sim share the same gulls_out_dir
        gulls_dir = group["gulls_out_dir"].iloc[0]
        print(f"\n{'='*60}")
        print(f"  Simulation: {runname}")
        print(f"  Source dir: {gulls_dir}")
        print(f"  Output dir: {out_dir}")
        print(f"{'='*60}")

        sim_copied = 0
        sim_skipped = 0
        sim_missing = 0

        for _, row in group.iterrows():
            lc_name = row["lc_name"]
            # .det.lc files are in the lc/ subdirectory
            src_path = os.path.join(gulls_dir, "lc", lc_name)
            dst_path = os.path.join(out_dir, lc_name)

            if not os.path.exists(src_path):
                sim_missing += 1
                if sim_missing <= 3:
                    print(f"    MISSING: {src_path}")
                continue

            if os.path.exists(dst_path):
                sim_skipped += 1
                continue

            if args.dry_run:
                print(f"    [DRY RUN] Would copy: {lc_name}")
                sim_copied += 1
                continue

            shutil.copy2(src_path, dst_path)
            sim_copied += 1

        total_copied += sim_copied
        total_skipped += sim_skipped
        total_missing += sim_missing

        print(f"  Copied:   {sim_copied}")
        print(f"  Skipped:  {sim_skipped} (already exists)")
        print(f"  Missing:  {sim_missing} (source file not found)")

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Total copied:   {total_copied}")
    print(f"  Total skipped:  {total_skipped}")
    print(f"  Total missing:  {total_missing}")
    print(f"{'='*60}")

    if total_missing > 0:
        print(f"\n  ⚠️  {total_missing} source files were not found.")
        sys.exit(1)


if __name__ == "__main__":
    main()
