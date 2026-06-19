#!/usr/bin/env python3
"""
validate_parquet.py
-------------------
Validate the merged RMDC26 Experienced Tier parquet file against the data
dictionary and perform plausibility checks.

Usage
-----
    python validate_parquet.py RMDC26_Experienced_Data.parquet
    python validate_parquet.py RMDC26_Experienced_Data.parquet --manifest name_manifest.csv
"""

import argparse
import sys
import warnings

import numpy as np
import pandas as pd

# ── Expected schema from data_dictionary.md ──────────────────────────────────

EXPECTED_COLUMNS = {
    "name": "string",
    "l_deg": "float",
    "b_deg": "float",
    "ra_deg": "float",
    "dec_deg": "float",
    "bjd": "float",
    "filt": "string",
    "flux_uJy": "float",
    "flux_err_uJy": "float",
    "extinction": "float",
    "saturation_flag": "float",
    "measured_ra_deg": "float",
    "measured_dec_deg": "float",
    "measured_ra_err_deg": "float",
    "measured_dec_err_deg": "float",
    "obs_x": "float",
    "obs_y": "float",
    "obs_z": "float",
}

ALLOWED_FILTERS = {"F146", "F087", "F213"}

# ── Helpers ──────────────────────────────────────────────────────────────────

def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def flag(msg: str, ok: bool):
    symbol = "✓" if ok else "✗"
    color = "\033[32m" if ok else "\033[31m"
    reset = "\033[0m"
    print(f"  {color}{symbol}{reset} {msg}")
    return ok


def warn(msg: str):
    print(f"  ⚠️  {msg}")


# ── Checks ───────────────────────────────────────────────────────────────────

def check_schema(df: pd.DataFrame) -> bool:
    """Phase 1: Schema validation."""
    section("PHASE 1: Schema Check")
    all_ok = True

    # Column presence
    expected_set = set(EXPECTED_COLUMNS.keys())
    actual_set = set(df.columns)
    missing = expected_set - actual_set
    extra = actual_set - expected_set

    all_ok &= flag(f"Expected {len(expected_set)} columns, found {len(actual_set)}",
                   len(missing) == 0 and len(extra) == 0)
    if missing:
        print(f"    Missing columns: {missing}")
        all_ok = False
    if extra:
        print(f"    Unexpected extra columns: {extra}")
        all_ok = False

    # Data type checks (broad: int64/float64 both count as float)
    type_map = {"string": "object", "float": "float"}
    for col, expected_dtype in EXPECTED_COLUMNS.items():
        if col not in actual_set:
            continue
        actual = df[col].dtype.name
        if expected_dtype == "float":
            ok = "float" in actual or "int" in actual
        else:
            ok = actual == "object" or "string" in actual
        all_ok &= flag(f"  {col}: dtype={actual} (expected {expected_dtype})", ok)

    # Null counts
    print(f"\n  Null counts:")
    for col in EXPECTED_COLUMNS:
        if col not in actual_set:
            continue
        n_null = df[col].isna().sum()
        pct = n_null / len(df) * 100
        if n_null > 0:
            warn(f"  {col}: {n_null} nulls ({pct:.2f}%)")
        else:
            print(f"    {col}: 0 nulls")

    return all_ok


def check_name(df: pd.DataFrame) -> bool:
    """Check name column."""
    section("PHASE 2a: Name Column")
    all_ok = True
    n_events = df["name"].nunique()
    n_rows = len(df)
    all_ok &= flag(f"Row count: {n_rows:,}", n_rows > 0)
    all_ok &= flag(f"Unique events: {n_events:,}", n_events > 0)

    # Format check
    import re
    pattern = re.compile(r"^RMDC26_\d{6}$")
    bad_names = df[~df["name"].apply(lambda x: bool(pattern.match(str(x))))]
    if len(bad_names) > 0:
        warn(f"{len(bad_names)} names don't match RMDC26_XXXXXX pattern")
        print(f"    Examples: {bad_names['name'].unique()[:5].tolist()}")
        all_ok = False
    else:
        flag("All names match RMDC26_XXXXXX format", True)

    # Duplicates
    dupes = df["name"].value_counts()
    multi = dupes[dupes > 1]
    if len(multi) > 0:
        warn(f"{len(multi)} events have multiple rows (expected)")
    else:
        flag("All events have multiple rows", True)

    return all_ok


def check_coords(df: pd.DataFrame) -> bool:
    """Check coordinate columns."""
    section("PHASE 2b: Coordinate Checks")
    all_ok = True

    # Galactic coordinates
    l_ok = df["l_deg"].between(0, 360).all()
    all_ok &= flag("l_deg in [0, 360]", l_ok)
    if not l_ok:
        out = df[~df["l_deg"].between(0, 360)]
        warn(f"{len(out)} rows outside range, min={out['l_deg'].min():.2f}, max={out['l_deg'].max():.2f}")

    b_ok = df["b_deg"].between(-90, 90).all()
    all_ok &= flag("b_deg in [-90, 90]", b_ok)
    if not b_ok:
        out = df[~df["b_deg"].between(-90, 90)]
        warn(f"{len(out)} rows outside range, min={out['b_deg'].min():.2f}, max={out['b_deg'].max():.2f}")

    # Catalog RA/Dec
    ra_ok = df["ra_deg"].between(0, 360).all()
    all_ok &= flag("ra_deg in [0, 360]", ra_ok)
    if not ra_ok:
        out = df[~df["ra_deg"].between(0, 360)]
        warn(f"{len(out)} rows outside range")

    dec_ok = df["dec_deg"].between(-90, 90).all()
    all_ok &= flag("dec_deg in [-90, 90]", dec_ok)
    if not dec_ok:
        out = df[~df["dec_deg"].between(-90, 90)]
        warn(f"{len(out)} rows outside range")

    # Measured RA/Dec
    mra_ok = df["measured_ra_deg"].between(0, 360).all()
    all_ok &= flag("measured_ra_deg in [0, 360]", mra_ok)

    mdec_ok = df["measured_dec_deg"].between(-90, 90).all()
    all_ok &= flag("measured_dec_deg in [-90, 90]", mdec_ok)

    return all_ok


def check_flux(df: pd.DataFrame) -> bool:
    """Check flux columns."""
    section("PHASE 2c: Flux Checks")
    all_ok = True

    # Flux errors should be positive
    pos_err = (df["flux_err_uJy"] > 0).all()
    all_ok &= flag("All flux_err_uJy > 0", pos_err)
    if not pos_err:
        bad = df[df["flux_err_uJy"] <= 0]
        warn(f"{len(bad)} rows with non-positive flux error")

    # Zero flux check
    n_zero_flux = (df["flux_uJy"] == 0).sum()
    if n_zero_flux > 0:
        warn(f"{n_zero_flux} rows with zero flux ({n_zero_flux/len(df)*100:.2f}%)")

    # Flux range
    q1 = df["flux_uJy"].quantile(0.01)
    q99 = df["flux_uJy"].quantile(0.99)
    print(f"\n  Flux statistics:")
    print(f"    Mean:     {df['flux_uJy'].mean():.2f} uJy")
    print(f"    Median:   {df['flux_uJy'].median():.2f} uJy")
    print(f"    Std:      {df['flux_uJy'].std():.2f} uJy")
    print(f"    1st %ile: {q1:.2f} uJy")
    print(f"    99th %ile:{q99:.2f} uJy")
    print(f"    Min:      {df['flux_uJy'].min():.2f} uJy")
    print(f"    Max:      {df['flux_uJy'].max():.2f} uJy")

    # Extinction
    ext_neg = (df["extinction"] < 0).sum()
    if ext_neg > 0:
        warn(f"{ext_neg} rows with negative extinction")
        all_ok &= False
    else:
        flag("All extinction values >= 0", True)

    print(f"\n  Extinction statistics:")
    print(f"    Mean: {df['extinction'].mean():.4f}")
    print(f"    Median: {df['extinction'].median():.4f}")
    print(f"    Max: {df['extinction'].max():.4f}")

    return all_ok


def check_errors(df: pd.DataFrame) -> bool:
    """Check astrometric error columns."""
    section("PHASE 2d: Astrometric Error Checks")
    all_ok = True

    for col in ["measured_ra_err_deg", "measured_dec_err_deg"]:
        pos = (df[col] > 0).all()
        all_ok &= flag(f"All {col} > 0", pos)
        if not pos:
            bad = df[df[col] <= 0]
            warn(f"{len(bad)} rows with non-positive {col}")

    return all_ok


def check_saturation(df: pd.DataFrame) -> bool:
    """Check saturation flag."""
    section("PHASE 2e: Saturation Flag")
    all_ok = True

    n_sat = (df["saturation_flag"] != 0).sum()
    pct = n_sat / len(df) * 100
    print(f"  Saturated observations: {n_sat:,} ({pct:.2f}%)")

    # Check for values other than 0 or 1
    unique_vals = df["saturation_flag"].unique()
    if len(unique_vals) > 2:
        warn(f"saturation_flag has {len(unique_vals)} unique values: {sorted(unique_vals)}")
        all_ok = False
    else:
        flag("saturation_flag is binary (0 or 1)", True)

    return all_ok


def check_obs_position(df: pd.DataFrame) -> bool:
    """Check observatory position in AU."""
    section("PHASE 2f: Observatory Position")
    all_ok = True

    # Earth is ~1 AU from Sun, so x,y,z should be roughly in [-2, 2] AU range
    for col in ["obs_x", "obs_y", "obs_z"]:
        vals = df[col]
        print(f"  {col}:")
        print(f"    Mean: {vals.mean():.4f} AU")
        print(f"    Std:  {vals.std():.4f} AU")
        print(f"    Min:  {vals.min():.4f} AU")
        print(f"    Max:  {vals.max():.4f} AU")

        # Sanity: should be within a few AU of origin
        extreme = vals.abs() > 10
        if extreme.any():
            warn(f"{extreme.sum()} rows with |{col}| > 10 AU")
            all_ok = False
        else:
            flag(f"|{col}| <= 10 AU for all rows", True)

    return all_ok


def check_bjd(df: pd.DataFrame) -> bool:
    """Check BJD date range."""
    section("PHASE 2g: BJD Date Check")
    all_ok = True

    # BJD for 2024 is roughly 2460300-2460700
    # BJD for 2025 is roughly 2460700-2461100
    # BJD for 2026 is roughly 2461100-2461500
    print(f"  BJD statistics:")
    print(f"    Mean: {df['bjd'].mean():.4f}")
    print(f"    Min:  {df['bjd'].min():.4f}")
    print(f"    Max:  {df['bjd'].max():.4f}")

    # Convert to approximate year
    # BJD 2400000 = Nov 1858 (JD epoch)
    # JD 2460000 ≈ 2023
    year_approx = (df["bjd"].mean() - 2400000) / 365.25
    print(f"    Approx year: {year_approx:.1f}")

    if df["bjd"].max() > 2500000:
        warn(f"Max BJD ({df['bjd'].max():.4f}) seems too large — possible date issue")
        all_ok = False
    elif df["bjd"].min() < 2450000:
        warn(f"Min BJD ({df['bjd'].min():.4f}) seems too small — possible date issue")
        all_ok = False
    else:
        flag("BJD values in plausible range", True)

    return all_ok


def check_filters(df: pd.DataFrame) -> bool:
    """Check filter distribution."""
    section("PHASE 2h: Filter Distribution")
    all_ok = True

    filt_counts = df["filt"].value_counts()
    print(f"  Filter counts:")
    for f, c in filt_counts.items():
        pct = c / len(df) * 100
        print(f"    {f}: {c:,} ({pct:.1f}%)")

    bad_filters = set(df["filt"].unique()) - ALLOWED_FILTERS
    if bad_filters:
        warn(f"Unexpected filters: {bad_filters}")
        all_ok = False
    else:
        flag("All filters in {F146, F087, F213}", True)

    # Events per filter
    filt_events = df.groupby("filt")["name"].nunique()
    print(f"\n  Events per filter:")
    for f, c in filt_events.items():
        print(f"    {f}: {c:,} events")

    return all_ok


def check_event_structure(df: pd.DataFrame) -> bool:
    """Check that events have reasonable structure."""
    section("PHASE 2i: Event Structure")
    all_ok = True

    events_per_obs = df.groupby("name").size()
    print(f"  Observations per event:")
    print(f"    Mean:  {events_per_obs.mean():.1f}")
    print(f"    Median: {events_per_obs.median():.1f}")
    print(f"    Min:   {events_per_obs.min()}")
    print(f"    Max:   {events_per_obs.max()}")

    # Events with very few observations
    tiny = events_per_obs[events_per_obs < 3]
    if len(tiny) > 0:
        warn(f"{len(tiny)} events have fewer than 3 observations")

    # Events with many observations
    huge = events_per_obs[events_per_obs > 10000]
    if len(huge) > 0:
        warn(f"{len(huge)} events have more than 10,000 observations")

    # Multi-filter check
    filt_per_event = df.groupby("name")["filt"].nunique()
    single_filt = (filt_per_event == 1).sum()
    multi_filt = (filt_per_event > 1).sum()
    print(f"\n  Events by filter coverage:")
    print(f"    Single filter: {single_filt:,}")
    print(f"    Multi filter:  {multi_filt:,}")

    return all_ok


def spot_check(df: pd.DataFrame, n: int = 3):
    """Load and display a few random events."""
    section("PHASE 3: Spot Checks")
    sample_names = df["name"].unique()
    rng = np.random.default_rng(42)
    chosen = rng.choice(sample_names, size=min(n, len(sample_names)), replace=False)

    for name in chosen:
        print(f"\n  ── Event: {name} ──")
        event_df = df[df["name"] == name]
        print(f"    Rows: {len(event_df)}, Filters: {event_df['filt'].unique().tolist()}")
        print(f"    BJD range: [{event_df['bjd'].min():.4f}, {event_df['bjd'].max():.4f}]")
        print(f"    Flux range: [{event_df['flux_uJy'].min():.2f}, {event_df['flux_uJy'].max():.2f}] uJy")
        print(f"    First 3 rows:")
        display_cols = ["bjd", "filt", "flux_uJy", "flux_err_uJy", "extinction",
                        "measured_ra_deg", "measured_dec_deg"]
        for c in display_cols:
            if c in df.columns:
                vals = event_df[c].values[:3]
                print(f"      {c}: {vals}")


def main():
    parser = argparse.ArgumentParser(description="Validate RMDC26 Experienced Tier parquet.")
    parser.add_argument("parquet", help="Path to the merged parquet file")
    parser.add_argument("--manifest", default=None, help="Path to name manifest CSV")
    args = parser.parse_args()

    print(f"Loading {args.parquet} ...")
    df = pd.read_parquet(args.parquet, engine="pyarrow")
    print(f"Loaded {len(df):,} rows, {df['name'].nunique():,} events, {len(df.columns)} columns")

    results = {}

    # Phase 1
    results["schema"] = check_schema(df)

    # Phase 2
    results["name"] = check_name(df)
    results["coords"] = check_coords(df)
    results["flux"] = check_flux(df)
    results["errors"] = check_errors(df)
    results["saturation"] = check_saturation(df)
    results["obs_position"] = check_obs_position(df)
    results["bjd"] = check_bjd(df)
    results["filters"] = check_filters(df)
    results["event_structure"] = check_event_structure(df)

    # Phase 3
    spot_check(df)

    # Manifest check
    if args.manifest:
        section("PHASE 4: Manifest Cross-Check")
        manifest = pd.read_csv(args.manifest)
        manifest_names = set(manifest["name"])
        parquet_names = set(df["name"].unique())
        in_manifest_only = manifest_names - parquet_names
        in_parquet_only = parquet_names - manifest_names
        if in_manifest_only:
            warn(f"{len(in_manifest_only)} names in manifest but not in parquet")
        if in_parquet_only:
            warn(f"{len(in_parquet_only)} names in parquet but not in manifest")
        if not in_manifest_only and not in_parquet_only:
            flag("Manifest and parquet names match exactly", True)

    # Summary
    section("SUMMARY")
    all_passed = all(results.values())
    for check, passed in results.items():
        symbol = "✓" if passed else "✗"
        color = "\033[32m" if passed else "\033[31m"
        reset = "\033[0m"
        print(f"  {color}{symbol}{reset} {check}")

    print()
    if all_passed:
        print("  🎉 All checks passed!")
    else:
        print("  ⚠️  Some checks failed — review warnings above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
