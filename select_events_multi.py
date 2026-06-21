import argparse
import pandas as pd
import numpy as np
import os
import sys
import glob
from typing import Optional
from scipy.optimize import minimize
from utils.config_manager import load_config

# =============================================================================
# MIXTURE MODEL FUNCTIONS
# =============================================================================
def pdf_components(params, x, y):
    """Returns the normalized PDF arrays for the 4 components (Core, Diag, Vert, Uniform Background)."""
    mu_x, mu_y, sig_x, sig_y, rho, v1, v2, v3, \
    delta_u, sig_u_d, sig_v_d, \
    delta_y, sig_y_v, sig_x_v = params

    # Mixture Weights (Recursive fraction to guarantee they sum exactly to 1.0)
    w_core = v1
    w_diag = v2 * (1.0 - w_core)
    w_vert = v3 * (1.0 - w_core - w_diag)
    w_bg   = 1.0 - w_core - w_diag - w_vert

    dx = x - mu_x
    dy = y - mu_y

    # 1. Core (Bivariate Normal Noise Floor)
    rho_safe = np.clip(rho, -0.99, 0.99)
    z_core = (dx/sig_x)**2 + (dy/sig_y)**2 - 2*rho_safe*(dx/sig_x)*(dy/sig_y)
    norm_core = 1.0 / (2 * np.pi * sig_x * sig_y * np.sqrt(1 - rho_safe**2))
    p_core = norm_core * np.exp(-z_core / (2 * (1 - rho_safe**2)))

    # 2. Diagonal Population
    u = (dx + dy) / np.sqrt(2) - delta_u
    v = (dx - dy) / np.sqrt(2)
    p_diag = (1.0 / (2 * np.pi * sig_u_d * sig_v_d)) * \
             np.exp(-0.5 * ((u/sig_u_d)**2 + (v/sig_v_d)**2))

    # 3. Vertical Spur Population 
    dy_v = dy - delta_y
    p_vert = (1.0 / (2 * np.pi * sig_x_v * sig_y_v)) * \
             np.exp(-0.5 * ((dx/sig_x_v)**2 + (dy_v/sig_y_v)**2))
             
    # 4. Uniform Background (To absorb sparse outliers and prevent Gaussian variance inflation)
    # The log-space area is roughly log10(2000) - log10(5) squared, which is ~7.0
    p_bg = np.ones_like(x) / 7.0

    return w_core * p_core, w_diag * p_diag, w_vert * p_vert, w_bg * p_bg

def negative_log_likelihood(params, x, y):
    """Unbinned negative log-likelihood."""
    p_core, p_diag, p_vert, p_bg = pdf_components(params, x, y)
    p_total = p_core + p_diag + p_vert + p_bg
    return -np.sum(np.log(np.maximum(p_total, 1e-15)))

# =============================================================================
# SELECTION & SAMPLING FUNCTIONS
# =============================================================================
def draw_sample(df, weight_col='final_weight', sample_size=None, multiplier=1.0):
    """
    Draw a Poisson-resampled subset of events using per-event weights.
    """
    if df.empty:
        return df

    # Sanity: ensure weights are positive and finite
    df = df[df[weight_col] > 0].copy()
    
    if sample_size:
        # Draw a fixed number of events weighted by their detection probability
        if sample_size > len(df):
            print(f"  Warning: Requested sample size {sample_size} exceeds available physical events ({len(df)}). Capping at {len(df)}.")
        probs = df[weight_col] / df[weight_col].sum()
        sample_idx = np.random.choice(len(df), size=min(sample_size, len(df)), replace=False, p=probs)
        return df.iloc[sample_idx]
    else:
        # Classical Poisson draw of the expected number of events scaled by multiplier
        expectation = df[weight_col].sum() * multiplier
        ndraw = int(np.ceil(np.random.poisson(lam=expectation)))
        if ndraw > len(df):
            print(f"  Warning: Expected sample size {ndraw} (poisson drawn from scaled expectation {expectation:.1f}) exceeds available physical events ({len(df)}). Capping at {len(df)}.")
        probs = df[weight_col] / df[weight_col].sum()
        sample_idx = np.random.choice(len(df), size=min(ndraw, len(df)), replace=False, p=probs)
        return df.iloc[sample_idx]

def fit_mixture_and_get_keys(fit_csv_path):
    print(f"\nProcessing {fit_csv_path}...")
    df_raw = pd.read_csv(fit_csv_path, low_memory=False)
    
    # Pre-filter for valid fits and positive scores > 5 for stability
    df_fit = df_raw[(df_raw['status'] == 'success') & 
                    (df_raw['anomaly_score'] > 5) & 
                    (df_raw['anomaly_slow_score'] > 5)].copy()
                    
    if df_fit.empty:
        print("  Warning: No valid data > 5 found for fitting.")
        return set()
        
    x_data = np.log10(df_fit['anomaly_score'].values)
    y_data = np.log10(df_fit['anomaly_slow_score'].values)

    # Optimization Bounds & Initial Guess
    p0 = [1.2, 1.2, 0.08, 0.08, 0.5, 0.7, 0.5, 0.5, 0.8, 0.8, 0.05, 0.8, 0.8, 0.05]
    bounds = [
        (0.5, 2.0), (0.5, 2.0),     # mu_x, mu_y 
        (0.01, 0.5), (0.01, 0.5),   # sig_x, sig_y
        (-0.95, 0.95),              # rho 
        (0.01, 0.99), (0.01, 0.99), (0.01, 0.99), # v1, v2, v3 
        (0.1, 3.0),                 # delta_u
        (0.1, 2.0), (0.01, 0.5),    # sig_u_d, sig_v_d
        (0.1, 3.0),                 # delta_y
        (0.1, 2.0), (0.01, 0.5)     # sig_y_v, sig_x_v
    ]
    
    print("  Fitting robust 4-component MLE model...")
    res = minimize(negative_log_likelihood, p0, args=(x_data, y_data), bounds=bounds, method='L-BFGS-B')
    
    if not res.success:
        print(f"  Warning: MLE Fit failed: {res.message}")
        
    # Calculate Probabilities
    p = res.x
    p_core, p_diag, p_vert, p_bg = pdf_components(p, x_data, y_data)
    p_total = p_core + p_diag + p_vert + p_bg
    
    prob_anom = np.zeros_like(p_total)
    safe_mask = p_total > 0
    prob_anom[safe_mask] = (p_total[safe_mask] - p_core[safe_mask]) / p_total[safe_mask]
    df_fit['prob_anomaly_mixture'] = prob_anom
    
    # -------------------------------------------------------------------------
    # NEW CUT: MM >= 50%  AND  (Fast Score > 30 OR Slow Score > 30)
    # -------------------------------------------------------------------------
    mask_mm = df_fit['prob_anomaly_mixture'] >= 0.5
    mask_score = (df_fit['anomaly_score'] > 30.0) | (df_fit['anomaly_slow_score'] > 30.0)
    
    df_trig = df_fit[mask_mm & mask_score].copy()
    
    print(f"  Retained {len(df_trig)} valid anomalies (outside core AND score > 30).")
    
    # Extract keys
    gmm_keys = set()
    for fname in df_trig['filename']:
        if ".all.lc" in fname:
            continue
        base = fname.replace(".det.lc", "").replace(".lc", "")
        parts = base.split("_")
        if len(parts) >= 5:
            try:
                subrun = int(parts[-3])
                field = int(parts[-2])
                event = int(parts[-1])
                run_pref = parts[1].replace("_ML", "").replace("ML", "")
                gmm_keys.add((run_pref, field, event, subrun))
            except ValueError:
                continue
    return gmm_keys

def get_run_prefix(name):
    p = name.split('_')
    if len(p) >= 2:
        return p[1].replace("_ML", "").replace("ML", "")
    return name

def main():
    parser = argparse.ArgumentParser(description="Select and sample events globally from multiple RMDC26 HDF5 and fit files.")
    parser.add_argument("--config", help="Path to YAML configuration file.")
    parser.add_argument("--sim-id", help="The identifier of the simulation to run (from the 'simulations' list in the config).")
    parser.add_argument("--hdf5", nargs='+', help="One or more HDF5 metadata files to process.")
    parser.add_argument("--event-list", help="Output event list filename (overrides event_list from config).")
    parser.add_argument("--min-flatchi2", type=float, help="Minimum ObsGroup_0_flatchi2 to filter non-events.")
    parser.add_argument("--sample-size", type=int, help="Optional: global fixed number of events to sample (overrides sample_size from config).")
    parser.add_argument("--multiplier", type=float, help="Multiplier for the expected number of events (default: 1.0).")
    parser.add_argument("--gmm-filtered-csv", nargs='+', help="Optional: one or more CSV files of GMM-filtered anomalies.")
    parser.add_argument("--fit-results-csv", nargs='+', help="Optional: one or more raw fit_results.csv files.")
    parser.add_argument("--n-workers", type=int, default=1, help="Number of parallel workers for SLURM array splitting.")
    parser.add_argument("--worker-index", type=int, default=0, help="0-based index of this worker.")
    args_namespace = parser.parse_args()

    # Load configuration from YAML and override with command line arguments
    config = load_config(args_namespace)

    # Handle Simulation-specific overrides from Master YAML
    if args_namespace.sim_id:
        simulations = config.get('simulations', [])
        target_sim = next((s for s in simulations if s.get('name') == args_namespace.sim_id), None)
        
        if target_sim:
            print(f"Found simulation '{args_namespace.sim_id}' in config. Applying overrides...")
            for k, v in target_sim.items():
                if k != 'name' and args_namespace.__dict__.get(k) is None:
                    config[k] = v
        else:
            print(f"Error: Simulation ID '{args_namespace.sim_id}' not found in config.")
            sys.exit(1)

    class ConfigProxy:
        def __init__(self, d):
            for k, v in d.items():
                setattr(self, k, v)
            for k, v in args_namespace.__dict__.items():
                if not hasattr(self, k):
                    setattr(self, k, v)

    args = ConfigProxy(config)

    # Use simulation's event_list as output if --event-list not explicitly provided on CLI
    if args_namespace.event_list is None and hasattr(args, 'event_list') and args.event_list:
        print(f"Using simulation event_list as output: {args.event_list}")

    # Ensure list-type args are always lists (YAML/sim overrides may provide strings)
    for key in ['fit_results_csv', 'gmm_filtered_csv', 'hdf5']:
        val = getattr(args, key, None)
        if isinstance(val, str):
            setattr(args, key, [val])

    # 1. Load Keys from Dynamic MLE Fits or existing GMM CSVs
    mixture_keys = set()
    if args.fit_results_csv:
        for csv_path in args.fit_results_csv:
            if not os.path.exists(csv_path):
                print(f"Error: Fit results file not found: {csv_path}")
                return
            keys = fit_mixture_and_get_keys(csv_path)
            mixture_keys.update(keys)
            
    elif args.gmm_filtered_csv:
        for csv_path in args.gmm_filtered_csv:
            if not os.path.exists(csv_path):
                print(f"Error: Pre-filtered CSV not found: {csv_path}")
                return
            print(f"Loading pre-filtered anomalies from {csv_path}...")
            gmm_df = pd.read_csv(csv_path)
            for fname in gmm_df['filename']:
                if ".all.lc" in fname:
                    continue
                base = fname.replace(".det.lc", "").replace(".lc", "")
                parts = base.split("_")
                if len(parts) >= 5:
                    try:
                        subrun = int(parts[-3])
                        field = int(parts[-2])
                        event = int(parts[-1])
                        run_pref = parts[1].replace("_ML", "").replace("ML", "")
                        mixture_keys.add((run_pref, field, event, subrun))
                    except ValueError:
                        continue
                        
        print(f"Loaded {len(mixture_keys)} combined retained anomaly keys.")

    # 2. Load and Combine all HDF5 dataframes
    dfs = []
    print("\nReading HDF5 files...")
    if args.hdf5:
        # Worker splitting: only process a subset of the HDF5 files
        all_hdf5 = args.hdf5
        if len(all_hdf5) == 1 and os.path.isdir(all_hdf5[0]):
             all_hdf5 = sorted(glob.glob(os.path.join(all_hdf5[0], "*.hdf5")))
        
        if args.n_workers > 1:
            # Use modulo to distribute files across workers
            all_hdf5 = [f for i, f in enumerate(all_hdf5) if i % args.n_workers == args.worker_index]
            print(f"Worker {args.worker_index}/{args.n_workers}: processing {len(all_hdf5)} files.")
        
        for hdf_path in all_hdf5:
            if not os.path.exists(hdf_path):
                print(f"Skipping missing HDF5: {hdf_path}")
                continue
            with pd.HDFStore(hdf_path, 'r') as store:
                df = store.select('out')
            
            runname = os.path.basename(hdf_path).replace(".out.hdf5", "")
            run_pref = get_run_prefix(runname)
            df['run_pref'] = run_pref
            df['runname_orig'] = runname
            dfs.append(df)
    else:
        print("Error: No HDF5 files specified.")
        return
        
    if not dfs:
        print("Error: No HDF5 files were loaded (check if worker index is valid or files exist).")
        return
        
    df_combined = pd.concat(dfs, ignore_index=True)
    initial_count = len(df_combined)
    print(f"Combined HDF5: {len(dfs)} files, total raw events: {initial_count}")

    # 3. Apply sanity filters to combined dataset
    q_col = 'Planet_0_q' if 'Planet_0_q' in df_combined.columns else 'Planet_q'
    df_combined = df_combined[df_combined[q_col] != np.inf]
    df_combined = df_combined[df_combined['ObsGroup_0_flatchi2'] >= args.min_flatchi2]
    
    if 'LCOutput' in df_combined.columns:
        df_combined = df_combined[df_combined['LCOutput'] == 1]
    if 'ErrorFlag' in df_combined.columns:
        df_combined = df_combined[df_combined['ErrorFlag'] == 0]
        
    df_combined = df_combined[df_combined['final_weight'] > 0]

    # 4. Exclude MixedBinary systems
    if 'MixedBinary' in df_combined.columns:
        df_combined = df_combined[df_combined['MixedBinary'] == 0]

    # 5. Exclude Orbit Crossing systems (Vectorized)
    if 'Lens_Is_Binary' in df_combined.columns and 'Lens_combined_logP' in df_combined.columns and 'Lens_total_mass' in df_combined.columns:
        P_yrs = (10**df_combined['Lens_combined_logP']) / 365.25
        a_B = (df_combined['Lens_total_mass'] * (P_yrs**2))**(1.0/3.0)
        e_B = df_combined['Lens_eccentricity'].fillna(0.0)
        
        q_B = a_B * (1.0 - e_B)
        Q_B = a_B * (1.0 + e_B)
        
        exclude_mask = pd.Series(False, index=df_combined.index)
        
        if 'Planet_0_a' in df_combined.columns:
            a0 = df_combined['Planet_0_a'].fillna(0.0)
            e0 = df_combined['Planet_0_e'].fillna(0.0)
            Q0 = a0 * (1.0 + e0)
            q0 = a0 * (1.0 - e0)
            
            cp_cross = (df_combined['Lens_Is_Binary'] == 1) & (a0 > 0) & (a0 < a_B) & (Q0 >= q_B)
            cb_cross = (df_combined['Lens_Is_Binary'] == 1) & (a0 > 0) & (a0 >= a_B) & (q0 <= Q_B)
            exclude_mask = exclude_mask | cp_cross | cb_cross
            
        if 'Planet_1_a' in df_combined.columns:
            a1 = df_combined['Planet_1_a'].fillna(0.0)
            e1 = df_combined['Planet_1_e'].fillna(0.0)
            Q1 = a1 * (1.0 + e1)
            q1 = a1 * (1.0 - e1)
            
            cp_cross = (df_combined['Lens_Is_Binary'] == 1) & (a1 > 0) & (a1 < a_B) & (Q1 >= q_B)
            cb_cross = (df_combined['Lens_Is_Binary'] == 1) & (a1 > 0) & (a1 >= a_B) & (q1 <= Q_B)
            exclude_mask = exclude_mask | cp_cross | cb_cross

        if 'Planet_0_a' in df_combined.columns and 'Planet_1_a' in df_combined.columns:
            a0 = df_combined['Planet_0_a'].fillna(0.0)
            e0 = df_combined['Planet_0_e'].fillna(0.0)
            a1 = df_combined['Planet_1_a'].fillna(0.0)
            e1 = df_combined['Planet_1_e'].fillna(0.0)
            
            Q0 = a0 * (1.0 + e0)
            q0 = a0 * (1.0 - e0)
            Q1 = a1 * (1.0 + e1)
            q1 = a1 * (1.0 - e1)
            
            p0_inner_cross = (a0 > 0) & (a1 > 0) & (a0 < a1) & (Q0 >= q1)
            p1_inner_cross = (a0 > 0) & (a1 > 0) & (a1 < a0) & (Q1 >= q0)
            
            exclude_mask = exclude_mask | p0_inner_cross | p1_inner_cross
            
        df_combined = df_combined[~exclude_mask]

    # 6. Filter by MLE/GMM keys if provided
    if args.gmm_filtered_csv or args.fit_results_csv:
        in_gmm = [
            (p, f, e, s) in mixture_keys
            for p, f, e, s in zip(
                df_combined['run_pref'],
                df_combined['Field'].astype(int),
                df_combined['EventID'].astype(int),
                df_combined['SubRun'].astype(int)
            )
        ]
        df_combined = df_combined[in_gmm]

    # Exclude any events that have an existing .all.lc file on disk
    if hasattr(args, 'dir') and args.dir:
        all_lc_files = []
        for root, dirs, files in os.walk(args.dir):
            for file in files:
                if file.endswith(".all.lc"):
                    all_lc_files.append(os.path.join(root, file))
        
        exclude_keys = set()
        for filepath in all_lc_files:
            filename = os.path.basename(filepath)
            base = filename.replace(".all.lc", "")
            parts = base.split("_")
            if len(parts) >= 5:
                try:
                    subrun = int(parts[-3])
                    field = int(parts[-2])
                    event = int(parts[-1])
                    run_pref = parts[1].replace("_ML", "").replace("ML", "")
                    
                    # Only exclude if there is no corresponding det.lc or .lc file
                    det_path = filepath.replace(".all.lc", ".det.lc")
                    lc_path = filepath.replace(".all.lc", ".lc")
                    if not (os.path.exists(det_path) or os.path.exists(lc_path)):
                        exclude_keys.add((run_pref, field, event, subrun))
                except ValueError:
                    continue
        
        if exclude_keys:
            print(f"Found {len(exclude_keys)} physical .all.lc files on disk. Excluding them from selection...")
            in_exclude = [
                (p, f, e, s) in exclude_keys
                for p, f, e, s in zip(
                    df_combined['run_pref'],
                    df_combined['Field'].astype(int),
                    df_combined['EventID'].astype(int),
                    df_combined['SubRun'].astype(int)
                )
            ]
            df_combined = df_combined[[not x for x in in_exclude]]

    # 7. Drop duplicates just in case
    df_combined.drop_duplicates(subset=['run_pref', 'Field', 'EventID', 'SubRun'], inplace=True)
    filtered_count = len(df_combined)
    print(f"Sanity & MLE filtering completed. Unique physical events: {filtered_count}")

    # 8. Global Poisson Sampling
    sampled_df = draw_sample(df_combined, weight_col='final_weight', sample_size=args.sample_size, multiplier=args.multiplier)
    print(f"Poisson draw completed. Selected events: {len(sampled_df)}")

    # 9. Formatter and Save
    out_dfs = []
    for run_orig, group in sampled_df.groupby('runname_orig'):
        parts = run_orig.split('_')
        if len(parts) >= 2:
            prefix = parts[1]
            sim_type = prefix[:2]
            has_binary_source = (prefix[5] == '1') if len(prefix) > 5 else False
        else:
            sim_type = 'CP'
            has_binary_source = False
            
        source_label = '2S' if has_binary_source else '1S'
        lens_label = '1L' if sim_type == 'SL' else '2L'
        det_type = source_label + lens_label
        
        out_df = pd.DataFrame({
            'runname': run_orig,
            'field': group['Field'].astype(int),
            'event': group['EventID'].astype(int),
            'subrun': group['SubRun'].astype(int),
            'det_type': det_type
         })
        out_dfs.append(out_df)
        
    if out_dfs:
        final_list = pd.concat(out_dfs, ignore_index=True)
        final_list.to_csv(args.event_list, sep=' ', index=False)
        print(f"Successfully saved {len(final_list)} selected events to {args.event_list}")
    else:
        print("No events selected.")

if __name__ == "__main__":
    main()
