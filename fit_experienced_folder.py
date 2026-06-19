import os
import sys
import glob
import time
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from microwavelet import detect_anomalies_with_fit, get_paczynski

def fit_single_lc(lc_path, out_dir, skip_plots, task_id=None):
    filename = os.path.basename(lc_path)
    
    # Define directories (shard if running in a Slurm job array)
    if task_id is not None and task_id != "default":
        plot_dir = os.path.join(out_dir, "fit_plots", f"task_{task_id}")
        res_dir = os.path.join(out_dir, "fit_results", f"task_{task_id}")
    else:
        plot_dir = os.path.join(out_dir, "fit_plots")
        res_dir = os.path.join(out_dir, "fit_results")
    # 1. Parse header
    header_line = None
    with open(lc_path, 'r') as f:
        for line in f:
            if not line.startswith('#'):
                header_line = line.strip()
                break
                
    if header_line is None:
        return {
            'filename': filename,
            'status': 'error: Could not find header row'
        }
        
    try:
        df = pd.read_csv(lc_path, sep=r'\s+', comment='#', header=None, names=header_line.split(), low_memory=False)
        df = df[df['observatory_code'] != 'observatory_code'].copy()
        df['observatory_code'] = df['observatory_code'].astype(int)
        
        for col in ['BJD', 'measured_relative_flux', 'measured_relative_flux_error']:
            df[col] = pd.to_numeric(df[col])
            
        # Combine F146: Group 0 (In-Season) and Group 3 (Out-of-Season)
        df_03 = df[df['observatory_code'].isin([0, 3])].sort_values(by='BJD')
        t_data = df_03['BJD'].values
        y_data = df_03['measured_relative_flux'].values
        y_err = df_03['measured_relative_flux_error'].values
        
        N = len(t_data)
        if N == 0:
            return {
                'filename': filename,
                'status': 'error: No data points in Group 0 and 3'
            }
            
        t_start = time.time()
        
        # Fit and detect anomalies using the microwavelet library (dual-channel CUSUM)
        sig_threshold = 25.0
        sig_threshold_slow = 25.0
        det_res = detect_anomalies_with_fit(
            t_data, y_data, y_err, 
            threshold=sig_threshold, k=2.0,
            threshold_slow=sig_threshold_slow, k_slow=0.5,
            bidirectional=True
        )
        fit_time = time.time() - t_start
        
        fit = det_res['pspl_fit']
        anom_fast = det_res['anomaly_fast']
        anom_slow = det_res['anomaly_slow']
        
        fit_t0 = fit['t0']
        fit_u0 = fit['u0']
        fit_tE = fit['tE']
        fs = fit['fs']
        fb = fit['fb']
        chi2 = fit['chi2']
        our_dchi2 = fit['dchi2_excess']
        
        # Metrics
        w = 1.0 / (y_err**2)
        fb_flat = np.sum(y_data * w) / np.sum(w)
        flat_chi2 = np.sum(((y_data - fb_flat) / y_err)**2)
        dchi2 = flat_chi2 - chi2
        
        # Fast Anomaly Metrics
        anomaly_score = anom_fast['score']
        anomaly_t0 = anom_fast['t0']
        anomaly_onset = anom_fast['onset']
        anomaly_end = anom_fast['end']
        anomaly_duration = anom_fast['duration']
        anomaly_residuals_std = anom_fast['residuals_std']
        S_cusum = anom_fast['cusum_statistic']
        
        # Slow Anomaly Metrics
        anomaly_slow_score = anom_slow['score']
        anomaly_slow_t0 = anom_slow['t0']
        anomaly_slow_onset = anom_slow['onset']
        anomaly_slow_end = anom_slow['end']
        anomaly_slow_duration = anom_slow['duration']
        anomaly_slow_residuals_std = anom_slow['residuals_std']
        S_cusum_slow = anom_slow['cusum_statistic']
            
        res = {
            'filename': filename,
            'N': N,
            'fit_t0': fit_t0,
            'fit_u0': fit_u0,
            'fit_tE': fit_tE,
            'fs': fs,
            'fb': fb,
            'chi2': chi2,
            'flat_chi2': flat_chi2,
            'dchi2_excess': our_dchi2,
            'dchi2_magnification': dchi2,
            # Fast channel (pointing to existing fields for compatibility)
            'anomaly_score': anomaly_score,
            'anomaly_t0': anomaly_t0,
            'anomaly_onset': anomaly_onset,
            'anomaly_duration': anomaly_duration,
            'anomaly_residuals_std': anomaly_residuals_std,
            # Slow channel fields
            'anomaly_slow_score': anomaly_slow_score,
            'anomaly_slow_t0': anomaly_slow_t0,
            'anomaly_slow_onset': anomaly_slow_onset,
            'anomaly_slow_duration': anomaly_slow_duration,
            'anomaly_slow_residuals_std': anomaly_slow_residuals_std,
            'fit_time_sec': fit_time,
            'status': 'success'
        }
        
        # Plotting
        if not skip_plots:
            # Calculate residuals_sigma for plotting
            u_pts = np.sqrt(fit_u0**2 + ((t_data - fit_t0) / fit_tE)**2)
            y_model_pts = fs * get_paczynski(u_pts) + fb
            residuals_sigma = (y_data - y_model_pts) / y_err

            os.makedirs(plot_dir, exist_ok=True)
            
            fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 14))
            
            # Dense time grid
            t_dense_full = np.linspace(t_data.min(), t_data.max(), 3000)
            u_dense_full = np.sqrt(fit_u0**2 + ((t_dense_full - fit_t0) / fit_tE)**2)
            y_dense_full = fs * get_paczynski(u_dense_full) + fb
            
            g0 = df_03[df_03['observatory_code'] == 0]
            g3 = df_03[df_03['observatory_code'] == 3]
            
            # Panel 1: Full Light Curve
            ax1.errorbar(g0['BJD'], g0['measured_relative_flux'], yerr=g0['measured_relative_flux_error'], fmt='k.', alpha=0.3, label='Group 0 (In-Season)')
            ax1.errorbar(g3['BJD'], g3['measured_relative_flux'], yerr=g3['measured_relative_flux_error'], fmt='g.', alpha=0.8, label='Group 3 (Out-of-Season)')
            ax1.plot(t_dense_full, y_dense_full, 'r-', linewidth=1.5, label='PSPL Fit')
            ax1.axvline(fit_t0, color='r', linestyle=':', alpha=0.5, label=f'fit_t0: {fit_t0:.2f}')
            if anomaly_score >= sig_threshold:
                ax1.axvline(anomaly_t0, color='m', linestyle=':', label=f'anomaly_t0: {anomaly_t0:.2f}')
            ax1.set_ylabel('Relative Flux')
            ax1.set_title('Full Light Curve')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Panel 2: Zoom Peak Detail
            zoom_half_width = np.clip(3 * fit_tE, 15.0, 100.0)
            t_min_zoom = fit_t0 - zoom_half_width
            t_max_zoom = fit_t0 + zoom_half_width
            
            t_dense_zoom = np.linspace(t_min_zoom, t_max_zoom, 1000)
            u_dense_zoom = np.sqrt(fit_u0**2 + ((t_dense_zoom - fit_t0) / fit_tE)**2)
            y_dense_zoom = fs * get_paczynski(u_dense_zoom) + fb
            
            zoom_mask = (t_data >= t_min_zoom) & (t_data <= t_max_zoom)
            y_zoom = y_data[zoom_mask]
            
            ax2.errorbar(g0['BJD'], g0['measured_relative_flux'], yerr=g0['measured_relative_flux_error'], fmt='k.', alpha=0.5)
            ax2.errorbar(g3['BJD'], g3['measured_relative_flux'], yerr=g3['measured_relative_flux_error'], fmt='g.', alpha=0.8)
            ax2.plot(t_dense_zoom, y_dense_zoom, 'r-', linewidth=2.5, label=f'tE = {fit_tE:.1f} d\nu0 = {fit_u0:.4f}')
            ax2.axvline(fit_t0, color='r', linestyle=':', label=f't0: {fit_t0:.2f}')
            if anomaly_score >= sig_threshold:
                ax2.axvline(anomaly_t0, color='m', linestyle=':', label=f'Fast anomaly: {anomaly_t0:.2f}')
            if anomaly_slow_score >= sig_threshold_slow:
                ax2.axvline(anomaly_slow_t0, color='c', linestyle='--', label=f'Slow anomaly: {anomaly_slow_t0:.2f}')
            ax2.set_xlim(t_min_zoom, t_max_zoom)
            if len(y_zoom) > 0:
                y_pad = 0.1 * (y_zoom.max() - y_zoom.min())
                y_pad = max(y_pad, 0.05)
                ax2.set_ylim(max(0.1, y_zoom.min() - y_pad), y_zoom.max() + y_pad)
            ax2.set_ylabel('Relative Flux')
            ax2.set_title('Zoom Peak Detail')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Panel 3: Zoom Anomaly Residuals Detail
            has_fast = anomaly_score >= sig_threshold
            has_slow = anomaly_slow_score >= sig_threshold_slow
            
            if has_fast or has_slow:
                if has_fast:
                    zoom_center = anomaly_t0
                    zoom_duration = anomaly_duration
                else:
                    zoom_center = anomaly_slow_t0
                    zoom_duration = anomaly_slow_duration
                    
                zoom_anom_half_width = max(2.5 * zoom_duration, 5.0)
                zoom_anom_half_width = min(zoom_anom_half_width, 100.0)
                t_min_anom_zoom = zoom_center - zoom_anom_half_width
                t_max_anom_zoom = zoom_center + zoom_anom_half_width
                
                ax3.plot(t_data, residuals_sigma, 'b.', alpha=0.6, label=r'Residuals ($\sigma$)')
                ax3.axhline(0, color='k', linestyle='-', alpha=0.5)
                
                if has_fast:
                    ax3.axvline(anomaly_t0, color='m', linestyle='--', label=f'Fast Peak: {anomaly_t0:.2f}')
                    ax3.axvspan(anomaly_onset, anomaly_end, color='r', alpha=0.15, label='Fast Anomaly Window')
                if has_slow:
                    ax3.axvline(anomaly_slow_t0, color='c', linestyle='-.', label=f'Slow Peak: {anomaly_slow_t0:.2f}')
                    ax3.axvspan(anomaly_slow_onset, anomaly_slow_end, color='b', alpha=0.10, label='Slow Anomaly Window')
                    
                ax3.set_xlim(t_min_anom_zoom, t_max_anom_zoom)
                
                mask_anom_zoom = (t_data >= t_min_anom_zoom) & (t_data <= t_max_anom_zoom)
                res_anom_zoom = residuals_sigma[mask_anom_zoom]
                if len(res_anom_zoom) > 0:
                    y_pad = 0.1 * (res_anom_zoom.max() - res_anom_zoom.min())
                    y_pad = max(y_pad, 1.0)
                    ax3.set_ylim(res_anom_zoom.min() - y_pad, res_anom_zoom.max() + y_pad)
                    
                title_parts = []
                if has_fast:
                    title_parts.append(f"Fast Dur = {anomaly_duration:.2f} d")
                if has_slow:
                    title_parts.append(f"Slow Dur = {anomaly_slow_duration:.2f} d")
                ax3.set_title("Zoom Anomaly Residuals Detail (" + " | ".join(title_parts) + ")")
            else:
                ax3.plot(t_data, residuals_sigma, 'b.', alpha=0.6, label=r'Residuals ($\sigma$)')
                ax3.axhline(0, color='k', linestyle='-', alpha=0.5)
                ax3.set_xlim(t_min_zoom, t_max_zoom)
                
                mask_zoom = (t_data >= t_min_zoom) & (t_data <= t_max_zoom)
                res_zoom = residuals_sigma[mask_zoom]
                if len(res_zoom) > 0:
                    y_pad = 0.1 * (res_zoom.max() - res_zoom.min())
                    y_pad = max(y_pad, 1.0)
                    ax3.set_ylim(res_zoom.min() - y_pad, res_zoom.max() + y_pad)
                ax3.set_title('Zoom Residuals Detail (No Significant Anomaly Detected)')
                
            ax3.set_ylabel(r'Residuals ($\sigma$)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Panel 4: CUSUM Statistic
            ax4.plot(t_data, S_cusum, 'r-', linewidth=1.5, label='Fast CUSUM ($S_i, k=2.0$)')
            ax4.plot(t_data, S_cusum_slow, 'b--', linewidth=1.2, label='Slow CUSUM ($S_i, k=0.5$)')
            
            if anomaly_score >= sig_threshold:
                ax4.axvline(anomaly_t0, color='m', linestyle=':', label=f'Fast peak: {anomaly_t0:.2f}')
                ax4.fill_between(t_data, 0, S_cusum, where=(t_data >= anomaly_onset) & (t_data <= anomaly_end), color='r', alpha=0.1)
                
            if anomaly_slow_score >= sig_threshold_slow:
                ax4.axvline(anomaly_slow_t0, color='c', linestyle='--', label=f'Slow peak: {anomaly_slow_t0:.2f}')
                ax4.fill_between(t_data, 0, S_cusum_slow, where=(t_data >= anomaly_slow_onset) & (t_data <= anomaly_slow_end), color='b', alpha=0.1)
                
            title_parts = []
            if anomaly_score >= sig_threshold:
                title_parts.append(f"Fast S={anomaly_score:.1f} ({anomaly_duration:.2f}d)")
            if anomaly_slow_score >= sig_threshold_slow:
                title_parts.append(f"Slow S={anomaly_slow_score:.1f} ({anomaly_slow_duration:.2f}d)")
            if not title_parts:
                title_parts.append("No Anomaly Triggered")
            
            ax4.set_title("CUSUM Anomaly Detector: " + " | ".join(title_parts))
            ax4.set_xlabel('BJD')
            ax4.set_ylabel('CUSUM statistic ($S_i$)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            event_id = filename.replace('.det.lc', '').replace('.lc', '')
            fig.suptitle(f'{event_id} Fit (chi2_dof = {chi2 / (N-3):.2f})', fontsize=14)
            
            plot_name = filename.replace('.lc', '_fit.png')
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, plot_name), dpi=150)
            plt.close(fig)
            
        # Save individual result CSV
        os.makedirs(res_dir, exist_ok=True)
        res_csv = os.path.join(res_dir, filename.replace('.lc', '.csv'))
        pd.DataFrame([res]).to_csv(res_csv, index=False)
        
        return res
    except Exception as e:
        err_res = {
            'filename': filename,
            'status': f'error: {e}'
        }
        os.makedirs(res_dir, exist_ok=True)
        res_csv = os.path.join(res_dir, filename.replace('.lc', '.csv'))
        pd.DataFrame([err_res]).to_csv(res_csv, index=False)
        return err_res

def main():
    parser = argparse.ArgumentParser(description="Fit all .lc files in a folder using the self-convolution pipeline.")
    parser.add_argument("--config", help="Path to YAML configuration file.")
    parser.add_argument("--sim-id", help="The identifier of the simulation to run (from the 'simulations' list in the config).")
    parser.add_argument("--dir", type=str, default=None, help="Directory containing .lc files.")
    parser.add_argument("--out", "-o", type=str, default=None, help="Directory to save output CSV and plots. Defaults to the input directory.")
    parser.add_argument("--skip-plots", action="store_true", default=None, help="Skip generating diagnostic plots.")
    parser.add_argument("--max-events", "-n", type=int, default=None, help="Maximum number of events/files to process.")
    parser.add_argument("--jobs", "-j", type=int, default=None, help="Number of parallel processes to use.")
    parser.add_argument("--skip-consolidation", action="store_true", default=None, help="Skip consolidating individual CSVs into the final unified CSV at the end.")
    args_namespace = parser.parse_args()

    # Load configuration from YAML and override with command line arguments
    config_dict = load_config(args_namespace)

    # Handle Simulation-specific overrides from Master YAML
    if args_namespace.sim_id:
        simulations = config_dict.get('simulations', [])
        target_sim = next((s for s in simulations if s.get('name') == args_namespace.sim_id), None)
        
        if target_sim:
            print(f"Found simulation '{args_namespace.sim_id}' in config. Applying overrides...")
            for k, v in target_sim.items():
                if k != 'name' and args_namespace.__dict__.get(k) is None:
                    config_dict[k] = v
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

    args = ConfigProxy(config_dict)
    
    if args.dir is None:
        print("Error: --dir is required.")
        sys.exit(1)
        
    dir_path = args.dir
    out_dir = args.out if args.out is not None else dir_path
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.isdir(dir_path):
        print(f"Error: Directory '{dir_path}' does not exist.")
        sys.exit(1)
        
    lc_files = sorted(glob.glob(os.path.join(dir_path, "*.lc")))
    if args.max_events is not None:
        lc_files = lc_files[:args.max_events]
    total_files = len(lc_files)
    if total_files == 0:
        print(f"No .lc files found in directory: {dir_path}")
        sys.exit(0)
        
    # ---------------------------------------------------------
    # ARRAY WORKLOAD SPLITTING
    # ---------------------------------------------------------
    task_id = "default"
    slurm_id = os.environ.get('SLURM_ARRAY_TASK_ID')
    slurm_count = os.environ.get('SLURM_ARRAY_TASK_COUNT')
    
    if slurm_id is not None:
        task_id = str(slurm_id)
        # Default to 32 if count isn't explicitly set in environment
        total_tasks = int(slurm_count) if slurm_count else 32 
        
        # Sub-select ONLY the files assigned to this specific task using modulo math on the stable full list
        lc_files_for_task = [f for i, f in enumerate(lc_files) if i % total_tasks == (int(slurm_id) % total_tasks)]
        print(f"Slurm Array Active: Task {task_id}/{total_tasks} allocated {len(lc_files_for_task)} files.")
    else:
        lc_files_for_task = lc_files
    # ---------------------------------------------------------

    # Check for already processed files (Uses os.walk to check all sharded subfolders)
    results_subdir = os.path.join(out_dir, "fit_results")
    processed_bases = set()
    if os.path.exists(results_subdir):
        for root, dirs, files in os.walk(results_subdir):
            for f in files:
                if f.endswith('.csv'):
                    processed_bases.add(f.replace('.csv', ''))
                
    lc_files_to_run = [f for f in lc_files_for_task if os.path.basename(f).replace('.lc', '') not in processed_bases]
    num_to_run = len(lc_files_to_run)
    
    print(f"Found {total_files} total .lc files.")
    print(f"Already processed: {len(processed_bases)} files. Files remaining for this task: {num_to_run}")
    
    # Setup plot directory if we need to create it early
    if slurm_id is not None:
        plot_dir = os.path.join(out_dir, "fit_plots", f"task_{task_id}")
    else:
        plot_dir = os.path.join(out_dir, "fit_plots")
        
    if not args.skip_plots:
        os.makedirs(plot_dir, exist_ok=True)
        
    results = []
    
    if num_to_run > 0:
        if args.jobs > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            print(f"Running {num_to_run} fits with {args.jobs} parallel processes...")
            with ProcessPoolExecutor(max_workers=args.jobs) as executor:
                futures = {executor.submit(fit_single_lc, lc_path, out_dir, args.skip_plots, task_id): lc_path for lc_path in lc_files_to_run}
                for idx, future in enumerate(as_completed(futures)):
                    lc_path = futures[future]
                    filename = os.path.basename(lc_path)
                    try:
                        res = future.result()
                        results.append(res)
                        print(f"[{idx+1}/{num_to_run}] Finished {filename}")
                    except Exception as e:
                        print(f"[{idx+1}/{num_to_run}] Failed {filename} with exception: {e}")
        else:
            print(f"Running {num_to_run} fits sequentially...")
            for idx, lc_path in enumerate(lc_files_to_run):
                filename = os.path.basename(lc_path)
                print(f"[{idx+1}/{num_to_run}] Processing {filename}...")
                res = fit_single_lc(lc_path, out_dir, args.skip_plots, task_id)
                results.append(res)
                
    # Consolidate ALL results from the individual files (both completed in this run and previously)
    results_csv = os.path.join(out_dir, "fit_results.csv")
    
    if not args.skip_consolidation:
        if slurm_id is not None:
            print(f"\nSkipping final consolidation for Slurm array task {task_id}.")
            print(f"To consolidate, run this script locally or on a single login node without SLURM_ARRAY_TASK_ID.")
        else:
            # Uses recursive globbing (**) to pull CSVs from all task subfolders
            csv_files = sorted(glob.glob(os.path.join(results_subdir, "**", "*.csv"), recursive=True))
            if len(csv_files) > 0:
                print(f"\nConsolidating {len(csv_files)} results into {results_csv} using memory-efficient streaming...")
                
                # Read header from the first file
                try:
                    with open(csv_files[0], 'r') as f_in:
                        header = f_in.readline()
                except Exception as e:
                    print(f"Error reading header from {csv_files[0]}: {e}")
                    sys.exit(1)
                    
                total_rows = 0
                with open(results_csv, 'w') as f_out:
                    f_out.write(header)
                    for f in csv_files:
                        try:
                            with open(f, 'r') as f_in:
                                f_in.readline() # skip header
                                data_row = f_in.readline()
                                if data_row:
                                    f_out.write(data_row)
                                    total_rows += 1
                        except Exception as e:
                            print(f"Warning: Failed to read {f}: {e}")
                print(f"Successfully consolidated results. Total rows: {total_rows}")
                print(f"Saved to: {results_csv}")
            else:
                print("\nNo individual result files found to consolidate.")
    else:
        print("\nSkipping final consolidation as requested (--skip-consolidation).")
        
    if not args.skip_plots:
        print(f"Diagnostic plots saved in: {plot_dir}/")

if __name__ == '__main__':
    main()
