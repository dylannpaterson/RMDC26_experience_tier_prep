import os
import shutil
import argparse
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="Copy plots of selected events into a new directory.")
    parser.add_argument("--event-list", default="Experienced_event_list.txt", help="Path to the selected events list file.")
    parser.add_argument("--plots-dir", required=True, nargs='+', help="One or more directories containing the fit plots.")
    parser.add_argument("--output-dir", default="output/selected_plots", help="New directory to copy the plots into.")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.event_list):
        print(f"Error: Selected event list not found at {args.event_list}")
        return
        
    plots_dirs = []
    for d in args.plots_dir:
        if os.path.exists(d):
            plots_dirs.append(d)
            # Scan for nested subdirectories (like task_0, task_1, etc.)
            for root, dirs, files in os.walk(d):
                for subdir in dirs:
                    plots_dirs.append(os.path.join(root, subdir))
        else:
            print(f"Warning: Plots directory not found: {d}")
            
    if not plots_dirs:
        print("Error: No valid plots directories found.")
        return
        
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Reading selected events from {args.event_list}...")
    
    try:
        df = pd.read_csv(args.event_list, sep=r'\s+')
    except Exception as e:
        print(f"Error reading event list: {e}")
        return
        
    copied_count = 0
    missing_count = 0
    
    for idx, row in df.iterrows():
        runname = row['runname']
        subrun = int(row['subrun'])
        field = int(row['field'])
        event = int(row['event'])
        
        found = False
        for ext in ["det", "all"]:
            plot_name = f"{runname}_{subrun}_{field}_{event}.{ext}_fit.png"
            
            # Check in each plots directory
            for p_dir in plots_dirs:
                src_path = os.path.join(p_dir, plot_name)
                dst_path = os.path.join(args.output_dir, plot_name)
                
                if os.path.exists(src_path):
                    try:
                        shutil.copy2(src_path, dst_path)
                        copied_count += 1
                        found = True
                        break
                    except Exception as e:
                        print(f"Warning: Failed to copy {plot_name} from {p_dir}: {e}")
                        missing_count += 1
                        found = True
                        break
            if found:
                break
                
            # Try alternative runname (e.g. 611101 vs 61101 mismatch)
            alt_runname = runname.replace("611101", "61101") if "611101" in runname else runname.replace("61101", "611101")
            alt_plot_name = f"{alt_runname}_{subrun}_{field}_{event}.{ext}_fit.png"
            
            for p_dir in plots_dirs:
                alt_src_path = os.path.join(p_dir, alt_plot_name)
                dst_path = os.path.join(args.output_dir, plot_name)
                
                if os.path.exists(alt_src_path):
                    try:
                        shutil.copy2(alt_src_path, dst_path)
                        copied_count += 1
                        found = True
                        break
                    except Exception as e:
                        print(f"Warning: Failed to copy {alt_plot_name} from {p_dir}: {e}")
                        missing_count += 1
                        found = True
                        break
            if found:
                break
                
        if not found:
            primary_ext = "all" if subrun == 1 else "det"
            expected_name = f"{runname}_{subrun}_{field}_{event}.{primary_ext}_fit.png"
            print(f"Warning: Plot not found: {expected_name} in any of the directories.")
            missing_count += 1
                
    print(f"\n--- Copy Summary ---")
    print(f"Total events in list: {len(df)}")
    print(f"Successfully copied: {copied_count}")
    print(f"Missing/Failed: {missing_count}")
    print(f"Copied plots saved in: {args.output_dir}")

if __name__ == "__main__":
    main()
