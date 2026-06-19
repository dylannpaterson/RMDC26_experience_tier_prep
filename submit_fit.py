#!/usr/bin/env python3
import argparse
import yaml
import os
import sys
import subprocess
import glob

def main():
    parser = argparse.ArgumentParser(description="Submit a SLURM array job for fit_experienced_folder.py.")
    parser.add_argument("--config", required=True, help="Path to the Master YAML configuration file.")
    parser.add_argument("--sim-id", required=True, help="The ID of the simulation to submit.")
    parser.add_argument("--nodes", type=int, default=1, help="Number of nodes to request (default: 1).")
    parser.add_argument("--cpus-per-task", type=int, default=1, help="CPUs per task (default: 1).")
    parser.add_argument("--mem", default="8G", help="Memory per task (default: 8G).")
    parser.add_argument("--time", default="01:00:00", help="Time limit (default: 01:00:00).")
    parser.add_argument("--partition", default=None, help="SLURM partition (default: None).")
    parser.add_argument("--output-dir", default="slurm_jobs", help="Directory to save the generated .sh file (default: slurm_jobs).")
    args = parser.parse_args()

    # 1. Load the Master YAML
    if not os.path.exists(args.config):
        print(f"Error: Config file {args.config} not found.")
        sys.exit(1)

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # 2. Find the simulation
    simulations = config.get('simulations', [])
    target_sim = next((s for s in simulations if s.get('name') == args.sim_id), None)

    if not target_sim:
        print(f"Error: Simulation '{args.sim_id}' not found in config.")
        sys.exit(1)

    # 3. Determine the number of files (the 'array size')
    # We look for the 'dir' in target_sim and count .lc files
    lc_dir = target_sim.get('dir')
    if not lc_dir or not os.path.isdir(lc_dir):
        print(f"Error: LC directory '{lc_dir}' not found for simulation '{args.sim_id}'.")
        sys.exit(1)

    lc_files = sorted(glob.glob(os.path.join(lc_dir, "*.lc")))
    num_tasks = len(lc_files)
    if num_tasks == 0:
        print(f"Error: No .lc files found in {lc_dir}")
        sys.exit(1)

    print(f"Simulation '{args.sim_id}' has {num_tasks} lightcurves. Submitting array of {num_tasks} tasks...")

    # 4. Generate the SLURM script
    os.makedirs(args.output_dir, exist_ok=True)
    job_script_path = os.path.join(args.output_dir, f"submit_fit_{args.sim_id}.sh")

    with open(job_script_path, 'w') as f:
        f.write("#!/bin/bash\n")
        f.write(f"#SBATCH --job-name=fit_{args.sim_id}\n")
        f.write(f"#SBATCH --array=0-{num_tasks-1}\n")
        f.write(f"#SBATCH --nodes={args.nodes}\n")
        f.write(f"#SBATCH --cpus-per-task={args.cpus_per_task}\n")
        f.write(f"#SBATCH --mem={args.mem}\n")
        f.write(f"#SBATCH --time={args.time}\n")
        if args.partition:
            f.write(f"#SBATCH --partition={args.partition}\n")
        f.write(f"#SBATCH --output={args.output_dir}/{args.sim_id}_%A_%a.out\n")
        f.write(f"#SBATCH --error={args.output_dir}/{args.sim_id}_%A_%a.err\n\n")
        
        # The actual command
        f.write(f"python fit_experienced_folder.py --config {args.config} --sim-id {args.sim_id} --n-workers {num_tasks} --worker-index $SLURM_ARRAY_TASK_ID\n")

    print(f"Generated SLURM script: {job_script_path}")

    # 5. Submit the job
    print("Submitting to SLURM...")
    try:
        result = subprocess.run(['sbatch', job_script_path], capture_output=True, text=True, check=True)
        print(result.stdout.strip())
    except subprocess.CalledProcessError as e:
        print(f"Error submitting job: {e.stderr}")
        sys.exit(1)
    except FileNotFoundError:
        print("Error: 'sbatch' command not found. Are you on a SLURM cluster?")
        sys.exit(1)

if __name__ == "__main__":
    main()
