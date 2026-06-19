#!/bin/bash
#SBATCH --job-name=microlens_parallel_fits
#SBATCH --output=logs/fit_%A_%a.out    # %A is array job ID, %a is array task index
#SBATCH --error=logs/fit_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16             # Request 16 CPU cores per node
#SBATCH --mem=32G                      # Request 32 GB memory
#SBATCH --time=12:00:00                # Walltime limit (HH:MM:SS)

# Ensure we exit on any error
set -e

# Create log directory if it doesn't exist
mkdir -p logs

# Activate cluster environment
module load mamba
mamba activate ~/synthpop_env

SCRIPT_PATH="Experienced_Scripts/fit_experienced_folder.py"

# Default inputs if not provided as command line arguments to sbatch
INPUT_DIR="${1:-output/RMDC26_CPSQ61101/lc}"
OUTPUT_DIR="${2:-$INPUT_DIR}"

echo "=========================================================="
echo "Starting microlens fit job array at $(date)"
echo "SLURM Job ID: $SLURM_JOB_ID"
echo "SLURM Array Job ID: $SLURM_ARRAY_JOB_ID"
echo "SLURM Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Running on node: $SLURM_NODELIST"
echo "Allocated CPU cores: $SLURM_CPUS_PER_TASK"
echo "Target data folder: $INPUT_DIR"
echo "=========================================================="

# Run the python script with the --skip-consolidation flag to avoid write conflicts
python3 $SCRIPT_PATH \
    --config "experienced_sims.yaml" \
    --dir "$INPUT_DIR" \
    --out "$OUTPUT_DIR" \
    --jobs "$SLURM_CPUS_PER_TASK" \
    --skip-consolidation

echo "=========================================================="
echo "Job finished at $(date)"
echo "=========================================================="
