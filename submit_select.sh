#!/bin/bash
# ============================================================
# submit_select.sh
#
# SLURM array job to run select_events_multi.py in parallel.
#
# Usage:
#   sbatch submit_select.sh <sim_id>
#
# Example:
#   sbatch submit_select.sh experienced_sim_1
#
# To change the number of workers, edit N_WORKERS below and
# update --array=0-<N_WORKERS-1> to match.
# ============================================================

#SBATCH --job-name=select_events
#SBATCH --output=logs/select_%A_%a.out
#SBATCH --error=logs/select_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00

set -e
mkdir -p logs

# Check if SIM_ID is provided
if [ -z "$1" ]; then
    echo "Error: No simulation ID provided."
    echo "Usage: sbatch submit_select.sh <sim_id>"
    exit 1
fi

SIM_ID=$1                     # Must match --array=0-<N_WORKERS-1> above
CONFIG="experienced_sims.yaml"
SCRIPT="select_events_multi.py"

module load mamba
mamba activate ~/synthpop_env

python $SCRIPT \
    --config "$CONFIG" \
    --sim-id "$SIM_ID" 

echo "=========================================================="
echo "Worker $SLURM_ARRAY_TASK_ID finished at $(date)"
echo "=========================================================="
