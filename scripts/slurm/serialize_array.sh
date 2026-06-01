#!/bin/bash -l
# Example SLURM array job that serializes all three semesters in parallel.
#
# Submit with:
#   sbatch scripts/slurm/serialize_array.sh
#
#SBATCH --job-name=cb-serialize
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --array=0-2
#SBATCH --output=logs/serialize/serialize_%A_%a.out

set -euo pipefail

cd "${PROJECT_DIR:?set PROJECT_DIR to the repo root}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

# Activate your conda env here, e.g.:
#   conda activate csedm26-aps

configs=(
    config/task/serialize/2023-1.yaml
    config/task/serialize/2023-2.yaml
    config/task/serialize/2024-1.yaml
)
config="${configs[$SLURM_ARRAY_TASK_ID]}"

mkdir -p logs/serialize
python3 scripts/run.py --config "$config"
