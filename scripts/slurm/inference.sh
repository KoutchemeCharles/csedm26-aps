#!/bin/bash -l
# Example SLURM template for an inference job (vLLM, single GPU).
# Adjust partition / time / GPU constraints for your cluster.
#
# Submit with:
#   folder=<experiment_name> sbatch scripts/slurm/inference.sh
#
#SBATCH --job-name=cb-inference
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --output=logs/inference/inference_%A_%a.out

set -euo pipefail

cd "${PROJECT_DIR:?set PROJECT_DIR to the repo root}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

# Shared HF / vLLM caches so weights are downloaded only once.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$HOME/.cache/vllm}"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT"

# Load API keys from .env (gitignored).
source .env

# Activate your conda env here, e.g.:
#   conda activate csedm26-aps

mkdir -p logs/inference
config_path="$(pwd)/config/experiments/${folder:?set folder=<experiment_name> when sbatching}/${SLURM_ARRAY_TASK_ID:-0}.json"

python3 scripts/run.py --config "$config_path"
