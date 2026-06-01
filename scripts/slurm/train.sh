#!/bin/bash -l
# Example SLURM template for an SFT training job (Unsloth + TRL, single GPU).
# Qwen3.5 requires bf16, so use an A100/H100/H200-class GPU; V100 is unsuitable
# (Unsloth refuses fp16 for qwen3_5 and V100 has no native bf16, producing a
# `BFloat16 != Half` dtype mismatch).
#
# Submit with:
#   folder=<experiment_name> sbatch scripts/slurm/train.sh
# For Qwen3.5-4B, add: --gres=gpu:1,min-vram:35g
#
#SBATCH --job-name=cb-sft
#SBATCH --mem=48GB
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=logs/train/train_%A_%a.out

set -euo pipefail

cd "${PROJECT_DIR:?set PROJECT_DIR to the repo root}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_HOME"

# Load API keys from .env (gitignored).
source .env

# Activate your conda env here, e.g.:
#   conda activate csedm26-aps

mkdir -p logs/train
config_path="$(pwd)/config/experiments/${folder:?set folder=<experiment_name> when sbatching}/${SLURM_ARRAY_TASK_ID:-0}.json"

python3 scripts/run.py --config "$config_path"
