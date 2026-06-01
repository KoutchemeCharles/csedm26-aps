#!/bin/bash -l
# Example SLURM template for computing both Table 1 (metrics) and Table 2
# (edit_metrics) for a single evaluation run.
#
# Submit with:
#   eval_name=<experiment_name> sbatch scripts/slurm/metrics.sh
# where <experiment_name> is a folder under config/experiments/.
#
#SBATCH --job-name=cb-metrics
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/metrics/metrics_%x_%j.out

set -euo pipefail

cd "${PROJECT_DIR:?set PROJECT_DIR to the repo root}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

# Activate your conda env here, e.g.:
#   conda activate csedm26-aps

: "${eval_name:?set eval_name=<experiment_name> when sbatching}"
SCRATCH="${SCRATCH:?set SCRATCH to your experiments root}"
TEST_CSV="${SCRATCH}/datasets/codebench/2024-1.csv"
CODEBENCH_ROOT="${CODEBENCH_ROOT:?set CODEBENCH_ROOT to the raw CodeBench dataset root}"

mkdir -p logs/metrics

config_path="config/experiments/${eval_name}/0.json"
run_id=$(python3 -c "import json; print(json.load(open('${config_path}'))['name'])")
run_dir="${SCRATCH}/${eval_name}/${run_id}"

# Table 1 — macro F1 over action types, per-class F1, accuracy.
metrics_config=$(mktemp --suffix=.yaml)
cat > "$metrics_config" <<EOF
kind: metrics
name: metrics
save_dir: ${run_dir}
input: ${run_dir}/inference.jsonl
output_dir: ${run_dir}/metrics/
exclude_actions:
  - GIVE_UP
EOF
python3 scripts/run.py --config "$metrics_config"
rm -f "$metrics_config"

# Table 2 — CodeBLEU + grade proximity on matched modification pairs.
edit_config=$(mktemp --suffix=.yaml)
cat > "$edit_config" <<EOF
kind: edit_metrics
name: edit_metrics
save_dir: ${run_dir}
predictions: ${run_dir}/inference.jsonl
dataset: ${TEST_CSV}
codebench_root: ${CODEBENCH_ROOT}
output_dir: ${run_dir}/edit_metrics/
skip_test_execution: false
EOF
python3 scripts/run.py --config "$edit_config"
rm -f "$edit_config"
