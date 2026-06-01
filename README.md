# Artificial Programming Students as Tool-Calling Agents

Code for the paper accepted at the **CSEDM 2026** workshop (EDM 2026).

We model CS1 student programming behavior as a sequence of **six discrete tool
calls** (`EDIT`, `ADD`, `DELETE`, `EXECUTE`, `SUBMIT`, `GIVE_UP`) extracted
from CodeBench keystroke logs, and fine-tune small open-weight LLMs
(Qwen3.5-0.8B/2B/4B) to simulate next student actions. The format maps
directly onto the function-calling interface that modern instruction-tuned
LLMs already understand, so the same artifacts can be trained on, evaluated,
and *replayed* through an executor for end-to-end student simulation.

The rationale behind the non-obvious design decisions (snippet results,
structural segmentation, `GIVE_UP`, bin-mode evaluation, etc.) is documented
in [`docs/design.md`](docs/design.md).

## Setup

```bash
conda env create -f environment.yaml
conda activate csedm26-aps
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

cp .env.example .env   # then fill in HF_ACCESS_TOKEN / HF_API_TOKEN / OPENAI_API_KEY
```

## Data

The pipeline expects raw [CodeBench](https://codebench.icomp.ufam.edu.br/)
keystroke logs laid out by semester / class / student, plus the problem
descriptions CSV. Point `codebench_root` (in `config/task/serialize/*.yaml`)
and `path` (in `config/data/*.yaml`) at your local copies. The placeholder
paths in those YAMLs are `/path/to/codebench` and `/path/to/experiments`.

## Quickstart

Experiments are composed from three YAMLs (`model`, `data`, `task`) into a
single JSON config and executed by `scripts/run.py`. Example: run zero-shot
next-tool inference for Qwen3.5-0.8B on the 2024-1 semester.

```bash
python scripts/generate_config.py \
    --name qwen3.5-0.8b_next_tool \
    --model config/model/qwen3.5-0.8b.yaml \
    --dataset config/data/codebench_test.yaml \
    --task config/task/inference/next_tool.yaml

python scripts/run.py --config config/experiments/qwen3.5-0.8b_next_tool/0.json
```

`scripts/run.py` dispatches on the `kind:` field of the task YAML
(`serialize`, `split`, `inference`/`eval`, `sft`, `metrics`, `edit_metrics`).
Data-prep tasks (no model/dataset to compose) can be run directly:

```bash
python scripts/run.py --config config/task/serialize/2024-1.yaml
```

## Reproducing the paper

Cross-semester evaluation: train on **2023-1**, test on **2024-1**.

1. **Serialize** raw CodeBench logs into tool-call conversations (one CSV per
   semester). Configs: `config/task/serialize/{2023-1,2024-1}.yaml`.
2. **Train** SFT models for each size. Configs:
   `config/task/train/sft-qwen3.5-{0.8b,2b,4b}.yaml` paired with
   `config/data/codebench_train.yaml` (which points to `2023-1.csv`).
3. **Evaluate** baseline and SFT models on `2024-1.csv` with
   `config/task/eval/bin_steps.yaml` (default, ~60-70% cheaper than the
   exhaustive `all_steps.yaml`).
4. **Metrics**: `src/experiments/Metrics.py` produces Table 1 (macro F1 over
   action types). `src/experiments/EditMetrics.py` produces Table 2 (CodeBLEU
   and grade proximity on matched modification pairs).
5. Final tables and figures are assembled in
   [`notebooks/paper_results.ipynb`](notebooks/paper_results.ipynb).

Per-step SLURM templates are in [`scripts/slurm/`](scripts/slurm/) (see
*Cluster scripts* below).

The two notebooks read their data path from environment variables
(`CSEDM_DATA_DIR` for `explore_dataset.ipynb`, `CSEDM_EXP_BASE` for
`paper_results.ipynb`) and fall back to a `/path/to/...` placeholder if unset
— either export the variables before launching Jupyter or edit the
configuration cell at the top of the notebook.

## Repository layout

```
src/             core library
  data/          codebench parsing, serialization, tool-call dataset
  executor/      ToolExecutor + state/runner/grader (replay & inference)
  experiments/   Serialize, Split, Metrics, EditMetrics
  trl/           SFT + Inference task entrypoints (TRL / vLLM)
  model/         vLLM and Unsloth wrappers
config/          model / data / task YAML configs
scripts/run.py             CLI dispatcher (reads task `kind:`)
scripts/generate_config.py composes model/data/task YAMLs → experiment JSON
scripts/slurm/             example SLURM templates (one per pipeline step)
notebooks/                 explore_dataset + paper_results
docs/design.md             rationale behind non-obvious design choices
```

## Cluster scripts

[`scripts/slurm/`](scripts/slurm/) ships four atomic SLURM templates —
`serialize_array.sh`, `train.sh`, `inference.sh`, `metrics.sh` — that
correspond to the four pipeline steps. They are intentionally generic: no
`module load`, no hard-coded partition, no cluster-specific paths. Before
submitting on your cluster you will need to:

- pick a partition (`#SBATCH --partition=...`) and GPU constraint that fits
  the model size (Qwen3.5 requires bf16, so A100/H100/H200-class GPUs);
- activate your conda env (placeholder comment marks the spot);
- export `PROJECT_DIR` (repo root), `SCRATCH` (experiments root used by
  `metrics.sh`), and `CODEBENCH_ROOT` (raw CodeBench root used by
  `metrics.sh`);
- pass the experiment folder via the `folder=` (train/inference) or
  `eval_name=` (metrics) env var when calling `sbatch`.

## Related work

Companion paper P0 (EDM 2026, FalconCode submission-level):
[`KoutchemeCharles/edm-conv-ser`](https://github.com/KoutchemeCharles/edm-conv-ser).
This repo extends that line of work to keystroke granularity.
