#!/usr/bin/env python3
"""Factory entry point for all experiments.

Dispatches to the appropriate Experiment subclass based on the ``kind`` field
in the config (either at top level for direct task YAMLs, or under ``task.kind``
for generated experiment JSONs).

Usage:
    # Generated experiment config (composed via scripts/generate_config.py)
    python scripts/run.py --config config/experiments/sft_qwen3.5-0.8b/0.json

    # Direct task YAML (for serialize / split / metrics where no model is involved)
    python scripts/run.py --config config/task/serialize/default.yaml

    # Smoke test
    python scripts/run.py --config config/experiments/sft_qwen3.5-0.8b/0.json --test-run
"""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.files import read_config
from src.experiments.Serialize import SerializationExperiment
from src.experiments.Split import SplitExperiment
from src.experiments.Metrics import MetricsExperiment
from src.experiments.EditMetrics import EditMetricsExperiment
from src.trl.Inference import InferenceExperiment
from src.trl.SFT import SFTExperiment


EXP = {
    "serialize":    SerializationExperiment,
    "split":        SplitExperiment,
    "inference":    InferenceExperiment,
    "eval":         InferenceExperiment,
    "sft":          SFTExperiment,
    "metrics":      MetricsExperiment,
    "edit_metrics": EditMetricsExperiment,
}


def _resolve_kind(cfg) -> str:
    """Dispatch key: prefer cfg.task.kind, fall back to cfg.kind."""
    task = cfg.get("task", None)
    if task is not None:
        kind = task.get("kind", None)
        if kind:
            return kind
    kind = cfg.get("kind", None)
    if kind:
        return kind
    raise ValueError(
        "Config has no 'kind' dispatch field (expected under task.kind or top-level)."
    )


def main() -> None:
    p = ArgumentParser(description="Experiment factory")
    p.add_argument("--config", required=True, help="Path to config (JSON or YAML).")
    p.add_argument("--test-run", action="store_true",
                   help="Run in smoke-test mode (e.g. 10-step train).")
    args = p.parse_args()

    cfg = read_config(args.config)

    # For direct task YAMLs (no nested task:), wrap into standard shape so
    # subclasses can uniformly read from self.config.task.
    if "task" not in cfg:
        wrapped = {
            "name": cfg.get("name", Path(args.config).stem),
            "seed": cfg.get("seed", 42),
            "save_dir": cfg.get("save_dir", "outputs"),
            "task": cfg.toDict() if hasattr(cfg, "toDict") else dict(cfg),
        }
        from dotmap import DotMap
        cfg = DotMap(wrapped)

    kind = _resolve_kind(cfg)
    if kind not in EXP:
        raise ValueError(f"Unknown kind={kind!r}. Known: {sorted(EXP)}")

    ExpCls = EXP[kind]
    ExpCls(cfg, test_run=args.test_run).run()


if __name__ == "__main__":
    main()
