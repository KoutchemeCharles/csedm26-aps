#!/usr/bin/env python3
"""Generate experiment configuration JSON files.

Composes independent YAML configs (model, dataset, task) into a single
experiment JSON that ``scripts/inference.py --config`` can consume.

Usage
-----
    python scripts/generate_config.py \
        --name  qwen3.5_next_tool \
        --model config/model/qwen3.5-0.8b.yaml \
        --dataset config/data/codebench_test.yaml \
        --task  config/task/inference/next_tool.yaml

    # Multiple datasets:
    python scripts/generate_config.py \
        --name  qwen3.5_all \
        --model config/model/qwen3.5-0.8b.yaml \
        --dataset config/data/codebench_train.yaml config/data/codebench_test.yaml \
        --task  config/task/inference/next_tool.yaml

Generated config is saved to ``config/experiments/{name}/{id}.json``.
"""

from __future__ import annotations

import glob
import os
from argparse import ArgumentParser

from src.utils.files import create_dir, load_json, load_yaml, save_json


def parse_args():
    parser = ArgumentParser(description="Generate experiment configurations")
    parser.add_argument(
        "--name", required=True, help="Experiment name (used as folder name)."
    )
    parser.add_argument("--model", help="Path to model YAML config.")
    parser.add_argument(
        "--dataset",
        required=True,
        nargs="+",
        help="One or more dataset config paths (YAML/JSON, supports globs).",
    )
    parser.add_argument("--task", required=True, help="Path to task YAML config.")
    parser.add_argument(
        "--config_dir",
        default="config/experiments",
        help="Directory to save generated experiment configs.",
    )
    parser.add_argument(
        "--save_dir",
        default="/path/to/experiments/",
        help="Base directory where experiment results are saved.",
    )
    return parser.parse_args()


def _load(path: str) -> dict:
    """Load a JSON or YAML file."""
    if path.endswith(".json"):
        return load_json(path)
    elif path.endswith((".yaml", ".yml")):
        return load_yaml(path)
    else:
        raise ValueError(f"Unsupported config extension: {path}")


def _load_maybe(value):
    """Load a value if it's a path to a config file, else return as-is."""
    if isinstance(value, str) and (
        value.endswith(".json") or value.endswith((".yaml", ".yml"))
    ):
        return _load(value)
    return value


def _create_config_name(args: dict) -> str:
    """Build a descriptive config name: {model}_{task}_{dataset}."""
    parts = []
    if args.get("model"):
        parts.append(os.path.basename(args["model"]).replace(".yaml", ""))
    parts.append(
        os.path.basename(args["task"]).replace(".yaml", "")
    )
    if isinstance(args["dataset"], list):
        ds = "+".join(
            os.path.basename(d).replace(".yaml", "") for d in args["dataset"]
        )
    else:
        ds = os.path.basename(args["dataset"]).replace(".yaml", "")
    parts.append(ds)
    return "_".join(parts)


def create_experiment(args: dict) -> str:
    """Compose configs and save the experiment JSON. Returns the save path."""
    config_name = _create_config_name(args)
    config = {
        "name": config_name,
        "save_dir": os.path.join(args["save_dir"], args["name"]),
        "seed": 42,
    }

    skip_keys = {"name", "save_dir", "seed", "config_dir"}
    for key in args:
        if key in skip_keys:
            continue

        if key == "dataset":
            # Resolve globs and load each dataset config
            dataset_files = []
            for ds_path in args[key]:
                matches = sorted(glob.glob(ds_path))
                if not matches:
                    raise ValueError(f"No files matched pattern: {ds_path}")
                dataset_files.extend(matches)
            config[key] = [_load(f) for f in dataset_files]
        else:
            config[key] = _load_maybe(args[key])

    # Save to config/experiments/{name}/{id}.json
    configs_save_dir = os.path.join(args["config_dir"], args["name"])
    create_dir(configs_save_dir)
    config_id = len(os.listdir(configs_save_dir))
    save_path = os.path.join(configs_save_dir, f"{config_id}.json")
    save_json(config, save_path)
    return save_path


def main():
    args = vars(parse_args())
    save_path = create_experiment(args)
    print(f"Config saved to: {save_path}")


if __name__ == "__main__":
    main()
