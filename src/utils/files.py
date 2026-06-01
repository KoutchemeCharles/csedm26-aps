"""
Path helpers, config I/O, and semester glob patterns for the CodeBench
directory layout.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

try:
    from yaml import CLoader as Loader
except ImportError:
    from yaml import Loader

from dotmap import DotMap


# ── config I/O ───────────────────────────────────────────────────────────────


def load_json(filename: str | Path) -> dict:
    """Load a JSON file and return the parsed dict."""
    with open(filename, "r") as f:
        return json.load(f)


def load_yaml(filename: str | Path) -> dict:
    """Load a YAML file and return the parsed dict."""
    with open(filename, "r") as f:
        return yaml.load(f, Loader=Loader)


def save_json(data: dict, filename: str | Path) -> None:
    """Save *data* as a formatted JSON file."""
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)


def read_config(filename: str | Path) -> DotMap:
    """Read a JSON or YAML config file and return a DotMap."""
    filename = str(filename)
    if filename.endswith(".json"):
        data = load_json(filename)
    elif filename.endswith((".yaml", ".yml")):
        data = load_yaml(filename)
    else:
        raise ValueError(f"Unsupported config extension: {filename}")
    return DotMap(data)


def create_dir(path: str | Path, clear: bool = False) -> Path:
    """Create a directory (and parents). Optionally clear it first."""
    p = Path(path)
    if clear and p.exists():
        import shutil
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ── CodeBench path helpers ───────────────────────────────────────────────────


def codemirror_log_path(
    root: Path,
    semester: str,
    class_id: str,
    student_id: str,
    assessment_id: str,
    exercise_id: str,
) -> Path:
    return (
        root / semester / class_id / "users" / student_id
        / "codemirror" / f"{assessment_id}_{exercise_id}.log"
    )


def execution_log_path(
    root: Path,
    semester: str,
    class_id: str,
    student_id: str,
    assessment_id: str,
    exercise_id: str,
) -> Path:
    return (
        root / semester / class_id / "users" / student_id
        / "executions" / f"{assessment_id}_{exercise_id}.log"
    )


def user_data_path(
    root: Path, semester: str, class_id: str, student_id: str
) -> Path:
    return root / semester / class_id / "users" / student_id / "user.data"


def assessment_data_path(
    root: Path, semester: str, class_id: str, assessment_id: str
) -> Path:
    return root / semester / class_id / "assessments" / f"{assessment_id}.data"


def iter_semesters(root: Path, semesters: list[str] | None = None):
    """Yield semester directory paths, filtered to `semesters` if given."""
    for p in sorted(root.iterdir()):
        if p.is_dir() and (semesters is None or p.name in semesters):
            yield p
