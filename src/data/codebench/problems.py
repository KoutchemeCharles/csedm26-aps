from __future__ import annotations

"""
Load problem descriptions from the CodeBench problems CSV.

CSV columns: Id, Enunciado, Tópico, Contexto, English
Source: https://github.com/filipedwan/IEEE-Access-CS1-Topic-Prediction
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ProblemDescription:
    exercise_id: int
    description_pt: str
    description_en: str
    topic: str
    context: str


def _clean_description(text: str) -> str:
    """
    Clean a raw description from the CSV:
      1. Remove trailing lines that are just a quote character (CSV artifact)
      2. Strip the first line (duplicates the exercise title)
      3. Strip leading/trailing blank lines
    """
    lines = text.splitlines()

    # Remove trailing quote-only lines (artifact: every description ends with "\n")
    while lines and lines[-1].strip() in ('"', "'", ""):
        lines.pop()

    # Remove first line (title)
    if len(lines) > 1:
        lines = lines[1:]
        # Strip blank lines right after the title
        while lines and not lines[0].strip():
            lines.pop(0)

    return "\n".join(lines).strip()


def load_descriptions(csv_path: str | Path) -> dict[int, ProblemDescription]:
    """
    Parse the problems-descriptions CSV and return a dict keyed by exercise_id.

    Parameters
    ----------
    csv_path : str | Path
        Path to problems-descriptions.csv.

    Returns
    -------
    dict[int, ProblemDescription]
    """
    path = Path(csv_path)
    descriptions: dict[int, ProblemDescription] = {}

    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                exercise_id = int(row["Id"])
            except (KeyError, ValueError):
                continue
            descriptions[exercise_id] = ProblemDescription(
                exercise_id=exercise_id,
                description_pt=_clean_description(row.get("Enunciado", "").strip()),
                description_en=_clean_description(row.get("English", "").strip()),
                topic=row.get("Tópico", "").strip(),
                context=row.get("Contexto", "").strip(),
            )

    return descriptions
