from __future__ import annotations

"""
Parser for CodeBench assessments/{id}.data files.

Format:
  -- ASSESSMENT DATA:
  ---- assessment title: Lab 4 – Repetição por Condição (while)
  ---- class name: Introdução à Programação de Computadores
  ---- class number: 523
  ---- start: 2023-09-12 09:30
  ---- end: 2023-09-28 07:59
  ---- language: Python 3
  ---- type: homework
  ---- weight: 1
  ---- total_exercises: 16
  -- EXERCISES:
  ---- exercise 01: 6580
  ---- exercise 02: 6039
  ...
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Assessment:
    assessment_id: str
    title: Optional[str] = None
    class_name: Optional[str] = None
    type: Optional[str] = None        # "homework" | "exam"
    language: Optional[str] = None
    exercise_ids: list[str] = field(default_factory=list)


def parse_assessment(text: str, assessment_id: str = "") -> Assessment:
    """Parse the contents of an assessments/{id}.data file."""
    a = Assessment(assessment_id=assessment_id)
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("----"):
            continue
        content = line.lstrip("-").strip()
        if ":" not in content:
            continue
        key, _, value = content.partition(":")
        key = key.strip().lower()
        value = value.strip()

        if key == "assessment title":
            a.title = value
        elif key == "class name":
            a.class_name = value
        elif key == "language":
            a.language = value
        elif key == "type":
            a.type = value
        elif key.startswith("exercise "):
            if value:
                a.exercise_ids.append(value)

    return a


def load_assessment(path: Path) -> Assessment:
    """Load and parse an assessment .data file from disk."""
    assessment_id = path.stem
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_assessment(text, assessment_id=assessment_id)
