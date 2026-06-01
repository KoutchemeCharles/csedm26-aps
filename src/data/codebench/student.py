from __future__ import annotations

"""
Parser for CodeBench user.data files.

Format:
  -- SECTION HEADER:
  ---- key: value
  ---- key: value
  ...
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class StudentProfile:
    student_id: str
    course_name: Optional[str] = None
    institution_name: Optional[str] = None
    school_type: Optional[str] = None
    has_pc: Optional[str] = None
    internet_access: Optional[str] = None
    prior_programming: Optional[str] = None
    sex: Optional[str] = None
    year_of_birth: Optional[str] = None
    civil_status: Optional[str] = None


def parse_user_data(text: str, student_id: str = "") -> StudentProfile:
    """Parse the contents of a user.data file into a StudentProfile."""
    profile = StudentProfile(student_id=student_id)
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("----"):
            continue
        # Strip leading dashes and split on first colon
        content = line.lstrip("-").strip()
        if ":" not in content:
            continue
        key, _, value = content.partition(":")
        key = key.strip().lower()
        value = value.strip()

        if key == "course name":
            profile.course_name = value
        elif key == "institution name" and profile.institution_name is None:
            profile.institution_name = value
        elif key == "school type":
            profile.school_type = value
        elif key == "has a pc at home":
            profile.has_pc = value
        elif key == "this pc has access to internet":
            profile.internet_access = value
        elif key == "previous experience of any computer language":
            profile.prior_programming = value
        elif key == "sex":
            profile.sex = value
        elif key == "year of birth":
            profile.year_of_birth = value
        elif key == "civil status":
            profile.civil_status = value

    return profile


def load_student(path: Path) -> StudentProfile:
    """Load and parse a user.data file from disk."""
    student_id = path.parent.name
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_user_data(text, student_id=student_id)
