from __future__ import annotations

"""
System prompt and user turn templates for the TRL tool-calling format.

The system turn encodes the student's persona only (no tool text — tools are
passed separately via the `tools` field in the conversation dict).
The user turn encodes the exercise specification: problem description when
available, with test cases as examples.
"""

from typing import Optional

from src.data.codebench.student import StudentProfile
from src.data.codebench.execution import ExecutionLog


# ── system turn ───────────────────────────────────────────────────────────────

def build_system_prompt(profile: Optional[StudentProfile] = None) -> str:
    """
    Build the system turn: student persona + tool-only instruction.
    Tool definitions are not included here; they are passed via `tools`.
    """
    base = _build_persona(profile) if profile is not None else (
        "You are a university student learning to program in Python."
    )
    return base + _TOOL_ONLY_INSTRUCTION


# Appended to every system prompt to enforce tool-call-only responses.
_TOOL_ONLY_INSTRUCTION = (
    " Always respond by calling exactly one of the available tools."
    " Never reply with natural language or code blocks."
)


def _build_persona(profile: StudentProfile) -> str:
    lines = ["You are a university student learning to program in Python."]

    if profile.course_name:
        lines.append(f"You are studying {profile.course_name}.")

    if profile.prior_programming and profile.prior_programming.lower().startswith("no"):
        lines.append("You have no prior programming experience.")
    elif profile.prior_programming and profile.prior_programming.lower().startswith("yes"):
        lang = profile.prior_programming
        lines.append(f"You have some prior programming experience ({lang}).")

    if profile.school_type:
        lines.append(f"You attended a {profile.school_type}.")

    return " ".join(lines)


# ── user turn ─────────────────────────────────────────────────────────────────

def build_user_prompt(
    exercise_id: str,
    assessment_title: Optional[str] = None,
    execution_log: Optional[ExecutionLog] = None,
    description: Optional[str] = None,
    topic: Optional[str] = None,
) -> str:
    """
    Build the user turn from available metadata.

    Only the problem description is included — no test cases (students don't
    see those during the exercise).
    """
    parts: list[str] = []

    header = f"Exercise {exercise_id}"
    if assessment_title:
        header += f"  —  {assessment_title}"
    parts.append(header)

    if topic:
        parts.append(f"Topic: {topic}")

    parts.append("Language: Python 3\n")

    if description:
        parts.append("Problem statement:\n")
        parts.append(description)
        parts.append("")

    return "\n".join(parts)
