from __future__ import annotations

"""
Parser for CodeBench executions/{id}.log files.

These logs contain explicit test case inputs, which are the authoritative
source for stdin values (better than stdout-echo reconstruction).

Format (blocks separated by a line of *-*-*-...*):

  == TEST (2017-03-13 17:31:14)
  -- CODE:
  <full code>
  -- OUTPUT:
  <stdout>

  == SUBMITION (2017-03-13 17:31:26)
  -- CODE:
  <full code>
  -- EXECUTION TIME:
  0.217621
  -- TEST CASE 1:
  ---- input:
  xx
  ---- correct output:
  75
  ---- user output:
  soma
  -- GRADE:
  0%

Note: "SUBMITION" is the dataset's spelling (not a typo).
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_SEPARATOR = re.compile(r"^[\*\-]+\s*$", re.MULTILINE)
_BLOCK_HEADER = re.compile(r"^== (TEST|SUBMITION)\s*(?:\(([^)]+)\))?", re.IGNORECASE)
_SECTION = re.compile(r"^-- ([A-Z][A-Z0-9 ]+):\s*$", re.IGNORECASE | re.MULTILINE)
_TS_FMT = "%Y-%m-%d %H:%M:%S"


def _parse_timestamp(s: str) -> Optional[datetime]:
    if not s:
        return None
    try:
        return datetime.strptime(s.strip(), _TS_FMT)
    except ValueError:
        return None


@dataclass
class TestCase:
    index: int
    input: str
    correct_output: str
    user_output: str


@dataclass
class TestRun:
    timestamp: Optional[datetime]
    code: str
    output: str       # raw stdout (no test cases recorded for local runs)


@dataclass
class Submission:
    timestamp: Optional[datetime]
    code: str
    execution_time: Optional[float]
    test_cases: list[TestCase] = field(default_factory=list)
    grade: Optional[str] = None      # e.g. "100%" | "0%"


@dataclass
class ExecutionLog:
    test_runs: list[TestRun] = field(default_factory=list)
    submissions: list[Submission] = field(default_factory=list)

    def all_test_cases(self) -> list[TestCase]:
        """Return test cases from the last submission (authoritative)."""
        for sub in reversed(self.submissions):
            if sub.test_cases:
                return sub.test_cases
        return []

    def final_grade(self) -> Optional[str]:
        """Grade from the last submission."""
        for sub in reversed(self.submissions):
            if sub.grade is not None:
                return sub.grade
        return None


# ── block-level parser ────────────────────────────────────────────────────────

def _parse_block(block: str) -> Optional[TestRun | Submission]:
    """Parse a single == TEST or == SUBMITION block."""
    lines = block.strip().splitlines()
    if not lines:
        return None

    header_match = _BLOCK_HEADER.match(lines[0].strip())
    if not header_match:
        return None

    kind = header_match.group(1).upper()
    ts = _parse_timestamp(header_match.group(2) or "")

    # Split the block body into named sections
    # Sections are delimited by lines matching "-- SECTION NAME:"
    sections: dict[str, str] = {}
    current_section: Optional[str] = None
    section_lines: list[str] = []

    for line in lines[1:]:
        m = _SECTION.match(line)
        if m:
            if current_section is not None:
                sections[current_section] = "\n".join(section_lines).strip()
            current_section = m.group(1).strip().upper()
            section_lines = []
        else:
            if current_section is not None:
                section_lines.append(line)

    if current_section is not None:
        sections[current_section] = "\n".join(section_lines).strip()

    code = sections.get("CODE", "")

    if kind == "TEST":
        return TestRun(
            timestamp=ts,
            code=code,
            output=sections.get("OUTPUT", ""),
        )

    # SUBMITION
    exec_time_str = sections.get("EXECUTION TIME", "")
    try:
        exec_time: Optional[float] = float(exec_time_str) if exec_time_str else None
    except ValueError:
        exec_time = None

    grade = sections.get("GRADE", None)

    # Parse test cases: keys like "TEST CASE 1", "TEST CASE 2", ...
    test_cases: list[TestCase] = []
    tc_pattern = re.compile(r"^TEST CASE (\d+)$")
    tc_keys = sorted(
        [(int(tc_pattern.match(k).group(1)), k) for k in sections if tc_pattern.match(k)]
    )

    for idx, key in tc_keys:
        tc_text = sections[key]
        tc_input, tc_correct, tc_user = _parse_test_case_fields(tc_text)
        test_cases.append(TestCase(
            index=idx,
            input=tc_input,
            correct_output=tc_correct,
            user_output=tc_user,
        ))

    return Submission(
        timestamp=ts,
        code=code,
        execution_time=exec_time,
        test_cases=test_cases,
        grade=grade,
    )


def _parse_test_case_fields(text: str) -> tuple[str, str, str]:
    """
    Parse the inner fields of a TEST CASE block:
      ---- input:\\n...
      ---- correct output:\\n...
      ---- user output:\\n...
    """
    field_re = re.compile(r"^----\s*(input|correct output|user output)\s*:", re.IGNORECASE)
    fields: dict[str, list[str]] = {}
    current: Optional[str] = None

    for line in text.splitlines():
        m = field_re.match(line.strip())
        if m:
            current = m.group(1).strip().lower()
            fields[current] = []
        elif current is not None:
            fields[current].append(line)

    def get(key: str) -> str:
        return "\n".join(fields.get(key, [])).strip()

    return get("input"), get("correct output"), get("user output")


# ── public API ────────────────────────────────────────────────────────────────

def parse_execution_log(text: str) -> ExecutionLog:
    """Parse the contents of an executions/{id}.log file."""
    log = ExecutionLog()
    # Split on separator lines
    blocks = _SEPARATOR.split(text)
    for block in blocks:
        parsed = _parse_block(block)
        if isinstance(parsed, TestRun):
            log.test_runs.append(parsed)
        elif isinstance(parsed, Submission):
            log.submissions.append(parsed)
    return log


def load_execution_log(path: Path) -> ExecutionLog:
    """Load and parse an execution log file from disk."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_execution_log(text)
