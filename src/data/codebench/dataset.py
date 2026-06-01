from __future__ import annotations

"""
CodeBench dataset iterator.

Walks the CodeBench directory tree and yields one CBRecord per
(student, exercise) pair that has a codemirror log.

Expected directory layout:
  {root}/{semester}/{class_id}/
    assessments/{assessment_id}.data
    users/{student_id}/
      codemirror/{assessment_id}_{exercise_id}.log
      executions/{assessment_id}_{exercise_id}.log   (may not exist)
      user.data
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from src.data.codebench.assessment import Assessment, load_assessment
from src.data.codebench.student import StudentProfile, load_student
from src.data.codebench.execution import ExecutionLog, load_execution_log
from src.data.codebench.problems import ProblemDescription


@dataclass
class CBRecord:
    semester: str
    class_id: str
    student_id: str
    assessment_id: str
    exercise_id: str
    log_path: Path
    codemirror_log: str = field(default="", repr=False)
    problem: Optional[ProblemDescription] = field(default=None, repr=False)
    # lazily-loaded companions (None if file is absent)
    _profile: Optional[StudentProfile] = field(default=None, repr=False)
    _assessment: Optional[Assessment] = field(default=None, repr=False)
    _execution_log: Optional[ExecutionLog] = field(default=None, repr=False)
    _execution_log_loaded: bool = field(default=False, repr=False)

    @property
    def profile(self) -> Optional[StudentProfile]:
        if self._profile is None:
            user_data = self.log_path.parent.parent / "user.data"
            if user_data.exists():
                self._profile = load_student(user_data)
        return self._profile

    @property
    def assessment(self) -> Optional[Assessment]:
        if self._assessment is None:
            data_path = (
                self.log_path.parents[3]  # class_id dir
                / "assessments"
                / f"{self.assessment_id}.data"
            )
            if data_path.exists():
                self._assessment = load_assessment(data_path)
        return self._assessment

    @property
    def execution_log(self) -> Optional[ExecutionLog]:
        if not self._execution_log_loaded:
            self._execution_log_loaded = True
            exec_path = (
                self.log_path.parent.parent  # student_id dir
                / "executions"
                / f"{self.assessment_id}_{self.exercise_id}.log"
            )
            if exec_path.exists():
                self._execution_log = load_execution_log(exec_path)
        return self._execution_log


class CodeBenchDataset:
    """
    Iterate over all codemirror logs in a CodeBench root directory.

    Parameters
    ----------
    root : str | Path
        Path to the CodeBench root (contains semester subdirectories).
    semesters : list[str] | None
        If given, only include these semesters (e.g. ["2023-1"]).
        If None, include all discovered semesters.

    Iteration walks the directory tree only — log files are not read here.
    Callers (e.g. parallel workers) read ``record.log_path`` themselves;
    empty/no-change logs are filtered downstream when ``parse_log`` returns
    no actions.

    Usage
    -----
    for record in CodeBenchDataset(root="/data/codebench", semesters=["2023-1"]):
        text = record.log_path.read_text(encoding="utf-8", errors="replace")
        actions = parse_log(text)
    """

    def __init__(
        self,
        root: str | Path,
        semesters: Optional[list[str]] = None,
        descriptions: Optional[dict[int, "ProblemDescription"]] = None,
        filter_has_description: bool = False,
    ):
        self.root = Path(root)
        self.semesters = semesters
        self.descriptions = descriptions or {}
        self.filter_has_description = filter_has_description

    def __iter__(self) -> Iterator[CBRecord]:
        for sem_dir in sorted(self.root.iterdir()):
            if not sem_dir.is_dir():
                continue
            if self.semesters is not None and sem_dir.name not in self.semesters:
                continue

            for class_dir in sorted(sem_dir.iterdir()):
                if not class_dir.is_dir():
                    continue
                users_dir = class_dir / "users"
                if not users_dir.is_dir():
                    continue

                for student_dir in sorted(users_dir.iterdir()):
                    if not student_dir.is_dir():
                        continue
                    codemirror_dir = student_dir / "codemirror"
                    if not codemirror_dir.is_dir():
                        continue

                    for log_file in sorted(codemirror_dir.glob("*.log")):
                        stem = log_file.stem  # e.g. "5018_6580"
                        parts = stem.split("_", 1)
                        if len(parts) != 2:
                            continue
                        assessment_id, exercise_id = parts

                        problem = self.descriptions.get(int(exercise_id)) if exercise_id.isdigit() else None
                        if self.filter_has_description and problem is None:
                            continue

                        yield CBRecord(
                            semester=sem_dir.name,
                            class_id=class_dir.name,
                            student_id=student_dir.name,
                            assessment_id=assessment_id,
                            exercise_id=exercise_id,
                            log_path=log_file,
                            problem=problem,
                        )
