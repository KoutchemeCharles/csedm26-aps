"""Serialize CodeBench keystroke logs into TRL tool-calling CSVs."""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

from src.Experiment import Experiment
from src.data.codebench.dataset import CBRecord, CodeBenchDataset
from src.data.codebench.problems import ProblemDescription, load_descriptions
from src.data.parser.parser import parse_log
from src.data.serialization.conversation import build_conversation
from src.executor import ToolExecutor

_CODE_TOOLS = {"EDIT", "ADD", "DELETE"}


@dataclass
class _Task:
    """Lightweight, picklable descriptor for one (student, exercise) pair.

    The codemirror log text is intentionally not included — workers re-read
    it from disk to keep IPC payloads small.
    """
    semester: str
    class_id: str
    student_id: str
    assessment_id: str
    exercise_id: str
    log_path: str
    problem: Optional[ProblemDescription]


class SerializationExperiment(Experiment):
    """Walk the CodeBench tree, parse keystroke logs, emit TRL CSVs.

    Expected task config keys (read from ``self.config.task``):

    - ``codebench_root`` (str)
    - ``descriptions_csv`` (str)
    - ``semesters`` (list[str])
    - ``output_base`` (str) — legacy output dir (defaults to ``self.save_dir``)
    - ``description_language`` (str, default ``en``)
    - ``filter_has_description`` (bool, default True)
    - ``output_name`` (str | None) — single-file mode; if None, split by year
    """

    def run(self) -> None:
        task = self.config.task

        codebench_root = task.codebench_root
        descriptions_csv = task.descriptions_csv
        semesters = task.get("semesters", ["2023-1", "2023-2", "2024-1"])
        description_language = task.get("description_language", "en")
        filter_has_description = task.get("filter_has_description", True)
        output_name = task.get("output_name", None)
        filter_outliers = task.get("filter_outliers", True)
        outlier_k = float(task.get("outlier_k", 3.0))
        num_workers = int(task.get(
            "num_workers",
            os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1),
        ))
        chunksize = int(task.get("chunksize", 64))

        output_base = Path(task.get("output_base", str(self.save_dir)))
        output_dir = output_base / "datasets" / "codebench"
        output_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info("Loading problem descriptions from %s", descriptions_csv)
        descriptions = load_descriptions(descriptions_csv)
        self.logger.info("  %d problems loaded.", len(descriptions))

        dataset = CodeBenchDataset(
            root=codebench_root,
            semesters=list(semesters),
            descriptions=descriptions,
            filter_has_description=filter_has_description,
        )

        self.logger.info("Collecting records …")
        tasks: list[_Task] = [
            _Task(
                semester=r.semester,
                class_id=r.class_id,
                student_id=r.student_id,
                assessment_id=r.assessment_id,
                exercise_id=r.exercise_id,
                log_path=str(r.log_path),
                problem=r.problem,
            )
            for r in dataset
        ]
        total = len(tasks)
        self.logger.info("  %d records to process (workers=%d, chunksize=%d).",
                         total, num_workers, chunksize)

        rows: list[dict] = []
        n_no_submit = 0
        n_no_description = 0
        n_parse_failed = 0
        n_build_failed = 0
        n_no_actions = 0

        worker = partial(_process_task, description_language=description_language)
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for result in tqdm(
                pool.map(worker, tasks, chunksize=chunksize),
                desc="Processing",
                total=total,
                mininterval=5,
                smoothing=0.05,
                dynamic_ncols=True,
            ):
                status = result["status"]
                if status == "ok":
                    rows.append(result["row"])
                elif status == "no_submit":
                    n_no_submit += 1
                elif status == "no_description":
                    n_no_description += 1
                elif status == "no_actions":
                    n_no_actions += 1
                elif status == "parse_failed":
                    n_parse_failed += 1
                    tqdm.write(f"  WARN parse_log failed for {result['log_path']}: {result['error']}")
                elif status == "build_failed":
                    n_build_failed += 1
                    tqdm.write(f"  WARN build_conversation failed for {result['log_path']}: {result['error']}")

        self.logger.info("Filtered %d sequences with no SUBMIT call.", n_no_submit)
        self.logger.info("Filtered %d sequences with no valid description.", n_no_description)
        self.logger.info("Skipped %d empty/no-action sequences.", n_no_actions)
        if n_parse_failed:
            self.logger.info("Skipped %d sequences (parse failure).", n_parse_failed)
        if n_build_failed:
            self.logger.info("Skipped %d sequences (build failure).", n_build_failed)
        self.logger.info("Kept %d sequences total.", len(rows))

        if output_name:
            buckets = [(output_name, rows, output_dir / f"{output_name}.csv")]
        else:
            rows_2023 = [r for r in rows if not r["semester"].startswith("2024")]
            rows_2024 = [r for r in rows if r["semester"].startswith("2024")]
            buckets = [
                ("2023", rows_2023, output_dir / "2023.csv"),
                ("2024", rows_2024, output_dir / "2024.csv"),
            ]

        for label, bucket_rows, out_path in buckets:
            if bucket_rows:
                df = pd.DataFrame(bucket_rows)
                if filter_outliers and len(df) >= 2:
                    median = df["num_actions"].median()
                    mad = (df["num_actions"] - median).abs().median()
                    threshold = median + outlier_k * mad
                    mask = df["num_actions"] <= threshold
                    n_removed = int((~mask).sum())
                    if n_removed:
                        df = df[mask].copy()
                    self.logger.info(
                        "[%s] Outlier filter (MAD, k=%.1f): median=%d, MAD=%.1f, "
                        "threshold=%.1f → removed %d rows, kept %d.",
                        label, outlier_k, int(median), mad, threshold,
                        n_removed, len(df),
                    )
                df.to_csv(out_path, index=False)
                self.logger.info("Wrote %d rows → %s", len(df), out_path)
            else:
                self.logger.info("No rows for %s, skipping.", label)


def _validate_replay(messages: list[dict]) -> tuple[bool, str]:
    """Replay EDIT/ADD/DELETE through ToolExecutor; require args to be in
    range (no ``Invalid ...`` returns) and the executor's snippet to match
    the recorded tool message content. EXECUTE/SUBMIT are not replayed —
    they don't mutate code state and need backends.

    Returns ``(ok, error_msg)``. On the first failure, ``ok`` is False and
    ``error_msg`` describes the offending turn.
    """
    ex = ToolExecutor(initial_code="")
    turn = 0
    i = 0
    while i + 1 < len(messages):
        a, t = messages[i], messages[i + 1]
        if a.get("role") != "assistant" or "tool_calls" not in a:
            i += 1
            continue
        tc = a["tool_calls"][0]["function"]
        name = tc["name"]
        raw_args = tc["arguments"]
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if name in _CODE_TOOLS:
            actual = ex.execute_tool(name, args)
            if actual.startswith("Invalid "):
                return False, f"turn {turn} {name}({args}): {actual}"
            if actual != t.get("content"):
                return False, (
                    f"turn {turn} {name}({args}): replay snippet differs "
                    f"from recorded tool content"
                )
        i += 2
        turn += 1
    return True, ""


_PASS_KEYWORDS = ("congratulations", "parabéns", "parabens")
_FAIL_KEYWORDS = (
    "did not produce the correct output",   # English grader response
    "não imprimiu a saída correta",         # Portuguese equivalent
)


def _resolve_grade(actions: list, execution_log) -> float | None:
    """Resolve final grade as numeric (0-100) or None.

    Resolution chain:
      1. ``executions/`` log's ``-- GRADE:`` field on the last SUBMITION block.
      2. SUBMIT raw_result keyword match: pass markers → 100.0, the generic
         wrong-output failure markers → 0.0. CodeBench's user-facing response
         is binary (100 vs <100, no percentage), so this is the best signal
         when the grader bailed before writing GRADE — which it does for ~5%
         of submissions per semester.
      3. ``\\d+%`` regex on raw_result (rare; partial-credit responses).
    """
    if execution_log is not None:
        grade_str = None
        try:
            grade_str = execution_log.final_grade()
        except Exception:
            pass
        if grade_str is not None:
            low = grade_str.lower()
            if any(k in low for k in _PASS_KEYWORDS):
                return 100.0
            m = re.search(r"(\d+)", grade_str)
            if m:
                return float(m.group(1))

    for tc in reversed(actions):
        if tc.kind != "SUBMIT" or not tc.raw_result:
            continue
        low = tc.raw_result.lower()
        if any(k in low for k in _PASS_KEYWORDS):
            return 100.0
        if any(k in low for k in _FAIL_KEYWORDS):
            return 0.0
        m = re.search(r"(\d+)\s*%", tc.raw_result)
        if m:
            return float(m.group(1))
    return None


def _process_task(task: _Task, description_language: str) -> dict:
    """Worker: read log, parse, build conversation, return row or filter reason.

    Runs in a child process — keep imports / state local to top-level module
    imports (already done) so it's picklable.
    """
    log_path = Path(task.log_path)
    record = CBRecord(
        semester=task.semester,
        class_id=task.class_id,
        student_id=task.student_id,
        assessment_id=task.assessment_id,
        exercise_id=task.exercise_id,
        codemirror_log=log_path.read_text(encoding="utf-8", errors="replace"),
        log_path=log_path,
        problem=task.problem,
    )

    try:
        actions = parse_log(record.codemirror_log)
    except Exception as exc:
        return {"status": "parse_failed", "log_path": str(log_path), "error": str(exc)}

    if not actions:
        return {"status": "no_actions"}

    try:
        conv = build_conversation(
            actions=actions,
            profile=record.profile,
            exercise_id=record.exercise_id,
            assessment_title=record.assessment.title if record.assessment else None,
            execution_log=record.execution_log,
            problem=record.problem,
            description_language=description_language,
        )
    except Exception as exc:
        return {"status": "build_failed", "log_path": str(log_path), "error": str(exc)}

    has_submit = any(
        tc["function"]["name"] == "SUBMIT"
        for m in conv["messages"]
        if m["role"] == "assistant" and "tool_calls" in m
        for tc in m["tool_calls"]
    )
    if not has_submit:
        return {"status": "no_submit"}

    has_description = bool(
        record.problem and record.problem.description_en
        and record.problem.description_en.strip()
    )
    if not has_description:
        return {"status": "no_description"}

    ok, err = _validate_replay(conv["messages"])
    if not ok:
        raise ValueError(f"invalid replay for {log_path}: {err}")

    final_grade = _resolve_grade(actions, record.execution_log)

    row = {
        "student_id": record.student_id,
        "exercise_id": record.exercise_id,
        "semester": record.semester,
        "class_id": record.class_id,
        "assessment_id": record.assessment_id,
        "topic": record.problem.topic if record.problem else None,
        "context": record.problem.context if record.problem else None,
        "description_en": record.problem.description_en if record.problem else None,
        "description_pt": record.problem.description_pt if record.problem else None,
        "num_actions": len(actions),
        "final_grade": final_grade,
        "messages": json.dumps(conv["messages"], ensure_ascii=False),
        "tools": json.dumps(conv["tools"], ensure_ascii=False),
    }
    return {"status": "ok", "row": row}
