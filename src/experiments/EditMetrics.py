"""Edit quality metrics (paper §4.2, Table 2).

For each inference step where both the ground-truth action *and* the predicted
action are modification actions (EDIT / ADD / DELETE), compute:

  CodeBLEU  — between δ(c_t, a_t) and δ(c_t, â_t)
  Grade proximity — 1 - |v(δ(c_t, â_t)) - v(δ(c_t, a_t))|
                    where v(c) = passed_tests / total_tests

Steps where the prediction is a non-modification action (or a format failure)
are excluded from both metrics.

Test cases are loaded once per unique assignment and cached on the instance;
see ``_build_tc_cache`` for the scanning strategy.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from codebleu import calc_codebleu

from src.Experiment import Experiment
from src.data.codebench.execution import TestCase, load_execution_log
from src.executor.runner import SubprocessRunner
from src.executor.state import CodeState
from src.utils.files import execution_log_path

EDIT_TOOLS = {"EDIT", "ADD", "DELETE"}

# Replicates CodeBench's input() semantics:
#   1. Prompt argument is suppressed (not echoed to stdout).
#   2. stdin is whitespace-tokenised; each input() call returns one token.
_INPUT_SHIM = (
    "import builtins as _b, sys as _s\n"
    "_tokens = None\n"
    "def _input(*a, **k):\n"
    "    global _tokens\n"
    "    if _tokens is None:\n"
    "        _tokens = _s.stdin.read().split()\n"
    "        _tokens.reverse()\n"
    "    if _tokens:\n"
    "        return _tokens.pop()\n"
    "    raise EOFError('EOF when reading a line')\n"
    "_b.input = _input\n"
)


def _normalize_output(s: str) -> str:
    lines = [ln.rstrip() for ln in s.splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _grade_pass_rate(code: str, test_cases: list[TestCase], runner: SubprocessRunner) -> float:
    """v(c) = fraction of test cases whose normalized stdout matches correct_output."""
    if not test_cases:
        return 0.0
    wrapped = _INPUT_SHIM + code
    n_pass = 0
    for tc in test_cases:
        inputs = tc.input.strip().splitlines() if tc.input else []
        try:
            stdout, _stderr, is_error = runner.run(wrapped, inputs)
        except Exception:
            continue
        if not is_error and _normalize_output(stdout) == _normalize_output(tc.correct_output):
            n_pass += 1
    return n_pass / len(test_cases)


def _codebleu(code_pred: str, code_gt: str) -> float:
    result = calc_codebleu(
        [code_gt], [code_pred], lang="python",
        weights=(0.25, 0.25, 0.25, 0.25),
    )
    return float(result["codebleu"])


def _apply_predicted_edit(
    code_before: str, pred_name, pred_args
) -> tuple[str, bool]:
    """Apply a predicted edit and return ``(resulting_code, is_valid)``.

    ``is_valid`` is False when args are missing/malformed or the operation
    is rejected by CodeState (invalid line-number range, empty buffer, etc.).
    """
    if pred_name is None or pred_args is None or pred_name not in EDIT_TOOLS:
        return code_before, False
    try:
        state = CodeState(code_before)
        if pred_name == "EDIT":
            result = state.apply_edit(pred_args["start"], pred_args["end"], pred_args["content"])
        elif pred_name == "ADD":
            result = state.apply_add(pred_args["start"], pred_args["content"])
        elif pred_name == "DELETE":
            result = state.apply_delete(pred_args["start"], pred_args["end"])
        else:
            return code_before, False
        is_valid = not result.startswith("Invalid ")
        return state.code, is_valid
    except Exception:
        return code_before, False


class EditMetricsExperiment(Experiment):
    """Task config keys:
    - ``predictions`` (str | None): inference JSONL; defaults to save_dir/inference.jsonl
    - ``dataset`` (str | None): test CSV; falls back to config.dataset[0].path
    - ``codebench_root`` (str)
    - ``output_dir`` (str | None): defaults to save_dir/edit_quality
    - ``skip_test_execution`` (bool, default False)
    """

    # ── public entry point ────────────────────────────────────────────────────

    def run(self) -> None:
        task = self.config.task
        preds_path = Path(
            task.get("predictions") or (self.save_dir / "inference.jsonl")
        )
        test_csv = task.get("dataset")
        if not test_csv:
            ds = self.config.get("dataset", [])
            if isinstance(ds, list) and ds:
                test_csv = ds[0].get("path", "")
        codebench_root = Path(task.codebench_root)
        output_dir = Path(task.get("output_dir") or (self.save_dir / "edit_quality"))
        skip_tests = bool(task.get("skip_test_execution", False))

        runner = None if skip_tests else SubprocessRunner(timeout=10.0)

        # Load predictions keyed by (student_id, exercise_id, step_idx).
        preds_by_conv: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
        with open(preds_path) as f:
            for line in f:
                r = json.loads(line)
                key = (r["student_id"], r["exercise_id"])
                step = r.get("step_idx")
                if step is not None:
                    preds_by_conv[key][step] = r
                else:
                    preds_by_conv[key][r["cut_msg_idx"]] = r
        self.logger.info("Loaded predictions for %d conversations", len(preds_by_conv))

        df = pd.read_csv(test_csv)
        self.logger.info("Loaded %d conversations from dataset", len(df))

        # Build per-assignment test-case cache before iterating rows.
        tc_cache = self._build_tc_cache(df, codebench_root, runner is not None)

        detail_rows = []
        n_matched = n_skipped_no_pred = n_skipped_no_modify = n_skipped_format = n_invalid_edits = 0

        for _, row in df.iterrows():
            sid = str(row["student_id"])
            eid = str(row["exercise_id"])
            conv_key = (sid, eid)
            conv_preds = preds_by_conv.get(conv_key, {})
            if not conv_preds:
                continue

            msgs = json.loads(row["messages"])
            state = CodeState("")
            step_idx = 0

            for msg in msgs:
                if msg.get("role") != "assistant":
                    continue
                tool_calls = msg.get("tool_calls", [])
                if not tool_calls:
                    continue

                tc = tool_calls[0]
                gt_name = tc["function"]["name"]
                gt_args_raw = tc["function"]["arguments"]
                gt_args = (
                    json.loads(gt_args_raw)
                    if isinstance(gt_args_raw, str)
                    else gt_args_raw
                )

                code_before = state.code

                # Always advance ground-truth state, regardless of whether we score.
                if gt_name in EDIT_TOOLS:
                    try:
                        if gt_name == "EDIT":
                            state.apply_edit(
                                gt_args["start"], gt_args["end"], gt_args["content"]
                            )
                        elif gt_name == "ADD":
                            state.apply_add(gt_args["start"], gt_args["content"])
                        elif gt_name == "DELETE":
                            state.apply_delete(gt_args["start"], gt_args["end"])
                    except Exception:
                        pass

                code_gt = state.code

                # Only score steps where GT is a modification action and we have a prediction.
                if gt_name in EDIT_TOOLS:
                    pred = conv_preds.get(step_idx)
                    if pred is None:
                        n_skipped_no_pred += 1
                        step_idx += 1
                        continue

                    parsed = pred.get("parsed_tool_call")
                    pred_name = parsed.get("name") if parsed else None

                    # Paper definition: edit quality only on *matched* modification pairs.
                    if pred_name not in EDIT_TOOLS:
                        n_skipped_no_modify += 1 if pred_name is not None else 0
                        n_skipped_format += 1 if pred_name is None else 0
                        step_idx += 1
                        continue

                    pred_args_raw = parsed.get("arguments") if parsed else None
                    pred_args = None
                    if pred_args_raw is not None:
                        if isinstance(pred_args_raw, str):
                            try:
                                pred_args = json.loads(pred_args_raw)
                            except json.JSONDecodeError:
                                pred_args = None
                        else:
                            pred_args = pred_args_raw

                    code_pred, edit_valid = _apply_predicted_edit(code_before, pred_name, pred_args)
                    if not edit_valid:
                        n_invalid_edits += 1

                    cb = _codebleu(code_pred, code_gt)

                    grade_prox = None
                    if runner is not None:
                        assign_key = (
                            str(row["semester"]), str(row["class_id"]),
                            str(row["assessment_id"]), eid,
                        )
                        test_cases = tc_cache.get(assign_key)
                        if test_cases:
                            v_gt = _grade_pass_rate(code_gt, test_cases, runner)
                            v_pred = _grade_pass_rate(code_pred, test_cases, runner)
                            grade_prox = round(1.0 - abs(v_pred - v_gt), 4)

                    detail_rows.append({
                        "student_id": sid,
                        "exercise_id": eid,
                        "step_idx": step_idx,
                        "total_steps": pred.get("total_steps", pred.get("num_assistant_turns")),
                        "gt_action": gt_name,
                        "pred_action": pred_name,
                        "is_valid_edit": edit_valid,
                        "codebleu": round(cb, 4),
                        "grade_proximity": grade_prox,
                    })
                    n_matched += 1

                step_idx += 1

        self.logger.info(
            "Matched modification pairs: %d  |  no-pred skipped: %d  |  "
            "non-modify predicted: %d  |  format failure: %d  |  invalid edits: %d",
            n_matched, n_skipped_no_pred, n_skipped_no_modify, n_skipped_format, n_invalid_edits,
        )

        detail_df = pd.DataFrame(detail_rows)
        output_dir.mkdir(parents=True, exist_ok=True)

        if detail_df.empty:
            self.logger.warning("No matched modification pairs — nothing to report")
            return

        detail_df.to_csv(output_dir / "edit_quality_detail.csv", index=False)

        cb_vals = detail_df["codebleu"]
        gp_vals = detail_df["grade_proximity"].dropna()
        metrics = {
            "n_matched_pairs": n_matched,
            "n_invalid_edits": n_invalid_edits,
            "codebleu_mean": round(float(cb_vals.mean()), 4),
            "codebleu_std": round(float(cb_vals.std()), 4),
            "grade_proximity_mean": round(float(gp_vals.mean()), 4) if len(gp_vals) else None,
            "grade_proximity_std": round(float(gp_vals.std()), 4) if len(gp_vals) else None,
            "grade_proximity_coverage": int(len(gp_vals)),
        }

        with open(output_dir / "edit_quality.json", "w") as f:
            json.dump(metrics, f, indent=2)

        self.logger.info(
            "CodeBLEU: %.4f ± %.4f over %d pairs",
            metrics["codebleu_mean"], metrics["codebleu_std"], n_matched,
        )
        if metrics["grade_proximity_mean"] is not None:
            self.logger.info(
                "Grade proximity: %.4f ± %.4f (n=%d)",
                metrics["grade_proximity_mean"],
                metrics["grade_proximity_std"],
                metrics["grade_proximity_coverage"],
            )
        self.logger.info("Saved results to %s", output_dir)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _build_tc_cache(
        self,
        df: pd.DataFrame,
        codebench_root: Path,
        need_tests: bool,
    ) -> dict[tuple, list[TestCase] | None]:
        """Load test cases once per unique (semester, class_id, assessment_id, exercise_id).

        Scan all students' execution logs for the assignment until one yields a
        non-empty test-case list; test cases are identical across students for a
        given assignment so the first hit wins.
        """
        if not need_tests:
            return {}

        keys = df[["semester", "class_id", "assessment_id", "exercise_id"]].drop_duplicates()
        cache: dict[tuple, list[TestCase] | None] = {}
        n_found = n_missing = 0

        for _, krow in keys.iterrows():
            sem = str(krow["semester"])
            cid = str(krow["class_id"])
            aid = str(krow["assessment_id"])
            eid = str(krow["exercise_id"])
            key = (sem, cid, aid, eid)

            users_dir = codebench_root / sem / cid / "users"
            test_cases = None
            if users_dir.is_dir():
                for student_dir in users_dir.iterdir():
                    log_path = execution_log_path(
                        codebench_root, sem, cid, student_dir.name, aid, eid
                    )
                    if not log_path.exists():
                        continue
                    try:
                        cases = load_execution_log(log_path).all_test_cases()
                        if cases:
                            test_cases = cases
                            break
                    except Exception:
                        continue

            if test_cases:
                n_found += 1
            else:
                n_missing += 1
            cache[key] = test_cases

        self.logger.info(
            "Test-case cache: %d assignments with cases, %d without",
            n_found, n_missing,
        )
        return cache
