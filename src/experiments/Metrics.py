"""Action-type prediction metrics (paper §4.2, Table 1).

Reports weighted F1 across action types, accuracy, parse-failure rate, and
per-class F1 for {EDIT, ADD, DELETE, EXECUTE, SUBMIT}.

FORMAT_FAILURE (parse failures) count as wrong predictions but are excluded
from the label set used for per-class and weighted F1 computation — FORMAT_FAILURE
can never be a ground-truth class, so including it would artificially deflate
weighted F1.
"""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from src.Experiment import Experiment


class MetricsExperiment(Experiment):
    """Task config keys:
    - ``input`` (str | None): inference JSONL; defaults to ``save_dir/inference.jsonl``
    - ``output_dir`` (str | None): defaults to ``save_dir/metrics``
    - ``exclude_actions`` (list[str], default ``["GIVE_UP"]``)
    """

    def run(self) -> None:
        task = self.config.task
        input_path = Path(task.get("input") or (self.save_dir / "inference.jsonl"))
        output_dir = Path(task.get("output_dir") or (self.save_dir / "metrics"))
        exclude = set(list(task.get("exclude_actions", ["GIVE_UP"])) or [])

        records = []
        with open(input_path) as f:
            for line in f:
                records.append(json.loads(line))
        self.logger.info("Loaded %d predictions", len(records))

        records = [r for r in records if r["ground_truth_tool"] not in exclude]
        self.logger.info("After excluding %s: %d records", exclude, len(records))

        y_true, y_pred, n_format_fail = [], [], 0
        for r in records:
            gt = r["ground_truth_tool"]
            parsed = r.get("parsed_tool_call")
            if parsed is None:
                n_format_fail += 1
                pred = "FORMAT_FAILURE"
            else:
                pred = parsed.get("name", "FORMAT_FAILURE")
            y_true.append(gt)
            y_pred.append(pred)

        # Label set excludes FORMAT_FAILURE (only appears as wrong prediction,
        # never as ground truth — including it deflates weighted F1).
        labels = sorted(set(y_true) | (set(y_pred) - {"FORMAT_FAILURE"}))

        parse_fail_rate = n_format_fail / len(records) if records else 0.0
        accuracy = accuracy_score(y_true, y_pred)
        weighted_f1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

        per_class = {
            label: round(float(f1), 4)
            for label, f1 in zip(labels, per_class_f1)
        }

        self.logger.info(
            "weighted F1: %.4f  accuracy: %.4f  parse_fail: %d/%d (%.2f%%)",
            weighted_f1, accuracy, n_format_fail, len(records), parse_fail_rate * 100,
        )
        for lbl, f1 in sorted(per_class.items()):
            self.logger.info("  %-10s F1: %.4f", lbl, f1)

        metrics = {
            "n_records": len(records),
            "weighted_f1": round(float(weighted_f1), 4),
            "accuracy": round(float(accuracy), 4),
            "parse_fail_rate": round(parse_fail_rate, 4),
            "per_class": per_class,
        }

        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        self.logger.info("Saved metrics to %s", output_dir)
