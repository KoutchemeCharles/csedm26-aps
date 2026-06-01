"""Split a serialized CSV into train/test sets by student ID."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.Experiment import Experiment
from src.data.splitter import split_by_student


class SplitExperiment(Experiment):
    """Filter + student-level split of a serialized conversation CSV.

    Task config keys:
    - ``input`` (str): path to serialized CSV
    - ``output_dir`` (str | None): defaults to ``save_dir/splits``
    - ``test_ratio`` (float, default 0.2)
    """

    def run(self) -> None:
        task = self.config.task
        input_path = task.input
        test_ratio = task.get("test_ratio", 0.2)
        output_dir = Path(task.get("output_dir") or (self.save_dir / "splits"))

        df = pd.read_csv(input_path)
        self.logger.info("Loaded %d conversations from %s", len(df), input_path)

        train_df, test_df, stats = split_by_student(
            df, test_ratio=test_ratio, seed=self.seed
        )

        self.logger.info(
            "Removed %d with no SUBMIT, %d with no description. %d remain.",
            stats["n_no_submit"], stats["n_no_description"], stats["n_after_filter"],
        )
        self.logger.info(
            "Train: %d students, %d conversations, %d assistant turns",
            stats["n_students_train"], stats["n_train_conversations"],
            stats["n_train_assistant_turns"],
        )
        self.logger.info(
            "Test:  %d students, %d conversations, %d assistant turns",
            stats["n_students_test"], stats["n_test_conversations"],
            stats["n_test_assistant_turns"],
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(output_dir / "train.csv", index=False)
        test_df.to_csv(output_dir / "test.csv", index=False)
        self.logger.info("Saved splits to %s", output_dir)
