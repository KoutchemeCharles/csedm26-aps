"""Student-level train/test split for serialized conversation CSVs."""

from __future__ import annotations

import json
import logging
import random

import pandas as pd

logger = logging.getLogger(__name__)


def count_assistant_turns(messages_json: str) -> int:
    msgs = json.loads(messages_json)
    return sum(1 for m in msgs if m.get("role") == "assistant")


def has_submit(messages_json: str) -> bool:
    msgs = json.loads(messages_json)
    return any(
        tc["function"]["name"] == "SUBMIT"
        for m in msgs
        if m.get("role") == "assistant" and "tool_calls" in m
        for tc in m["tool_calls"]
    )


def split_by_student(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Filter to conversations with a SUBMIT + valid description, then split by student.

    Returns ``(train_df, test_df, stats)``.
    """
    n_loaded = len(df)

    mask_submit = df["messages"].apply(has_submit)
    n_no_submit = int((~mask_submit).sum())

    mask_desc = df["description_en"].notna() & (df["description_en"].str.strip() != "")
    n_no_desc = int((~mask_desc).sum())

    df = df[mask_submit & mask_desc].copy()

    students = sorted(df["student_id"].unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(students)
    n_test = max(1, int(len(students) * test_ratio))
    test_students = set(students[:n_test])
    train_students = set(students[n_test:])

    train_df = df[df["student_id"].isin(train_students)].copy()
    test_df = df[df["student_id"].isin(test_students)].copy()

    stats = {
        "n_loaded": n_loaded,
        "n_no_submit": n_no_submit,
        "n_no_description": n_no_desc,
        "n_after_filter": len(df),
        "n_students_total": len(students),
        "n_students_train": len(train_students),
        "n_students_test": len(test_students),
        "n_train_conversations": len(train_df),
        "n_test_conversations": len(test_df),
        "n_train_assistant_turns": int(train_df["messages"].apply(count_assistant_turns).sum()),
        "n_test_assistant_turns": int(test_df["messages"].apply(count_assistant_turns).sum()),
    }

    return train_df, test_df, stats
