"""Dataset preparation for SFT.

Each CSV row is a complete student trajectory (system→user→[assistant→tool]×N).
We render it with apply_chat_template (including tool schemas) and drop rows that
exceed max_length. No per-turn expansion needed.
"""
from __future__ import annotations
import json
import logging
import random

import pandas as pd
from datasets import Dataset

logger = logging.getLogger(__name__)


def load_csvs(csv_paths) -> pd.DataFrame:
    dfs = [pd.read_csv(p) for p in csv_paths]
    df = pd.concat(dfs, ignore_index=True)
    logger.info("Loaded %d conversations from %d file(s)", len(df), len(csv_paths))
    return df


def split_train_val_by_student(
    df: pd.DataFrame,
    val_ratio: float,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a serialized-conversation DataFrame into train/val by student_id."""
    students = sorted(df["student_id"].unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(students)
    n_val = max(1, int(len(students) * val_ratio))
    val_students = set(students[:n_val])
    train_students = set(students[n_val:])

    train_df = df[df["student_id"].isin(train_students)].copy()
    val_df = df[df["student_id"].isin(val_students)].copy()
    logger.info(
        "Student-level val split: %d students total → train=%d val=%d "
        "(conversations: train=%d val=%d)",
        len(students), len(train_students), len(val_students),
        len(train_df), len(val_df),
    )
    return train_df, val_df


def make_sft_dataset(
    csv_paths=None,
    tokenizer=None,
    max_length: int = 4096,
    df: pd.DataFrame | None = None,
) -> Dataset:
    """Build HuggingFace Dataset from serialized CSV(s) or a pre-loaded DataFrame.

    One training example per conversation row. Rows whose rendered text
    exceeds max_length tokens are dropped.
    """
    if df is None:
        if not csv_paths:
            raise ValueError("Provide either df or csv_paths.")
        df = load_csvs(csv_paths)

    texts = []
    n_dropped = 0

    # Unsloth returns a multimodal processor (e.g. Qwen3VLProcessor) for
    # Qwen3.5; the underlying text tokenizer lives on `.tokenizer`.
    encoder = getattr(tokenizer, "tokenizer", tokenizer)

    for _, row in df.iterrows():
        messages = json.loads(row["messages"])
        for msg in messages:
            # Qwen3 template does string containment checks that fail on None.
            if msg.get("role") == "assistant" and msg.get("content") is None:
                msg["content"] = ""
            # Qwen3.5 template runs `|items` on tool_call arguments and
            # crashes on JSON strings — parse to dict here.
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except (ValueError, TypeError):
                        fn["arguments"] = {}
        tools = json.loads(row["tools"])

        text = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )

        n_tokens = len(encoder.encode(text, add_special_tokens=False))
        if n_tokens > max_length:
            n_dropped += 1
            continue

        texts.append(text)

    logger.info(
        "Dataset: %d examples kept, %d dropped (> %d tokens)",
        len(texts), n_dropped, max_length,
    )
    return Dataset.from_dict({"text": texts})
