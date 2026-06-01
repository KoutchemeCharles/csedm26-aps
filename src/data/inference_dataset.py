"""Sample builders for inference / evaluation.

Takes a serialized conversation CSV (from SerializationExperiment) and produces
a flat list of (prefix, ground_truth) samples ready for vLLM batch inference.
Supports three sampling modes:

- ``random``: one random assistant turn per sampled conversation
- ``all``: every assistant turn across all conversations
- ``bin``: bin-based sampling (Worden et al. 2026) — divide each trajectory into
  bins of ``bin_size`` steps, skip the first bin (cold-start), and within each
  remaining bin take at most one edit-type and one non-edit-type step.
"""

from __future__ import annotations

import json
import logging
import random

import pandas as pd

logger = logging.getLogger(__name__)

EDIT_TOOL_NAMES = {"EDIT", "ADD", "DELETE"}


def find_assistant_indices(messages: list[dict]) -> list[int]:
    """Return indices of all assistant messages (tool-call turns)."""
    return [i for i, m in enumerate(messages) if m["role"] == "assistant"]


def truncate_at_assistant(
    messages: list[dict], assistant_idx: int
) -> tuple[list[dict], dict]:
    """Split messages into the prefix (up to but not including the assistant turn)
    and the ground-truth assistant message."""
    return messages[:assistant_idx], messages[assistant_idx]


def build_samples(
    df: pd.DataFrame,
    n: int,
    seed: int = 42,
    mode: str = "random",
    bin_size: int = 5,
) -> list[dict]:
    """Build inference samples from the serialized dataset."""
    rng = random.Random(seed)

    valid_indices = []
    for idx, row in df.iterrows():
        msgs = json.loads(row["messages"])
        asst_idxs = find_assistant_indices(msgs)
        if asst_idxs:
            valid_indices.append((idx, msgs, asst_idxs))

    if mode == "all":
        samples = []
        for row_idx, msgs, asst_idxs in valid_indices:
            row = df.loc[row_idx]
            for step_idx, cut_msg_idx in enumerate(asst_idxs):
                prefix, gt = truncate_at_assistant(msgs, cut_msg_idx)
                samples.append(
                    {
                        "row_idx": int(row_idx),
                        "student_id": str(row["student_id"]),
                        "exercise_id": str(row["exercise_id"]),
                        "cut_msg_idx": cut_msg_idx,
                        "step_idx": step_idx,
                        "total_steps": len(asst_idxs),
                        "num_assistant_turns": len(asst_idxs),
                        "prefix": prefix,
                        "ground_truth": gt,
                    }
                )
        return samples

    if mode == "bin":
        samples = []
        for row_idx, msgs, asst_idxs in valid_indices:
            row = df.loc[row_idx]
            n_steps = len(asst_idxs)
            gt_tools = []
            for cut_msg_idx in asst_idxs:
                gt = msgs[cut_msg_idx]
                gt_name = (
                    gt.get("tool_calls", [{}])[0].get("function", {}).get("name", "")
                )
                gt_tools.append(gt_name)

            for bin_start in range(bin_size, n_steps, bin_size):
                bin_end = min(bin_start + bin_size, n_steps)
                selected_edit = None
                selected_non_edit = None

                for step_idx in range(bin_start, bin_end):
                    gt_name = gt_tools[step_idx]
                    if gt_name in EDIT_TOOL_NAMES and selected_edit is None:
                        selected_edit = step_idx
                    elif gt_name not in EDIT_TOOL_NAMES and selected_non_edit is None:
                        selected_non_edit = step_idx

                    if selected_edit is not None and selected_non_edit is not None:
                        break

                chosen = []
                if selected_edit is not None and selected_non_edit is not None:
                    chosen = [selected_edit, selected_non_edit]
                elif selected_edit is not None:
                    chosen = [selected_edit]
                elif selected_non_edit is not None:
                    chosen = [selected_non_edit]

                for step_idx in chosen:
                    cut_msg_idx = asst_idxs[step_idx]
                    prefix, gt = truncate_at_assistant(msgs, cut_msg_idx)
                    samples.append(
                        {
                            "row_idx": int(row_idx),
                            "student_id": str(row["student_id"]),
                            "exercise_id": str(row["exercise_id"]),
                            "cut_msg_idx": cut_msg_idx,
                            "step_idx": step_idx,
                            "total_steps": n_steps,
                            "num_assistant_turns": n_steps,
                            "prefix": prefix,
                            "ground_truth": gt,
                        }
                    )
        return samples

    # mode == "random"
    if n > len(valid_indices):
        logger.warning(
            "Requested %d samples but only %d valid conversations; using all.",
            n, len(valid_indices),
        )
        n = len(valid_indices)

    chosen = rng.sample(valid_indices, n)

    samples = []
    for row_idx, msgs, asst_idxs in chosen:
        cut_msg_idx = rng.choice(asst_idxs)
        prefix, gt = truncate_at_assistant(msgs, cut_msg_idx)
        row = df.loc[row_idx]
        samples.append(
            {
                "row_idx": int(row_idx),
                "student_id": str(row["student_id"]),
                "exercise_id": str(row["exercise_id"]),
                "cut_msg_idx": cut_msg_idx,
                "num_assistant_turns": len(asst_idxs),
                "prefix": prefix,
                "ground_truth": gt,
            }
        )

    return samples
