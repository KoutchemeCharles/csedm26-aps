from __future__ import annotations

"""
Convert a parsed ToolCall trajectory into the HuggingFace TRL tool-calling
conversational format.

Output structure (one dict per student×exercise):
  {
    "messages": [
      {"role": "system", "content": "<persona>"},
      {"role": "user",   "content": "<exercise specification>"},
      # for each action:
      {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "EDIT", "arguments": "..."}}]},
      {"role": "tool",      "name": "EDIT", "content": "<diff>"},
      ...
    ],
    "tools": TOOL_SCHEMAS
  }

Reference: https://huggingface.co/docs/trl/dataset_formats#tool-calling
"""

import difflib
import json
from typing import Any, Optional

from src.data.parser.parser import ToolCall, compute_snippet
from src.data.codebench.student import StudentProfile
from src.data.codebench.execution import ExecutionLog
from src.data.codebench.problems import ProblemDescription
from src.data.serialization.prompts import build_system_prompt, build_user_prompt
from src.data.serialization.tools import TOOL_SCHEMAS


# ── tool call parameter extraction ───────────────────────────────────────────

def _extract_edit_params(tc: ToolCall) -> dict[str, Any]:
    """
    Derive the tool call arguments for EDIT / ADD / DELETE from the
    code_before / code_after snapshots stored in the ToolCall.
    """
    if tc.code_before is None or tc.code_after is None:
        return {}

    b_lines = tc.code_before.splitlines()
    a_lines = tc.code_after.splitlines()
    matcher = difflib.SequenceMatcher(None, b_lines, a_lines, autojunk=False)
    ops = matcher.get_opcodes()

    changed = [(tag, i1, i2, j1, j2) for tag, i1, i2, j1, j2 in ops if tag != "equal"]
    if not changed:
        return {}

    if tc.kind == "ADD":
        for tag, i1, i2, j1, j2 in changed:
            if tag == "insert":
                return {
                    "start": i1 + 1,
                    "content": "\n".join(a_lines[j1:j2]),
                }
        first = changed[0]
        return {
            "start": first[1] + 1,
            "content": "\n".join(a_lines[first[3]:first[4]]),
        }

    if tc.kind == "DELETE":
        for tag, i1, i2, j1, j2 in changed:
            if tag == "delete":
                return {"start": i1 + 1, "end": i2}
        first = changed[0]
        return {"start": first[1] + 1, "end": first[2]}

    # EDIT
    first = changed[0]
    last  = changed[-1]
    line_start = first[1] + 1
    line_end   = last[2]
    new_content = "\n".join(a_lines[first[3]:last[4]])
    return {
        "start":   line_start,
        "end":     line_end,
        "content": new_content,
    }


# ── natural-language preamble for each tool call ─────────────────────────────

def _build_assistant_content(kind: str, params: dict) -> str:
    """Return a short natural-language sentence describing what the tool call does."""
    if kind == "EDIT":
        if "start" in params and "end" in params:
            s, e = params["start"], params["end"]
            return f"Let me edit line {s}." if s == e else f"Let me edit lines {s} to {e}."
        return "Let me make some edits."

    if kind == "ADD":
        s = params.get("start")
        content = params.get("content", "")
        n = len([ln for ln in content.split("\n") if ln]) if content else 0
        if s is not None and n > 0:
            line_word = "line" if n == 1 else "lines"
            return f"Let me add {n} {line_word} at line {s}."
        if s is not None:
            return f"Let me add some lines at line {s}."
        return "Let me add some lines."

    if kind == "DELETE":
        if "start" in params and "end" in params:
            s, e = params["start"], params["end"]
            return f"Let me delete line {s}." if s == e else f"Let me delete lines {s} to {e}."
        return "Let me remove some lines."

    if kind == "EXECUTE":
        inputs = params.get("inputs", [])
        if inputs:
            joined = ", ".join(str(v) for v in inputs)
            return f"Let me test my program with input(s): {joined}."
        return "Let me run my program."

    if kind == "SUBMIT":
        return "Okay, let's submit and see how it goes."

    if kind == "GIVE_UP":
        return "I'm not sure how to solve this. I'll stop here."

    return ""


# ── single ToolCall → (assistant message, tool result message) ───────────────

def toolcall_to_messages(tc: ToolCall, first_test_inputs: list[str] | None = None) -> list[dict[str, Any]]:
    """
    Convert one ToolCall into the two TRL messages:
      1. assistant message with tool_calls list
      2. tool message with the result

    first_test_inputs : fallback inputs from the first test case (for EXECUTE).
    """
    if tc.kind in ("EDIT", "ADD", "DELETE"):
        params = _extract_edit_params(tc)
        if tc.code_before is not None and tc.code_after is not None:
            result = compute_snippet(tc.code_before, tc.code_after)
        else:
            result = ""
    elif tc.kind == "EXECUTE":
        # Determine inputs: from parsed stdout echo, else first test case
        inputs = tc.inputs or first_test_inputs or []
        params = {"inputs": inputs} if inputs else {}
        if tc.is_error:
            result = f"[ERROR]\n{(tc.stderr or '').strip()}"
        elif tc.stdout is not None:
            result = tc.stdout.strip() or "(no output)"
        else:
            result = "(no output)"
    elif tc.kind == "SUBMIT":
        params = {}
        result = (tc.raw_result or "").strip()
    else:
        raise ValueError(f"Unknown tool call kind: {tc.kind!r}")

    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": _build_assistant_content(tc.kind, params),
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": tc.kind,
                    "arguments": json.dumps(params, ensure_ascii=False),
                },
            }
        ],
    }
    tool_msg: dict[str, Any] = {
        "role": "tool",
        "name": tc.kind,
        "content": result,
    }
    return [assistant_msg, tool_msg]


# ── top-level builder ─────────────────────────────────────────────────────────

def build_conversation(
    actions: list[ToolCall],
    profile: Optional[StudentProfile] = None,
    exercise_id: str = "",
    assessment_title: Optional[str] = None,
    execution_log: Optional[ExecutionLog] = None,
    problem: Optional[ProblemDescription] = None,
    description_language: str = "en",
) -> dict[str, Any]:
    """
    Build a full TRL tool-calling conversation dict.

    Parameters
    ----------
    actions : list[ToolCall]
        Parsed trajectory from parse_log().
    profile : StudentProfile | None
        Student demographics for the system prompt persona.
    exercise_id : str
        CodeBench exercise ID.
    assessment_title : str | None
        Title of the assignment.
    execution_log : ExecutionLog | None
        Parsed executions log for test cases.
    problem : ProblemDescription | None
        Problem description from the CSV.
    description_language : str
        "en" or "pt" — which description field to use as primary content.
    """
    description = None
    topic = None
    if problem is not None:
        description = problem.description_en if description_language == "en" else problem.description_pt
        topic = problem.topic or None

    system_content = build_system_prompt(profile)
    user_content = build_user_prompt(
        exercise_id=exercise_id,
        assessment_title=assessment_title,
        execution_log=execution_log,
        description=description,
        topic=topic,
    )

    # Extract first test case inputs as fallback for EXECUTE calls
    first_test_inputs: list[str] | None = None
    if execution_log is not None:
        test_cases = execution_log.all_test_cases()
        if test_cases and test_cases[0].input:
            first_test_inputs = test_cases[0].input.strip().splitlines()

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_content},
        {"role": "user",   "content": user_content},
    ]
    for tc in actions:
        messages.extend(toolcall_to_messages(tc, first_test_inputs=first_test_inputs))

    # Append GIVE_UP if the student did not finish with a successful submission
    completed = (
        actions
        and actions[-1].kind == "SUBMIT"
        and actions[-1].raw_result
        and "congratulations" in actions[-1].raw_result.lower()
    )
    if not completed:
        messages.append({
            "role": "assistant",
            "content": _build_assistant_content("GIVE_UP", {}),
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "GIVE_UP",
                    "arguments": "{}",
                },
            }],
        })
        messages.append({
            "role": "tool",
            "name": "GIVE_UP",
            "content": "Session ended.",
        })

    return {"messages": messages, "tools": TOOL_SCHEMAS}
