"""ToolExecutor: dispatches tool calls to the appropriate handler."""

from __future__ import annotations

import json
from typing import Any, Optional, Protocol, runtime_checkable

from src.executor.state import CodeState


# ── backend protocols (for inference) ───────────────────────────────────────


@runtime_checkable
class ExecuteBackend(Protocol):
    """Interface for running student code."""

    def run(
        self, code: str, inputs: list[str], timeout: float = 10.0
    ) -> tuple[str, str, bool]:
        """Return ``(stdout, stderr, is_error)``."""
        ...


@runtime_checkable
class SubmitBackend(Protocol):
    """Interface for grading student code."""

    def grade(self, code: str) -> str:
        """Return grader feedback string."""
        ...


# ── message formatting helper ──────────────────────────────────────────────


def format_tool_messages(
    name: str,
    arguments: dict[str, Any],
    result: str,
    tool_call_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build an (assistant, tool) message pair.

    When *tool_call_id* is provided the messages include the ``id`` /
    ``tool_call_id`` fields required by vLLM's OpenAI-compatible API.
    Without it the messages match the TRL training format.
    """
    tc: dict[str, Any] = {
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }
    if tool_call_id is not None:
        tc["id"] = tool_call_id

    assistant_msg: dict[str, Any] = {"role": "assistant", "tool_calls": [tc]}

    tool_msg: dict[str, Any] = {"role": "tool", "name": name, "content": result}
    if tool_call_id is not None:
        tool_msg["tool_call_id"] = tool_call_id

    return assistant_msg, tool_msg


# ── main executor ──────────────────────────────────────────────────────────


class ToolExecutor:
    """Execute tool calls against a mutable :class:`CodeState`.

    For code-modification tools (EDIT / ADD / DELETE) the executor updates the
    internal code buffer and returns a result string (diff or full program)
    identical to what the serialisation pipeline produces.

    For EXECUTE and SUBMIT an optional backend must be supplied (used during
    inference).  During validation these tools can be skipped since they do not
    alter code state.
    """

    def __init__(
        self,
        initial_code: str = "",
        execute_backend: Optional[ExecuteBackend] = None,
        submit_backend: Optional[SubmitBackend] = None,
    ):
        self.state = CodeState(initial_code)
        self._execute_backend = execute_backend
        self._submit_backend = submit_backend
        self._dispatch = {
            "EDIT": self._handle_edit,
            "ADD": self._handle_add,
            "DELETE": self._handle_delete,
            "EXECUTE": self._handle_execute,
            "SUBMIT": self._handle_submit,
            "GIVE_UP": self._handle_give_up,
        }

    # ── public API ──────────────────────────────────────────────────────────

    @property
    def current_code(self) -> str:
        """Current code tracked by the executor."""
        return self.state.code

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Dispatch *name* with *arguments* and return the result string.

        Raises ``ValueError`` for unknown tool names or missing required args.
        """
        handler = self._dispatch.get(name)
        if handler is None:
            raise ValueError(f"Unknown tool: {name!r}")
        return handler(arguments)

    # ── handlers ────────────────────────────────────────────────────────────

    def _handle_edit(self, arguments: dict[str, Any]) -> str:
        return self.state.apply_edit(
            start=arguments["start"],
            end=arguments["end"],
            content=arguments["content"],
        )

    def _handle_add(self, arguments: dict[str, Any]) -> str:
        return self.state.apply_add(
            start=arguments["start"],
            content=arguments["content"],
        )

    def _handle_delete(self, arguments: dict[str, Any]) -> str:
        return self.state.apply_delete(
            start=arguments["start"],
            end=arguments["end"],
        )

    def _handle_execute(self, arguments: dict[str, Any]) -> str:
        if self._execute_backend is None:
            raise RuntimeError(
                "No execute backend configured — cannot run EXECUTE during validation"
            )
        inputs = arguments.get("inputs", [])
        stdout, stderr, is_error = self._execute_backend.run(self.state.code, inputs)
        if is_error:
            return f"[ERROR]\n{stderr.strip()}"
        return stdout.strip() or "(no output)"

    def _handle_submit(self, arguments: dict[str, Any]) -> str:
        if self._submit_backend is None:
            raise RuntimeError(
                "No submit backend configured — cannot run SUBMIT during validation"
            )
        return self._submit_backend.grade(self.state.code)

    @staticmethod
    def _handle_give_up(arguments: dict[str, Any]) -> str:
        return "Session ended."
