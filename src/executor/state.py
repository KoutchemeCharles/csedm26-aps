"""Mutable code buffer that tracks lines and produces snippet results."""

from __future__ import annotations

from typing import Any

from src.data.parser.parser import normalize_code, compute_snippet


class CodeState:
    """Track the evolving state of a student's code as a list of lines.

    Every mutation method returns a *result string* identical to what
    ``toolcall_to_messages`` in ``conversation.py`` would produce — a
    post-edit snippet of the modified region with one line of context.

    Invalid arguments (non-integer indices, out-of-range lines, etc.) do
    not raise: the buffer is left untouched and an informative error
    string is returned so it can be surfaced to the model as the tool
    message content.
    """

    def __init__(self, initial_code: str = ""):
        normalised = normalize_code(initial_code)
        self._lines: list[str] = normalised.splitlines() if normalised else []

    # ── read-only access ────────────────────────────────────────────────────

    @property
    def code(self) -> str:
        """Current code as a single string (no trailing newline)."""
        return "\n".join(self._lines)

    @property
    def lines(self) -> list[str]:
        """Current lines (shallow copy)."""
        return list(self._lines)

    # ── mutations ───────────────────────────────────────────────────────────

    def apply_edit(self, start: Any, end: Any, content: Any) -> str:
        """Replace lines ``[start, end]`` (1-based inclusive) with *content*.

        ``content`` may contain embedded newlines.
        """
        err = self._check_content("EDIT", content)
        if err:
            return err
        err, start_int, end_int = self._check_range("EDIT", start, end)
        if err:
            return err
        before = self.code
        # Use split("\n") not splitlines() — the latter drops trailing empty
        # lines, but a trailing "\n" in content represents a real empty line
        # (produced by "\n".join(lines) in _extract_edit_params).
        # Note: content="" means "one empty line" (''.split("\n") == ['']).
        replacement = content.split("\n")
        self._lines[start_int - 1 : end_int] = replacement
        self._normalize()
        return self._compute_result(before, self.code)

    def apply_add(self, start: Any, content: Any) -> str:
        """Insert *content* before 1-based *start*.

        ``start = 1`` prepends; ``start = len(lines) + 1`` appends.
        ``content`` may contain embedded newlines.
        """
        err = self._check_content("ADD", content)
        if err:
            return err
        start_int = self._coerce_int(start)
        if start_int is None:
            return (
                f"Invalid ADD: 'start' must be an integer, got {type(start).__name__} "
                f"({start!r}). Operation not executed."
            )
        n = len(self._lines)
        # ADD allows insertion at line n+1 (append); valid range: [1, n+1].
        if start_int < 1 or start_int > n + 1:
            return (
                f"Invalid ADD: cannot insert at line {start_int} when program has "
                f"{n} line{'s' if n != 1 else ''} "
                f"(valid range: 1-{n + 1}). Operation not executed."
            )
        before = self.code
        new_lines = content.split("\n")
        self._lines[start_int - 1 : start_int - 1] = new_lines
        self._normalize()
        return self._compute_result(before, self.code)

    def apply_delete(self, start: Any, end: Any) -> str:
        """Remove lines in ``[start, end]`` (1-based inclusive)."""
        err, start_int, end_int = self._check_range("DELETE", start, end)
        if err:
            return err
        before = self.code
        del self._lines[start_int - 1 : end_int]
        self._normalize()
        return self._compute_result(before, self.code)

    # ── validation helpers ──────────────────────────────────────────────────

    @staticmethod
    def _coerce_int(x: Any) -> int | None:
        """Accept ``int`` or whole-valued ``float``; reject everything else."""
        if isinstance(x, bool):
            return None
        if isinstance(x, int):
            return x
        if isinstance(x, float) and x.is_integer():
            return int(x)
        return None

    @staticmethod
    def _check_content(op: str, content: Any) -> str | None:
        if not isinstance(content, str):
            return (
                f"Invalid {op}: 'content' must be a string, got "
                f"{type(content).__name__} ({content!r}). Operation not executed."
            )
        return None

    def _check_range(
        self, op: str, start: Any, end: Any
    ) -> tuple[str | None, int | None, int | None]:
        """Validate a ``[start, end]`` range against the current buffer.

        Used by EDIT and DELETE — both require an existing, non-empty range.
        Returns ``(err, start_int, end_int)``: on success ``err`` is None and
        the coerced integer values are returned; on failure ``err`` is the
        message and the int values are None.
        """
        start_int = self._coerce_int(start)
        end_int = self._coerce_int(end)
        if start_int is None or end_int is None:
            bad = []
            if start_int is None:
                bad.append(f"start={start!r}")
            if end_int is None:
                bad.append(f"end={end!r}")
            return (
                f"Invalid {op}: 'start' and 'end' must be integers, got "
                f"{', '.join(bad)}. Operation not executed."
            ), None, None
        n = len(self._lines)
        if n == 0:
            return (
                f"Invalid {op}: cannot {op.lower()} lines {start_int}-{end_int} "
                f"when the program is empty. Operation not executed."
            ), None, None
        if end_int < start_int:
            return (
                f"Invalid {op}: 'end' line {end_int} is before 'start' line "
                f"{start_int}. Operation not executed."
            ), None, None
        if start_int < 1 or start_int > n:
            return (
                f"Invalid {op}: 'start' line {start_int} out of range — program "
                f"has {n} line{'s' if n != 1 else ''} (valid range: 1-{n}). "
                f"Operation not executed."
            ), None, None
        if end_int > n:
            return (
                f"Invalid {op}: 'end' line {end_int} out of range — program has "
                f"{n} line{'s' if n != 1 else ''} (valid range: {start_int}-{n}). "
                f"Operation not executed."
            ), None, None
        return None, start_int, end_int

    # ── internal helpers ────────────────────────────────────────────────────

    def _normalize(self) -> None:
        """Re-normalise internal lines (strip trailing whitespace & trailing blank lines).

        Internal blank lines are kept so that subsequent tool calls operate on
        the same line numbering the student saw in their editor. Mirrors
        ``parser.normalize_code``.
        """
        self._lines = [line.rstrip() for line in self._lines]
        while self._lines and not self._lines[-1]:
            self._lines.pop()

    def _compute_result(self, before_code: str, after_code: str) -> str:
        """Return post-edit snippet, mirroring ``toolcall_to_messages`` logic."""
        return compute_snippet(before_code, after_code)
