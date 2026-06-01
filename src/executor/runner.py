"""SubprocessRunner: execute Python code in a sandboxed subprocess."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


class SubprocessRunner:
    """Run Python code with piped stdin, capturing stdout/stderr.

    Satisfies the :class:`~src.executor.executor.ExecuteBackend` protocol.
    """

    def __init__(self, timeout: float = 10.0, python_path: str = "python3"):
        self.timeout = timeout
        self.python_path = python_path

    def run(
        self, code: str, inputs: list[str], timeout: float | None = None
    ) -> tuple[str, str, bool]:
        """Execute *code* with *inputs* as stdin lines.

        Returns ``(stdout, stderr, is_error)``.
        """
        timeout = timeout or self.timeout
        stdin_text = "\n".join(inputs) + "\n" if inputs else ""

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False
        ) as tmp:
            tmp.write(code)
            tmp_path = Path(tmp.name)

        try:
            result = subprocess.run(
                [self.python_path, str(tmp_path)],
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            is_error = result.returncode != 0
            return result.stdout, result.stderr, is_error
        except subprocess.TimeoutExpired:
            return "", "TimeoutError: execution exceeded time limit", True
        finally:
            tmp_path.unlink(missing_ok=True)
