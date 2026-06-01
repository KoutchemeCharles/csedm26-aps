"""TestCaseGrader: grade student code against known test cases.

Replicates CodeBench's summative grader feedback — three styles only:
  100%:    "Congratulations, your code is correct!"
  1–99%:   "You're almost there! Your code is {pct}% correct, ..."
  0%:      "Your code did not produce the correct output. ..."

The grader does NOT reveal test case inputs, expected outputs, or
per-test details to the student.
"""

from __future__ import annotations

from src.data.codebench.execution import TestCase
from src.executor.runner import SubprocessRunner


class TestCaseGrader:
    """Run code against test cases and return CodeBench-style feedback.

    Satisfies the :class:`~src.executor.executor.SubmitBackend` protocol.
    """

    def __init__(self, test_cases: list[TestCase], runner: SubprocessRunner):
        self.test_cases = test_cases
        self.runner = runner

    def grade(self, code: str) -> str:
        """Execute *code* against all test cases, return feedback string."""
        if not self.test_cases:
            return "Your code did not produce the correct output. Please, correct your code and try again."

        passed = 0
        total = len(self.test_cases)

        for tc in self.test_cases:
            inputs = tc.input.strip().splitlines() if tc.input else []
            stdout, _stderr, is_error = self.runner.run(code, inputs)

            if is_error:
                continue

            actual = stdout.strip()
            expected = tc.correct_output.strip()
            if actual == expected:
                passed += 1

        if passed == total:
            return "Congratulations, your code is correct!"

        if passed == 0:
            return (
                "Your code did not produce the correct output. "
                "Please, correct your code and try again."
            )

        # Partial — CodeBench rounds to nearest integer percentage
        pct = round(passed / total * 100)
        return (
            f"You're almost there! Your code is {pct}% correct, "
            f"but if you try harder you'll be able to hit 100% of the question."
        )
