"""Tests for judge.grader — correctness scoring, complexity, code quality."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from judge.grader import Grader, check_code_quality, estimate_complexity
from judge.models import (
    Difficulty,
    ExecutionResult,
    Problem,
    TestCase,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_problem(
    test_cases: list[TestCase] | None = None,
    function_name: str = "solve",
) -> Problem:
    if test_cases is None:
        test_cases = [
            TestCase(input={"n": 1}, expected=1, description="n=1"),
            TestCase(input={"n": 2}, expected=2, description="n=2"),
        ]
    return Problem(
        id="test_problem",
        title="Test Problem",
        difficulty=Difficulty.EASY,
        description="A test problem.",
        function_name=function_name,
        parameters=[{"name": "n", "type": "int"}],
        return_type="int",
        test_cases=test_cases,
    )


def _exec_ok(output: object, time_ms: float = 1.0) -> ExecutionResult:
    return ExecutionResult(
        success=True,
        output=output,
        stdout="",
        stderr="",
        execution_time_ms=time_ms,
    )


def _exec_fail(error: str = "error") -> ExecutionResult:
    return ExecutionResult(
        success=False,
        output=None,
        stdout="",
        stderr=error,
        execution_time_ms=0.0,
        error=error,
    )


# ---------------------------------------------------------------------------
# Correctness scoring
# ---------------------------------------------------------------------------

class TestGraderCorrectness:
    def test_all_pass(self) -> None:
        executor = MagicMock()
        executor.run.side_effect = [_exec_ok(1), _exec_ok(2)]
        grader = Grader(executor=executor)
        result = grader.grade(_make_problem(), "def solve(n): return n")
        assert result.passed_tests == 2
        assert result.total_tests == 2
        assert result.correctness_score == pytest.approx(1.0)

    def test_all_fail(self) -> None:
        executor = MagicMock()
        executor.run.side_effect = [_exec_ok(99), _exec_ok(99)]
        grader = Grader(executor=executor)
        result = grader.grade(_make_problem(), "def solve(n): return 99")
        assert result.passed_tests == 0
        assert result.correctness_score == pytest.approx(0.0)

    def test_partial_pass(self) -> None:
        executor = MagicMock()
        executor.run.side_effect = [_exec_ok(1), _exec_ok(999)]  # second wrong
        grader = Grader(executor=executor)
        result = grader.grade(_make_problem(), "")
        assert result.passed_tests == 1
        assert result.correctness_score == pytest.approx(0.5)

    def test_execution_error_counts_as_fail(self) -> None:
        executor = MagicMock()
        executor.run.side_effect = [_exec_fail("ZeroDivisionError"), _exec_ok(2)]
        grader = Grader(executor=executor)
        result = grader.grade(_make_problem(), "")
        assert result.passed_tests == 1
        assert result.test_results[0].passed is False
        assert result.test_results[0].error == "ZeroDivisionError"

    def test_order_independent_pass(self) -> None:
        tc = TestCase(
            input={"nums": [2, 7], "target": 9},
            expected=[0, 1],
            order_matters=False,
        )
        problem = _make_problem(test_cases=[tc])
        executor = MagicMock()
        executor.run.return_value = _exec_ok([1, 0])  # reversed but correct
        grader = Grader(executor=executor)
        result = grader.grade(problem, "")
        assert result.passed_tests == 1

    def test_order_dependent_fail(self) -> None:
        tc = TestCase(
            input={"x": 1},
            expected=[1, 2],
            order_matters=True,
        )
        problem = _make_problem(test_cases=[tc])
        executor = MagicMock()
        executor.run.return_value = _exec_ok([2, 1])  # reversed — wrong order
        grader = Grader(executor=executor)
        result = grader.grade(problem, "")
        assert result.passed_tests == 0

    def test_avg_execution_time(self) -> None:
        executor = MagicMock()
        executor.run.side_effect = [_exec_ok(1, time_ms=2.0), _exec_ok(2, time_ms=4.0)]
        grader = Grader(executor=executor)
        result = grader.grade(_make_problem(), "")
        assert result.avg_execution_time_ms == pytest.approx(3.0)

    def test_empty_test_suite(self) -> None:
        executor = MagicMock()
        grader = Grader(executor=executor)
        result = grader.grade(_make_problem(test_cases=[]), "def solve(): pass")
        assert result.total_tests == 0
        assert result.correctness_score == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Complexity estimation
# ---------------------------------------------------------------------------

class TestComplexityEstimate:
    def test_constant(self) -> None:
        code = "def solve(n):\n    return n * 2 + 1"
        est = estimate_complexity(code, "solve")
        assert est.notation == "O(1)"
        assert est.confidence > 0.0

    def test_linear_single_loop(self) -> None:
        code = (
            "def solve(nums):\n"
            "    total = 0\n"
            "    for x in nums:\n"
            "        total += x\n"
            "    return total\n"
        )
        est = estimate_complexity(code, "solve")
        assert est.notation == "O(n)"

    def test_quadratic_nested_loops(self) -> None:
        code = (
            "def solve(matrix):\n"
            "    for i in range(len(matrix)):\n"
            "        for j in range(len(matrix[i])):\n"
            "            pass\n"
        )
        est = estimate_complexity(code, "solve")
        assert est.notation == "O(n²)"

    def test_cubic_triple_nested(self) -> None:
        code = (
            "def solve(n):\n"
            "    for i in range(n):\n"
            "        for j in range(n):\n"
            "            for k in range(n):\n"
            "                pass\n"
        )
        est = estimate_complexity(code, "solve")
        assert est.notation == "O(n³)"

    def test_recursive_no_loops(self) -> None:
        code = (
            "def fib(n):\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n"
        )
        est = estimate_complexity(code, "fib")
        assert "recursive" in est.rationale.lower() or "log" in est.notation.lower()
        assert est.confidence < 0.9  # honest uncertainty

    def test_syntax_error_returns_unknown(self) -> None:
        est = estimate_complexity("def bad(x\n    pass", "bad")
        assert est.notation == "Unknown"
        assert est.confidence == 0.0


# ---------------------------------------------------------------------------
# Code quality
# ---------------------------------------------------------------------------

class TestCodeQuality:
    def test_clean_code_high_score(self) -> None:
        code = (
            "def add(a: int, b: int) -> int:\n"
            "    return a + b\n"
        )
        quality = check_code_quality(code)
        assert quality.tool == "ruff"
        assert quality.score >= 8.0  # clean code should score well

    def test_issues_reduce_score(self) -> None:
        # Unused variable, missing type hints — ruff should flag something
        clean = check_code_quality("def f(x: int) -> int:\n    return x\n")
        messy = check_code_quality(
            "def f(x,y,z,a,b,c,d):\n"
            "    unused = 1\n"
            "    unused2 = 2\n"
            "    unused3 = 3\n"
            "    unused4 = 4\n"
            "    return x\n"
        )
        # Messy code should score <= clean code
        assert messy.score <= clean.score

    def test_returns_code_quality_dataclass(self) -> None:
        from judge.models import CodeQuality
        result = check_code_quality("def f():\n    pass\n")
        assert isinstance(result, CodeQuality)
        assert isinstance(result.issues, list)
        assert 0.0 <= result.score <= 10.0


# ---------------------------------------------------------------------------
# _outputs_equal edge cases (covers unchecked branches in grader.py)
# ---------------------------------------------------------------------------

class TestOutputsEqual:
    """Test the private equality helper through the grader."""

    def test_both_none_passes(self) -> None:
        from judge.grader import _outputs_equal
        assert _outputs_equal(None, None, order_matters=True) is True

    def test_actual_none_expected_not_fails(self) -> None:
        from judge.grader import _outputs_equal
        assert _outputs_equal(None, 1, order_matters=True) is False

    def test_order_independent_unsortable_falls_back_to_str_sort(self) -> None:
        """Lists of mixed types that can't be sorted natively fall back to str sort."""
        from judge.grader import _outputs_equal
        # [1, "a"] can't be natively sorted in Python 3; compare as strings
        assert _outputs_equal([1, "a"], ["a", 1], order_matters=False) is True

    def test_order_dependent_different_order_fails(self) -> None:
        from judge.grader import _outputs_equal
        assert _outputs_equal([1, 2], [2, 1], order_matters=True) is False


# ---------------------------------------------------------------------------
# Grader — avg time when no test succeeds
# ---------------------------------------------------------------------------

class TestGraderEdgeCases:
    def test_avg_time_zero_when_all_fail(self) -> None:
        from unittest.mock import MagicMock
        executor = MagicMock()
        executor.run.return_value = _exec_fail("always fails")
        grader = Grader(executor=executor)
        result = grader.grade(_make_problem(), "def solve(n): raise ValueError")
        assert result.avg_execution_time_ms == 0.0

    def test_recursive_with_loops_notes_both(self) -> None:
        code = (
            "def solve(n):\n"
            "    for i in range(n):\n"
            "        solve(i)\n"
        )
        est = estimate_complexity(code, "solve")
        assert "recursive" in est.rationale.lower()
        assert est.notation == "O(n)"
