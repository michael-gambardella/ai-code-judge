"""Grade an LLM solution: correctness, time complexity, and code quality."""

from __future__ import annotations

import ast
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from judge.executor import Executor
from judge.models import (
    CodeQuality,
    ComplexityEstimate,
    GradeResult,
    Problem,
    TestCaseResult,
)


# ---------------------------------------------------------------------------
# Output equality helpers
# ---------------------------------------------------------------------------

def _outputs_equal(actual: Any, expected: Any, order_matters: bool) -> bool:
    """Compare *actual* against *expected*, optionally ignoring list order."""
    if actual is None and expected is None:
        return True
    if not order_matters and isinstance(actual, list) and isinstance(expected, list):
        try:
            return sorted(actual) == sorted(expected)
        except TypeError:
            # Elements not directly sortable — compare as strings
            return sorted(str(x) for x in actual) == sorted(str(x) for x in expected)
    return actual == expected


# ---------------------------------------------------------------------------
# Static complexity analysis (AST-based)
# ---------------------------------------------------------------------------

def _max_loop_depth(node: ast.AST, current: int = 0) -> int:
    """Return the maximum loop nesting depth beneath *node*."""
    if isinstance(node, (ast.For, ast.While)):
        current += 1
    child_depths = [
        _max_loop_depth(child, current)
        for child in ast.iter_child_nodes(node)
    ]
    return max(child_depths, default=current)


def _has_recursion(tree: ast.Module, function_name: str) -> bool:
    """Return True if *function_name* contains a call to itself."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Name)
                    and child.func.id == function_name
                ):
                    return True
    return False


_LOOP_DEPTH_TO_NOTATION: dict[int, str] = {
    0: "O(1)",
    1: "O(n)",
    2: "O(n²)",
    3: "O(n³)",
}


def estimate_complexity(code: str, function_name: str) -> ComplexityEstimate:
    """
    Estimate Big-O time complexity via static AST analysis.

    Heuristic
    ---------
    * Count the maximum loop nesting depth → O(n^depth).
    * Detect self-recursion with no loops → likely O(log n) or O(n).
    * Confidence is capped at 0.85; static analysis can't prove complexity.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ComplexityEstimate(
            notation="Unknown",
            confidence=0.0,
            rationale=f"Syntax error prevented analysis: {exc}",
        )

    is_recursive = _has_recursion(tree, function_name)
    loop_depth = _max_loop_depth(tree)

    if is_recursive and loop_depth == 0:
        return ComplexityEstimate(
            notation="O(log n) – O(n)",
            confidence=0.5,
            rationale=(
                "Recursive function with no explicit loops. "
                "Likely O(log n) (e.g. binary search) or O(n) (e.g. linear scan). "
                "Static analysis cannot distinguish without runtime profiling."
            ),
        )

    notation = _LOOP_DEPTH_TO_NOTATION.get(loop_depth, f"O(n^{loop_depth})")
    rationale = f"Maximum loop nesting depth: {loop_depth}"
    if is_recursive:
        rationale += " (function also contains recursive calls)"

    return ComplexityEstimate(
        notation=notation,
        confidence=0.85,
        rationale=rationale,
    )


# ---------------------------------------------------------------------------
# Static code quality analysis (ruff)
# ---------------------------------------------------------------------------

def check_code_quality(code: str) -> CodeQuality:
    """
    Run *ruff* on *code* and return a 0–10 quality score.

    Score formula: ``max(0, 10 - 0.5 * issue_count)``.
    Falls back gracefully if ruff is unavailable.
    """
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["ruff", "check", "--output-format=json", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        tmp_path.unlink(missing_ok=True)
        return CodeQuality(
            score=5.0,
            issues=["ruff not available — install with: pip install ruff"],
            tool="ruff",
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    try:
        diagnostics: list[dict[str, Any]] = (
            json.loads(result.stdout) if result.stdout.strip() else []
        )
    except json.JSONDecodeError:
        diagnostics = []

    issues = [
        f"[{d.get('code', '?')}] {d.get('message', '')} "
        f"(line {d.get('location', {}).get('row', '?')})"
        for d in diagnostics
    ]
    score = round(max(0.0, 10.0 - len(issues) * 0.5), 1)
    return CodeQuality(score=score, issues=issues, tool="ruff")


# ---------------------------------------------------------------------------
# Grader
# ---------------------------------------------------------------------------

class Grader:
    """Orchestrates execution and scoring for a single problem+solution pair."""

    def __init__(self, executor: Executor | None = None) -> None:
        self._executor = executor or Executor()

    def grade(self, problem: Problem, code: str) -> GradeResult:
        """Run all test cases and return a :class:`GradeResult`."""
        test_results: list[TestCaseResult] = []
        execution_times: list[float] = []

        for tc in problem.test_cases:
            exec_result = self._executor.run(
                code=code,
                function_name=problem.function_name,
                kwargs=tc.input,
            )
            passed = exec_result.success and _outputs_equal(
                exec_result.output, tc.expected, tc.order_matters
            )
            test_results.append(
                TestCaseResult(
                    description=tc.description or str(tc.input),
                    passed=passed,
                    actual_output=exec_result.output,
                    expected_output=tc.expected,
                    execution_time_ms=exec_result.execution_time_ms,
                    error=exec_result.error,
                )
            )
            if exec_result.success:
                execution_times.append(exec_result.execution_time_ms)

        passed_count = sum(1 for r in test_results if r.passed)
        total = len(problem.test_cases)
        avg_time = (
            sum(execution_times) / len(execution_times) if execution_times else 0.0
        )

        return GradeResult(
            problem_id=problem.id,
            total_tests=total,
            passed_tests=passed_count,
            correctness_score=passed_count / total if total else 0.0,
            test_results=test_results,
            complexity_estimate=estimate_complexity(code, problem.function_name),
            code_quality=check_code_quality(code),
            avg_execution_time_ms=round(avg_time, 3),
        )
