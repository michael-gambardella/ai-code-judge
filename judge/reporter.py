"""Format evaluation results as a structured JSON report."""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from judge.models import EvaluationReport, GradeResult, Problem


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _to_dict(obj: Any) -> Any:
    """Recursively convert dataclasses and Enums to JSON-serialisable types."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_dict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, list):
        return [_to_dict(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return round(obj, 4)
    return obj


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------

class Reporter:
    """Builds :class:`EvaluationReport` objects and renders them as JSON."""

    # Scoring weights
    _WEIGHT_CORRECTNESS = 70.0
    _WEIGHT_QUALITY = 20.0
    _WEIGHT_SPEED_FULL = 10.0
    _WEIGHT_SPEED_HALF = 5.0
    _SPEED_THRESHOLD_FAST = 0.10   # < 10% of time limit → full speed bonus
    _SPEED_THRESHOLD_OK = 0.50     # < 50% of time limit → half speed bonus

    @classmethod
    def build_report(
        cls,
        problem: Problem,
        model: str,
        solution_code: str,
        grade_result: GradeResult,
    ) -> EvaluationReport:
        """
        Compute the overall score and assemble the final report.

        Overall score (0–100)
        ---------------------
        * 70 pts — correctness  (% tests passed × 70)
        * 20 pts — code quality (ruff score / 10 × 20)
        * 10 pts — speed bonus  (10 if avg < 10% of limit, 5 if < 50%, else 0)
        """
        correctness_pts = grade_result.correctness_score * cls._WEIGHT_CORRECTNESS
        quality_pts = (grade_result.code_quality.score / 10.0) * cls._WEIGHT_QUALITY

        limit = problem.time_limit_ms
        avg = grade_result.avg_execution_time_ms
        if avg < limit * cls._SPEED_THRESHOLD_FAST:
            speed_pts = cls._WEIGHT_SPEED_FULL
        elif avg < limit * cls._SPEED_THRESHOLD_OK:
            speed_pts = cls._WEIGHT_SPEED_HALF
        else:
            speed_pts = 0.0

        overall = round(correctness_pts + quality_pts + speed_pts, 1)

        return EvaluationReport(
            problem_id=problem.id,
            problem_title=problem.title,
            model=model,
            solution_code=solution_code,
            grade_result=grade_result,
            timestamp=datetime.now(tz=timezone.utc).isoformat(),
            overall_score=overall,
            passed=grade_result.correctness_score == 1.0,
        )

    @staticmethod
    def to_json(report: EvaluationReport, indent: int = 2) -> str:
        """Serialise *report* to a JSON string."""
        return json.dumps(_to_dict(report), indent=indent, default=str)

    @staticmethod
    def print_summary(report: EvaluationReport) -> None:
        """Print a rich, human-readable summary to stdout."""
        from rich import box
        from rich.console import Console
        from rich.table import Table

        console = Console()
        grade = report.grade_result
        passed_color = "green" if report.passed else "red"

        console.print()
        console.rule("[bold]AI Code Judge Report[/bold]")
        console.print(f"  Problem   : [cyan]{report.problem_title}[/cyan]")
        console.print(f"  Model     : [cyan]{report.model}[/cyan]")
        console.print(f"  Timestamp : {report.timestamp}")
        console.print(
            f"  Score     : [{passed_color}]{report.overall_score}/100[/{passed_color}]"
            f"  ({'PASS' if report.passed else 'FAIL'})"
        )
        console.print(
            f"  Tests     : {grade.passed_tests}/{grade.total_tests} passed"
        )
        console.print(f"  Complexity: {grade.complexity_estimate.notation}")
        console.print(f"  Avg time  : {grade.avg_execution_time_ms:.3f} ms")
        console.print(
            f"  Quality   : {grade.code_quality.score}/10 "
            f"({grade.code_quality.tool})"
        )
        console.print()

        table = Table(title="Test Case Results", box=box.SIMPLE_HEAD)
        table.add_column("Description", style="dim", max_width=35)
        table.add_column("Status", justify="center")
        table.add_column("Expected", max_width=25)
        table.add_column("Got", max_width=25)
        table.add_column("Time (ms)", justify="right")

        for tr in grade.test_results:
            status = "[green]PASS[/green]" if tr.passed else "[red]FAIL[/red]"
            table.add_row(
                tr.description[:35],
                status,
                str(tr.expected_output)[:25],
                str(tr.actual_output)[:25],
                f"{tr.execution_time_ms:.2f}",
            )
        console.print(table)

        if grade.code_quality.issues:
            console.print(
                f"[yellow]Code quality issues "
                f"({grade.code_quality.tool}):[/yellow]"
            )
            for issue in grade.code_quality.issues[:8]:
                console.print(f"  • {issue}")
            if len(grade.code_quality.issues) > 8:
                console.print(
                    f"  … and {len(grade.code_quality.issues) - 8} more"
                )
        console.print()
