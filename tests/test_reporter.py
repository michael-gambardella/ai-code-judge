"""Tests for judge.reporter — report construction and JSON serialisation."""

from __future__ import annotations

import json

import pytest

from judge.models import (
    CodeQuality,
    ComplexityEstimate,
    Difficulty,
    GradeResult,
    Problem,
    TestCaseResult,
)
from judge.reporter import Reporter


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_problem(time_limit_ms: int = 1000) -> Problem:
    return Problem(
        id="two_sum",
        title="Two Sum",
        difficulty=Difficulty.EASY,
        description="Find two numbers that add to target.",
        function_name="two_sum",
        parameters=[],
        return_type="List[int]",
        test_cases=[],
        time_limit_ms=time_limit_ms,
    )


def _make_grade(
    passed: int = 2,
    total: int = 2,
    quality_score: float = 9.0,
    avg_time_ms: float = 1.0,
) -> GradeResult:
    return GradeResult(
        problem_id="two_sum",
        total_tests=total,
        passed_tests=passed,
        correctness_score=passed / total if total else 0.0,
        test_results=[
            TestCaseResult(
                description="test1",
                passed=True,
                actual_output=[0, 1],
                expected_output=[0, 1],
                execution_time_ms=avg_time_ms,
            )
        ],
        complexity_estimate=ComplexityEstimate(
            notation="O(n)", confidence=0.85, rationale="one loop"
        ),
        code_quality=CodeQuality(
            score=quality_score, issues=[], tool="ruff"
        ),
        avg_execution_time_ms=avg_time_ms,
    )


# ---------------------------------------------------------------------------
# build_report
# ---------------------------------------------------------------------------

class TestBuildReport:
    def test_problem_metadata(self) -> None:
        report = Reporter.build_report(
            _make_problem(), "claude-opus-4-6", "def two_sum(): pass", _make_grade()
        )
        assert report.problem_id == "two_sum"
        assert report.problem_title == "Two Sum"
        assert report.model == "claude-opus-4-6"
        assert report.solution_code == "def two_sum(): pass"

    def test_passed_when_all_correct(self) -> None:
        report = Reporter.build_report(
            _make_problem(), "model", "code", _make_grade(passed=2, total=2)
        )
        assert report.passed is True

    def test_not_passed_when_partial(self) -> None:
        report = Reporter.build_report(
            _make_problem(), "model", "code", _make_grade(passed=1, total=2)
        )
        assert report.passed is False

    def test_timestamp_is_iso_format(self) -> None:
        from datetime import datetime
        report = Reporter.build_report(
            _make_problem(), "model", "code", _make_grade()
        )
        # Should not raise
        datetime.fromisoformat(report.timestamp)

    def test_overall_score_full_pass(self) -> None:
        # correctness=1.0 → 70, quality=9/10*20=18, speed bonus (1ms < 100ms) → 10
        report = Reporter.build_report(
            _make_problem(time_limit_ms=1000),
            "model",
            "code",
            _make_grade(passed=2, total=2, quality_score=9.0, avg_time_ms=1.0),
        )
        assert report.overall_score == pytest.approx(98.0)

    def test_overall_score_zero_pass(self) -> None:
        report = Reporter.build_report(
            _make_problem(),
            "model",
            "code",
            _make_grade(passed=0, total=2, quality_score=10.0, avg_time_ms=1.0),
        )
        # 0 correctness + 20 quality + 10 speed = 30
        assert report.overall_score == pytest.approx(30.0)

    def test_speed_bonus_half_when_medium(self) -> None:
        # avg_time 400ms, limit 1000ms → 40% of limit → half bonus (5)
        report = Reporter.build_report(
            _make_problem(time_limit_ms=1000),
            "model",
            "code",
            _make_grade(passed=2, total=2, quality_score=0.0, avg_time_ms=400.0),
        )
        # 70 correctness + 0 quality + 5 speed = 75
        assert report.overall_score == pytest.approx(75.0)

    def test_no_speed_bonus_when_slow(self) -> None:
        # avg_time 900ms, limit 1000ms → 90% → no bonus
        report = Reporter.build_report(
            _make_problem(time_limit_ms=1000),
            "model",
            "code",
            _make_grade(passed=2, total=2, quality_score=0.0, avg_time_ms=900.0),
        )
        # 70 + 0 + 0 = 70
        assert report.overall_score == pytest.approx(70.0)


# ---------------------------------------------------------------------------
# to_json
# ---------------------------------------------------------------------------

class TestToJson:
    def test_valid_json(self) -> None:
        report = Reporter.build_report(
            _make_problem(), "model", "code", _make_grade()
        )
        json_str = Reporter.to_json(report)
        data = json.loads(json_str)  # must not raise
        assert isinstance(data, dict)

    def test_required_top_level_keys(self) -> None:
        report = Reporter.build_report(
            _make_problem(), "model", "code", _make_grade()
        )
        data = json.loads(Reporter.to_json(report))
        for key in ("problem_id", "problem_title", "model", "overall_score", "passed", "timestamp"):
            assert key in data, f"Missing key: {key}"

    def test_grade_result_nested(self) -> None:
        report = Reporter.build_report(
            _make_problem(), "model", "code", _make_grade()
        )
        data = json.loads(Reporter.to_json(report))
        assert "grade_result" in data
        assert "correctness_score" in data["grade_result"]
        assert "complexity_estimate" in data["grade_result"]
        assert "code_quality" in data["grade_result"]

    def test_custom_indent(self) -> None:
        report = Reporter.build_report(
            _make_problem(), "model", "code", _make_grade()
        )
        compact = Reporter.to_json(report, indent=0)
        pretty = Reporter.to_json(report, indent=4)
        # compact should be shorter
        assert len(compact) < len(pretty)

    def test_scores_are_numeric(self) -> None:
        report = Reporter.build_report(
            _make_problem(), "model", "code", _make_grade()
        )
        data = json.loads(Reporter.to_json(report))
        assert isinstance(data["overall_score"], (int, float))
        assert isinstance(data["grade_result"]["correctness_score"], (int, float))


# ---------------------------------------------------------------------------
# print_summary — exercises the Rich rendering path
# ---------------------------------------------------------------------------

class TestPrintSummary:
    def test_runs_without_error_passing(self, capsys: object) -> None:
        report = Reporter.build_report(
            _make_problem(), "claude-opus-4-6", "def two_sum(): pass", _make_grade()
        )
        Reporter.print_summary(report)  # must not raise

    def test_runs_without_error_failing(self) -> None:
        report = Reporter.build_report(
            _make_problem(), "model", "code",
            _make_grade(passed=0, total=2),
        )
        Reporter.print_summary(report)  # must not raise

    def test_runs_with_quality_issues(self) -> None:
        grade = _make_grade()
        grade.code_quality.issues = [
            "[F841] local variable 'x' is assigned but never used (line 2)",
            "[E501] line too long (line 5)",
            "[W291] trailing whitespace (line 3)",
        ]
        report = Reporter.build_report(_make_problem(), "model", "code", grade)
        Reporter.print_summary(report)  # must not raise

    def test_runs_with_many_quality_issues(self) -> None:
        """Exercises the '... and N more' truncation branch."""
        grade = _make_grade()
        grade.code_quality.issues = [f"[E{i}] issue {i} (line {i})" for i in range(15)]
        report = Reporter.build_report(_make_problem(), "model", "code", grade)
        Reporter.print_summary(report)  # must not raise
