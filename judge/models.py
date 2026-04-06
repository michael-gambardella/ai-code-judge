"""Shared data models for the AI Code Judge."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Difficulty(str, Enum):
    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"


@dataclass
class TestCase:
    input: dict[str, Any]
    expected: Any
    description: str = ""
    order_matters: bool = True


@dataclass
class Problem:
    id: str
    title: str
    difficulty: Difficulty
    description: str
    function_name: str
    parameters: list[dict[str, str]]
    return_type: str
    test_cases: list[TestCase]
    time_limit_ms: int = 1000
    memory_limit_mb: int = 256
    examples: list[dict[str, Any]] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)


@dataclass
class ExecutionResult:
    success: bool
    output: Any
    stdout: str
    stderr: str
    execution_time_ms: float
    error: str | None = None
    timed_out: bool = False


@dataclass
class TestCaseResult:
    description: str
    passed: bool
    actual_output: Any
    expected_output: Any
    execution_time_ms: float
    error: str | None = None


@dataclass
class ComplexityEstimate:
    notation: str       # e.g. "O(1)", "O(n)", "O(n²)"
    confidence: float   # 0.0–1.0
    rationale: str      # human-readable explanation


@dataclass
class CodeQuality:
    score: float        # 0.0–10.0
    issues: list[str]
    tool: str           # "ruff"


@dataclass
class GradeResult:
    problem_id: str
    total_tests: int
    passed_tests: int
    correctness_score: float    # 0.0–1.0
    test_results: list[TestCaseResult]
    complexity_estimate: ComplexityEstimate
    code_quality: CodeQuality
    avg_execution_time_ms: float


@dataclass
class EvaluationReport:
    problem_id: str
    problem_title: str
    model: str
    solution_code: str
    grade_result: GradeResult
    timestamp: str
    overall_score: float        # weighted 0.0–100.0
    passed: bool
