"""Tests for judge.api — FastAPI endpoints via TestClient."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from judge.api import app
from judge.models import (
    CodeQuality,
    ComplexityEstimate,
    Difficulty,
    GradeResult,
    Problem,
    TestCaseResult,
)

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fake_grade() -> GradeResult:
    return GradeResult(
        problem_id="two_sum",
        total_tests=2,
        passed_tests=2,
        correctness_score=1.0,
        test_results=[
            TestCaseResult(
                description="test1",
                passed=True,
                actual_output=[0, 1],
                expected_output=[0, 1],
                execution_time_ms=1.0,
            )
        ],
        complexity_estimate=ComplexityEstimate(
            notation="O(n)", confidence=0.85, rationale="one loop"
        ),
        code_quality=CodeQuality(score=9.0, issues=[], tool="ruff"),
        avg_execution_time_ms=1.0,
    )


# ---------------------------------------------------------------------------
# GET /problems
# ---------------------------------------------------------------------------

class TestListProblems:
    def test_status_200(self) -> None:
        response = client.get("/problems")
        assert response.status_code == 200

    def test_returns_list(self) -> None:
        data = client.get("/problems").json()
        assert isinstance(data, list)

    def test_contains_known_problems(self) -> None:
        data = client.get("/problems").json()
        ids = {p["id"] for p in data}
        assert "two_sum" in ids
        assert "fibonacci" in ids
        assert "binary_search" in ids

    def test_problem_has_required_fields(self) -> None:
        data = client.get("/problems").json()
        for item in data:
            assert "id" in item
            assert "title" in item
            assert "difficulty" in item
            assert "test_case_count" in item


# ---------------------------------------------------------------------------
# GET /problems/{problem_id}
# ---------------------------------------------------------------------------

class TestGetProblem:
    def test_known_problem_200(self) -> None:
        response = client.get("/problems/two_sum")
        assert response.status_code == 200

    def test_returns_correct_id(self) -> None:
        data = client.get("/problems/two_sum").json()
        assert data["id"] == "two_sum"

    def test_returns_metadata_fields(self) -> None:
        data = client.get("/problems/two_sum").json()
        for field in ("title", "difficulty", "description", "function_name",
                      "parameters", "return_type", "constraints", "time_limit_ms"):
            assert field in data, f"Missing field: {field}"

    def test_unknown_problem_404(self) -> None:
        response = client.get("/problems/does_not_exist")
        assert response.status_code == 404

    def test_404_detail_message(self) -> None:
        response = client.get("/problems/does_not_exist")
        assert "does_not_exist" in response.json()["detail"]


# ---------------------------------------------------------------------------
# POST /evaluate
# ---------------------------------------------------------------------------

class TestEvaluate:
    def _mock_llm_client(self, code: str = "def two_sum(nums, target):\n    return [0, 1]") -> MagicMock:
        mock_client_instance = MagicMock()
        mock_client_instance.solve.return_value = ("raw response", code)
        return mock_client_instance

    def test_evaluate_success(self) -> None:
        grade = _fake_grade()
        with (
            patch("judge.api.LLMClient") as MockLLM,
            patch("judge.api._grader") as mock_grader,
        ):
            MockLLM.return_value = self._mock_llm_client()
            mock_grader.grade.return_value = grade

            response = client.post(
                "/evaluate",
                json={"problem_id": "two_sum", "model": "claude-opus-4-6"},
            )

        assert response.status_code == 200

    def test_evaluate_returns_report_keys(self) -> None:
        grade = _fake_grade()
        with (
            patch("judge.api.LLMClient") as MockLLM,
            patch("judge.api._grader") as mock_grader,
        ):
            MockLLM.return_value = self._mock_llm_client()
            mock_grader.grade.return_value = grade

            data = client.post(
                "/evaluate",
                json={"problem_id": "two_sum"},
            ).json()

        for key in ("problem_id", "overall_score", "passed", "grade_result"):
            assert key in data, f"Missing key: {key}"

    def test_evaluate_unknown_problem_404(self) -> None:
        response = client.post(
            "/evaluate",
            json={"problem_id": "nonexistent_problem"},
        )
        assert response.status_code == 404

    def test_evaluate_llm_code_extraction_failure_422(self) -> None:
        with patch("judge.api.LLMClient") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.solve.side_effect = ValueError("No code block found")
            MockLLM.return_value = mock_instance

            response = client.post(
                "/evaluate",
                json={"problem_id": "two_sum"},
            )
        assert response.status_code == 422

    def test_evaluate_llm_api_error_502(self) -> None:
        with patch("judge.api.LLMClient") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.solve.side_effect = Exception("Connection refused")
            MockLLM.return_value = mock_instance

            response = client.post(
                "/evaluate",
                json={"problem_id": "two_sum"},
            )
        assert response.status_code == 502

    def test_evaluate_uses_provided_model(self) -> None:
        grade = _fake_grade()
        with (
            patch("judge.api.LLMClient") as MockLLM,
            patch("judge.api._grader") as mock_grader,
        ):
            MockLLM.return_value = self._mock_llm_client()
            mock_grader.grade.return_value = grade

            client.post(
                "/evaluate",
                json={"problem_id": "two_sum", "model": "claude-haiku-4-5-20251001"},
            )

        MockLLM.assert_called_once()
        call_kwargs = MockLLM.call_args
        assert call_kwargs.kwargs.get("model") == "claude-haiku-4-5-20251001"
