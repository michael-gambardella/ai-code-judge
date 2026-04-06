"""FastAPI REST layer — OpenAPI-documented endpoints for the AI Code Judge."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from judge.executor import Executor
from judge.grader import Grader
from judge.llm_client import LLMClient
from judge.problem_store import ProblemStore
from judge.reporter import Reporter, _to_dict

app = FastAPI(
    title="AI Code Judge",
    description=(
        "Presents LeetCode-style problems to an LLM, executes the solution "
        "in a sandboxed subprocess, and returns a structured evaluation report."
    ),
    version="0.1.0",
)

# Singletons shared across requests
_store = ProblemStore()
_executor = Executor()
_grader = Grader(executor=_executor)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class EvaluateRequest(BaseModel):
    problem_id: str = Field(..., json_schema_extra={"example": "two_sum"})
    model: str = Field("claude-opus-4-6", json_schema_extra={"example": "claude-opus-4-6"})
    api_key: str | None = Field(
        None,
        description="Anthropic API key. Falls back to ANTHROPIC_API_KEY env var.",
    )


class ProblemSummary(BaseModel):
    id: str
    title: str
    difficulty: str
    test_case_count: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get(
    "/problems",
    summary="List available problems",
    response_model=list[ProblemSummary],
)
def list_problems() -> list[dict[str, Any]]:
    """Return a summary of every problem available in the problem store."""
    problems = _store.load_all()
    return [
        {
            "id": p.id,
            "title": p.title,
            "difficulty": p.difficulty.value,
            "test_case_count": len(p.test_cases),
        }
        for p in problems
    ]


@app.get(
    "/problems/{problem_id}",
    summary="Get problem details",
)
def get_problem(problem_id: str) -> dict[str, Any]:
    """Return the full specification for a single problem (excluding test inputs)."""
    try:
        p = _store.get(problem_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "id": p.id,
        "title": p.title,
        "difficulty": p.difficulty.value,
        "description": p.description,
        "function_name": p.function_name,
        "parameters": p.parameters,
        "return_type": p.return_type,
        "constraints": p.constraints,
        "examples": p.examples,
        "time_limit_ms": p.time_limit_ms,
        "memory_limit_mb": p.memory_limit_mb,
        "test_case_count": len(p.test_cases),
    }


@app.post(
    "/evaluate",
    summary="Evaluate an LLM on a coding problem",
)
def evaluate(req: EvaluateRequest) -> dict[str, Any]:
    """
    Full pipeline:

    1. Load problem from store.
    2. Prompt the LLM with the problem description.
    3. Extract the Python solution from the response.
    4. Execute it against all test cases in a sandboxed subprocess.
    5. Grade correctness, complexity, and code quality.
    6. Return a structured evaluation report.
    """
    try:
        problem = _store.get(req.problem_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    client = LLMClient(model=req.model, api_key=req.api_key)
    prompt = LLMClient.build_prompt(
        title=problem.title,
        difficulty=problem.difficulty.value,
        description=problem.description,
        function_name=problem.function_name,
        parameters=problem.parameters,
        return_type=problem.return_type,
        constraints=problem.constraints,
        examples=problem.examples,
    )

    try:
        _, code = client.solve(prompt)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=f"Code extraction failed: {exc}"
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"LLM API error: {exc}"
        ) from exc

    grade = _grader.grade(problem, code)
    report = Reporter.build_report(problem, req.model, code, grade)

    # Convert to plain dict via our serialiser so the response is JSON-clean
    return json.loads(Reporter.to_json(report))
