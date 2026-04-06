"""Load and serve problem definitions from JSON files on disk."""

from __future__ import annotations

import json
from pathlib import Path

from judge.models import Difficulty, Problem, TestCase

_DEFAULT_PROBLEMS_DIR = Path(__file__).parent.parent / "problems"


class ProblemStore:
    """Loads Problem definitions from a directory of JSON files."""

    def __init__(self, problems_dir: Path = _DEFAULT_PROBLEMS_DIR) -> None:
        self._dir = problems_dir
        self._cache: dict[str, Problem] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def list_ids(self) -> list[str]:
        """Return sorted list of available problem IDs."""
        return [p.stem for p in sorted(self._dir.glob("*.json"))]

    def load_all(self) -> list[Problem]:
        """Load and return every problem in the directory."""
        return [self._load_file(p) for p in sorted(self._dir.glob("*.json"))]

    def get(self, problem_id: str) -> Problem:
        """Return a single problem by ID, raising FileNotFoundError if missing."""
        if problem_id not in self._cache:
            path = self._dir / f"{problem_id}.json"
            if not path.exists():
                raise FileNotFoundError(
                    f"Problem '{problem_id}' not found. "
                    f"Expected file: {path}"
                )
            self._cache[problem_id] = self._load_file(path)
        return self._cache[problem_id]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_file(self, path: Path) -> Problem:
        data = json.loads(path.read_text(encoding="utf-8"))
        test_cases = [
            TestCase(
                input=tc["input"],
                expected=tc["expected"],
                description=tc.get("description", ""),
                order_matters=tc.get("order_matters", True),
            )
            for tc in data["test_cases"]
        ]
        problem = Problem(
            id=data["id"],
            title=data["title"],
            difficulty=Difficulty(data["difficulty"]),
            description=data["description"],
            function_name=data["function_name"],
            parameters=data["parameters"],
            return_type=data["return_type"],
            test_cases=test_cases,
            time_limit_ms=data.get("time_limit_ms", 1000),
            memory_limit_mb=data.get("memory_limit_mb", 256),
            examples=data.get("examples", []),
            constraints=data.get("constraints", []),
        )
        self._cache[problem.id] = problem
        return problem
