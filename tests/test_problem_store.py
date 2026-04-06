"""Tests for judge.problem_store — JSON loading, caching, error handling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from judge.models import Difficulty, Problem
from judge.problem_store import ProblemStore


# ---------------------------------------------------------------------------
# Fixture: tiny in-memory problem store backed by tmp_path
# ---------------------------------------------------------------------------

_MINIMAL_PROBLEM = {
    "id": "add_two",
    "title": "Add Two Numbers",
    "difficulty": "Easy",
    "description": "Return the sum of a and b.",
    "function_name": "add_two",
    "parameters": [{"name": "a", "type": "int"}, {"name": "b", "type": "int"}],
    "return_type": "int",
    "test_cases": [
        {"input": {"a": 1, "b": 2}, "expected": 3, "description": "1+2"},
        {"input": {"a": 0, "b": 0}, "expected": 0},
    ],
}

_FULL_PROBLEM = {
    **_MINIMAL_PROBLEM,
    "id": "full_problem",
    "time_limit_ms": 500,
    "memory_limit_mb": 128,
    "constraints": ["a >= 0", "b >= 0"],
    "examples": [{"input": "a=1, b=2", "output": "3"}],
}


@pytest.fixture()
def store_dir(tmp_path: Path) -> Path:
    (tmp_path / "add_two.json").write_text(json.dumps(_MINIMAL_PROBLEM))
    (tmp_path / "full_problem.json").write_text(json.dumps(_FULL_PROBLEM))
    return tmp_path


@pytest.fixture()
def store(store_dir: Path) -> ProblemStore:
    return ProblemStore(problems_dir=store_dir)


# ---------------------------------------------------------------------------
# list_ids
# ---------------------------------------------------------------------------

def test_list_ids_returns_sorted(store: ProblemStore) -> None:
    ids = store.list_ids()
    assert ids == sorted(ids)
    assert "add_two" in ids
    assert "full_problem" in ids


def test_list_ids_empty_dir(tmp_path: Path) -> None:
    empty_store = ProblemStore(problems_dir=tmp_path)
    assert empty_store.list_ids() == []


# ---------------------------------------------------------------------------
# load_all
# ---------------------------------------------------------------------------

def test_load_all_returns_all_problems(store: ProblemStore) -> None:
    problems = store.load_all()
    assert len(problems) == 2
    ids = {p.id for p in problems}
    assert ids == {"add_two", "full_problem"}


def test_load_all_returns_problem_instances(store: ProblemStore) -> None:
    for p in store.load_all():
        assert isinstance(p, Problem)


# ---------------------------------------------------------------------------
# get — happy path
# ---------------------------------------------------------------------------

def test_get_by_id(store: ProblemStore) -> None:
    p = store.get("add_two")
    assert p.id == "add_two"
    assert p.title == "Add Two Numbers"
    assert p.difficulty == Difficulty.EASY


def test_get_populates_test_cases(store: ProblemStore) -> None:
    p = store.get("add_two")
    assert len(p.test_cases) == 2
    assert p.test_cases[0].input == {"a": 1, "b": 2}
    assert p.test_cases[0].expected == 3
    assert p.test_cases[0].description == "1+2"


def test_get_test_case_defaults(store: ProblemStore) -> None:
    p = store.get("add_two")
    # Second test case has no description or order_matters
    tc = p.test_cases[1]
    assert tc.description == ""
    assert tc.order_matters is True


def test_get_optional_fields_populated(store: ProblemStore) -> None:
    p = store.get("full_problem")
    assert p.time_limit_ms == 500
    assert p.memory_limit_mb == 128
    assert p.constraints == ["a >= 0", "b >= 0"]
    assert len(p.examples) == 1


def test_get_optional_fields_default(store: ProblemStore) -> None:
    p = store.get("add_two")
    assert p.time_limit_ms == 1000
    assert p.memory_limit_mb == 256
    assert p.constraints == []
    assert p.examples == []


# ---------------------------------------------------------------------------
# get — caching
# ---------------------------------------------------------------------------

def test_get_returns_cached_instance(store: ProblemStore) -> None:
    p1 = store.get("add_two")
    p2 = store.get("add_two")
    assert p1 is p2  # same object from cache


# ---------------------------------------------------------------------------
# get — error handling
# ---------------------------------------------------------------------------

def test_get_missing_raises_file_not_found(store: ProblemStore) -> None:
    with pytest.raises(FileNotFoundError, match="nonexistent"):
        store.get("nonexistent")


# ---------------------------------------------------------------------------
# Real problems directory (integration smoke-test)
# ---------------------------------------------------------------------------

def test_real_problems_dir_loads() -> None:
    """The problems/ directory that ships with the repo must be valid."""
    store = ProblemStore()
    ids = store.list_ids()
    assert len(ids) >= 3
    assert "two_sum" in ids
    assert "fibonacci" in ids
    assert "binary_search" in ids


def test_real_problem_two_sum() -> None:
    p = ProblemStore().get("two_sum")
    assert p.difficulty == Difficulty.EASY
    assert len(p.test_cases) >= 4
    # At least one test case should be order-independent
    assert any(not tc.order_matters for tc in p.test_cases)
