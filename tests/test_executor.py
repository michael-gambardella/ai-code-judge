"""Tests for judge.executor — sandboxed subprocess execution."""

from __future__ import annotations

import pytest

from judge.executor import Executor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def executor() -> Executor:
    return Executor(timeout_seconds=5.0)


# ---------------------------------------------------------------------------
# Success cases
# ---------------------------------------------------------------------------

def test_returns_integer(executor: Executor) -> None:
    code = "def add(a, b):\n    return a + b"
    result = executor.run(code, "add", {"a": 3, "b": 4})
    assert result.success is True
    assert result.output == 7
    assert result.timed_out is False
    assert result.error is None


def test_returns_list(executor: Executor) -> None:
    code = "def two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        if target - n in seen:\n            return [seen[target - n], i]\n        seen[n] = i\n    return []"
    result = executor.run(code, "two_sum", {"nums": [2, 7, 11, 15], "target": 9})
    assert result.success is True
    assert sorted(result.output) == [0, 1]


def test_returns_none(executor: Executor) -> None:
    code = "def noop():\n    pass"
    result = executor.run(code, "noop", {})
    assert result.success is True
    assert result.output is None


def test_returns_string(executor: Executor) -> None:
    code = "def greet(name):\n    return f'hello {name}'"
    result = executor.run(code, "greet", {"name": "world"})
    assert result.success is True
    assert result.output == "hello world"


def test_returns_nested_structure(executor: Executor) -> None:
    code = "def make_matrix(n):\n    return [[i * n + j for j in range(n)] for i in range(n)]"
    result = executor.run(code, "make_matrix", {"n": 2})
    assert result.success is True
    assert result.output == [[0, 1], [2, 3]]


def test_execution_time_recorded(executor: Executor) -> None:
    code = "def fast():\n    return 42"
    result = executor.run(code, "fast", {})
    assert result.success is True
    assert result.execution_time_ms >= 0.0


# ---------------------------------------------------------------------------
# Failure cases
# ---------------------------------------------------------------------------

def test_syntax_error(executor: Executor) -> None:
    code = "def bad(x\n    return x"
    result = executor.run(code, "bad", {"x": 1})
    assert result.success is False
    assert result.error is not None
    assert result.timed_out is False


def test_runtime_error_zero_division(executor: Executor) -> None:
    code = "def divide(a, b):\n    return a // b"
    result = executor.run(code, "divide", {"a": 10, "b": 0})
    assert result.success is False
    assert result.timed_out is False


def test_runtime_error_index_out_of_bounds(executor: Executor) -> None:
    code = "def first(lst):\n    return lst[0]"
    result = executor.run(code, "first", {"lst": []})
    assert result.success is False


def test_timeout(tmp_path: object) -> None:
    executor = Executor(timeout_seconds=0.5)
    code = "def slow():\n    import time\n    time.sleep(10)\n    return 1"
    result = executor.run(code, "slow", {})
    assert result.timed_out is True
    assert result.success is False
    assert result.error is not None


def test_infinite_loop_timeout() -> None:
    executor = Executor(timeout_seconds=0.5)
    code = "def loop():\n    while True:\n        pass"
    result = executor.run(code, "loop", {})
    assert result.timed_out is True


# ---------------------------------------------------------------------------
# Uses stdlib injected by preamble
# ---------------------------------------------------------------------------

def test_uses_collections(executor: Executor) -> None:
    code = (
        "def count_chars(s):\n"
        "    return dict(collections.Counter(s))\n"
    )
    result = executor.run(code, "count_chars", {"s": "aab"})
    assert result.success is True
    assert result.output == {"a": 2, "b": 1}


def test_uses_heapq(executor: Executor) -> None:
    code = (
        "def kth_smallest(nums, k):\n"
        "    return heapq.nsmallest(k, nums)[-1]\n"
    )
    result = executor.run(code, "kth_smallest", {"nums": [5, 3, 1, 4, 2], "k": 2})
    assert result.success is True
    assert result.output == 2
