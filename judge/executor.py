"""Sandboxed code execution via subprocess with configurable timeout."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

from judge.models import ExecutionResult

# Standard-library imports injected before user code so LLM solutions
# can freely reference them without needing their own import statements.
_PREAMBLE = textwrap.dedent("""\
    from __future__ import annotations
    from typing import Any, List, Optional, Dict, Tuple, Set
    import collections
    import heapq
    import math
    import bisect
    import itertools
    import functools
    import string
    import re
""")

# Appended after user code; reads kwargs from stdin and writes JSON to stdout.
_RUNNER_TEMPLATE = textwrap.dedent("""\

    import sys as _sys
    import json as _json
    import time as _time

    if __name__ == "__main__":
        _raw = _sys.stdin.read()
        _kwargs = _json.loads(_raw)
        _t0 = _time.perf_counter()
        _result = {function_name}(**_kwargs)
        _elapsed_ms = (_time.perf_counter() - _t0) * 1000.0
        _sys.stdout.write(
            _json.dumps({{"output": _result, "execution_time_ms": _elapsed_ms}})
        )
""")


class Executor:
    """
    Runs an arbitrary Python function in an isolated subprocess.

    Sandboxing approach
    -------------------
    * Subprocess isolation — user code cannot affect the parent process.
    * Hard wall-clock timeout via ``subprocess.run(timeout=...)``.
    * Temp file is always cleaned up, even on error.
    """

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self._timeout = timeout_seconds

    def run(
        self,
        code: str,
        function_name: str,
        kwargs: dict[str, Any],
    ) -> ExecutionResult:
        """
        Execute *function_name*(**kwargs*) defined in *code*.

        Returns an :class:`ExecutionResult` regardless of success or failure —
        never raises.
        """
        script = (
            _PREAMBLE
            + code
            + _RUNNER_TEMPLATE.format(function_name=function_name)
        )
        stdin_payload = json.dumps(kwargs)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                delete=False,
                encoding="utf-8",
            ) as tmp:
                tmp.write(script)
                tmp_path = Path(tmp.name)

            proc = subprocess.run(
                [sys.executable, str(tmp_path)],
                input=stdin_payload,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                success=False,
                output=None,
                stdout="",
                stderr="",
                execution_time_ms=self._timeout * 1000.0,
                error="Execution timed out",
                timed_out=True,
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        if proc.returncode != 0:
            return ExecutionResult(
                success=False,
                output=None,
                stdout=proc.stdout,
                stderr=proc.stderr,
                execution_time_ms=0.0,
                error=(proc.stderr.strip() or f"Process exited with code {proc.returncode}"),
            )

        try:
            data = json.loads(proc.stdout)
            return ExecutionResult(
                success=True,
                output=data["output"],
                stdout=proc.stdout,
                stderr=proc.stderr,
                execution_time_ms=float(data["execution_time_ms"]),
            )
        except (json.JSONDecodeError, KeyError) as exc:
            return ExecutionResult(
                success=False,
                output=None,
                stdout=proc.stdout,
                stderr=proc.stderr,
                execution_time_ms=0.0,
                error=f"Failed to parse executor output: {exc}",
            )
