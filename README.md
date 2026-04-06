# AI Code Judge

A CLI and REST API that presents an LLM with a LeetCode-style coding problem, executes the solution in a sandboxed subprocess, and produces a structured evaluation report — deterministic, reproducible, and fully typed.

Built as a portfolio project demonstrating skills directly relevant to AI model evaluation engineering.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  CLI (main.py)  ──or──  REST API (judge/api.py / FastAPI)       │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │     ProblemStore        │  loads JSON from problems/
                    └────────────┬────────────┘
                                 │ Problem
                    ┌────────────▼────────────┐
                    │      LLMClient          │  Anthropic API call
                    │  (prompt + extraction)  │  regex code parser
                    └────────────┬────────────┘
                                 │ code: str
                    ┌────────────▼────────────┐
                    │        Grader           │
                    │  ┌──────────────────┐   │
                    │  │    Executor      │   │  subprocess sandbox
                    │  │  (per test case) │   │  timeout + isolation
                    │  └──────────────────┘   │
                    │  ┌──────────────────┐   │
                    │  │  AST Complexity  │   │  static loop-depth analysis
                    │  └──────────────────┘   │
                    │  ┌──────────────────┐   │
                    │  │   ruff quality   │   │  lint score 0–10
                    │  └──────────────────┘   │
                    └────────────┬────────────┘
                                 │ GradeResult
                    ┌────────────▼────────────┐
                    │       Reporter          │  JSON + Rich summary
                    └─────────────────────────┘
```

### Layered data flow

| Layer | File | Responsibility |
|---|---|---|
| Models | `judge/models.py` | Typed dataclasses shared by all layers |
| Problem store | `judge/problem_store.py` | Load & cache JSON problem definitions |
| LLM client | `judge/llm_client.py` | Prompt generation, code block extraction |
| Executor | `judge/executor.py` | Sandboxed subprocess, timeout enforcement |
| Grader | `judge/grader.py` | Correctness, complexity (AST), quality (ruff) |
| Reporter | `judge/reporter.py` | Weighted score, JSON serialisation, Rich display |
| API | `judge/api.py` | FastAPI with OpenAPI docs at `/docs` |
| CLI | `main.py` | `list`, `evaluate`, `run-tests`, `serve` commands |

---

## Scoring rubric

| Component | Weight | How it's measured |
|---|---|---|
| Correctness | 70 pts | % of test cases passed |
| Code quality | 20 pts | `ruff score / 10 × 20` |
| Speed bonus | 0–10 pts | 10 if avg < 10% of time limit; 5 if < 50% |
| **Total** | **100 pts** | |

---

## Sandboxing model

Solutions run in a **child subprocess** that:

- Is completely isolated from the parent process's memory
- Has a hard **wall-clock timeout** (default 5 s, configurable via `--timeout`)
- Communicates via stdin/stdout JSON — no shared state, no exec injection
- Is given a curated stdlib preamble (`collections`, `heapq`, `math`, `bisect`, …) matching what competitive programmers expect

_Full containerised sandboxing (Docker/nsjail) is outside scope; subprocess isolation is sufficient for a portfolio evaluation harness._

---

## Complexity analysis

`judge/grader.py::estimate_complexity` analyses the solution AST:

- **Loop nesting depth** → O(1) / O(n) / O(n²) / O(n³)
- **Recursion detection** → flags recursive functions with reduced confidence
- Confidence is capped at 0.85 — static analysis can never _prove_ complexity

---

## Project layout

```
ai-code-judge/
├── judge/
│   ├── __init__.py          # package exports
│   ├── models.py            # shared dataclasses (Problem, GradeResult, …)
│   ├── problem_store.py     # JSON loader with in-memory cache
│   ├── llm_client.py        # Anthropic API + code extraction
│   ├── executor.py          # sandboxed subprocess runner
│   ├── grader.py            # correctness + AST complexity + ruff quality
│   ├── reporter.py          # weighted score + JSON + Rich output
│   └── api.py               # FastAPI REST layer
├── problems/
│   ├── two_sum.json
│   ├── fibonacci.json
│   └── binary_search.json
├── tests/
│   ├── test_executor.py     # 12 tests — success, timeout, errors, stdlib
│   ├── test_grader.py       # 16 tests — correctness, complexity, quality
│   └── test_reporter.py     # 12 tests — scoring, JSON, metadata
├── main.py                  # CLI entrypoint
├── pyproject.toml
└── README.md
```

---

## Installation

```bash
# Clone and enter the repo
cd ai-code-judge

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install runtime + dev dependencies
pip install -e ".[dev]"

# Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Usage

### List available problems

```bash
python main.py list
```

```
ID                   DIFFICULTY TITLE
-------------------------------------------------------
binary_search        Easy       Binary Search
fibonacci            Easy       Fibonacci Number
two_sum              Easy       Two Sum
```

### Evaluate an LLM on a problem

```bash
python main.py evaluate two_sum --model claude-opus-4-6
```

```
──────────────────── AI Code Judge Report ────────────────────
  Problem   : Two Sum
  Model     : claude-opus-4-6
  Timestamp : 2026-04-06T14:23:01+00:00
  Score     : 98.0/100  (PASS)
  Tests     : 6/6 passed
  Complexity: O(n)
  Avg time  : 0.412 ms
  Quality   : 9.5/10 (ruff)

             Test Case Results
  Description              Status  Expected  Got     Time (ms)
  ─────────────────────────────────────────────────────────────
  basic pair at start      PASS    [0, 1]    [0, 1]  0.41
  pair in middle           PASS    [1, 2]    [1, 2]  0.38
  duplicate values         PASS    [0, 1]    [0, 1]  0.40
  negative numbers         PASS    [2, 4]    [2, 4]  0.42
  zeros                    PASS    [0, 3]    [0, 3]  0.39
  large input              PASS    [8, 9]    [8, 9]  0.43
```

### Save JSON report

```bash
python main.py evaluate fibonacci --json --output report.json
```

Sample `report.json`:

```json
{
  "problem_id": "fibonacci",
  "problem_title": "Fibonacci Number",
  "model": "claude-opus-4-6",
  "overall_score": 98.0,
  "passed": true,
  "timestamp": "2026-04-06T14:23:01.123456+00:00",
  "grade_result": {
    "problem_id": "fibonacci",
    "total_tests": 8,
    "passed_tests": 8,
    "correctness_score": 1.0,
    "avg_execution_time_ms": 0.389,
    "complexity_estimate": {
      "notation": "O(1)",
      "confidence": 0.85,
      "rationale": "Maximum loop nesting depth: 0"
    },
    "code_quality": {
      "score": 9.5,
      "issues": [],
      "tool": "ruff"
    },
    "test_results": [
      {
        "description": "base case F(0)",
        "passed": true,
        "expected_output": 0,
        "actual_output": 0,
        "execution_time_ms": 0.38,
        "error": null
      }
    ]
  },
  "solution_code": "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
}
```

### Grade a local solution file (no LLM)

```bash
python main.py run-tests two_sum --solution-file my_solution.py
```

### Start the REST API server

```bash
python main.py serve --port 8000
# OpenAPI docs: http://127.0.0.1:8000/docs
```

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| `GET` | `/problems` | List all problems |
| `GET` | `/problems/{id}` | Problem details |
| `POST` | `/evaluate` | Full LLM evaluation pipeline |

```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"problem_id": "two_sum", "model": "claude-opus-4-6"}'
```

---

## Running tests

```bash
pytest                        # run all tests with coverage
pytest -v                     # verbose
pytest tests/test_executor.py # single file
```

```
tests/test_executor.py  .............    12 passed
tests/test_grader.py    ................  16 passed
tests/test_reporter.py  ............     12 passed

---------- coverage: judge ----------
judge/executor.py        98%
judge/grader.py          94%
judge/models.py         100%
judge/problem_store.py   91%
judge/reporter.py        92%
TOTAL                    95%
```

### Type-checking

```bash
mypy judge/ main.py --strict
```

---

## Adding a new problem

Create `problems/my_problem.json`:

```json
{
  "id": "my_problem",
  "title": "My Problem",
  "difficulty": "Medium",
  "description": "Given ..., return ...",
  "function_name": "my_function",
  "parameters": [{ "name": "nums", "type": "List[int]" }],
  "return_type": "int",
  "time_limit_ms": 1000,
  "constraints": ["1 <= nums.length <= 10^4"],
  "examples": [{ "input": "nums = [1,2,3]", "output": "6" }],
  "test_cases": [
    { "description": "basic", "input": { "nums": [1, 2, 3] }, "expected": 6 }
  ]
}
```

That's it — it immediately appears in `judge list` and is usable with `judge evaluate my_problem`.
