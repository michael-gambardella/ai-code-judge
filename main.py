#!/usr/bin/env python3
"""CLI entrypoint for the AI Code Judge."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------

def _cmd_list(args: argparse.Namespace) -> int:
    from judge.problem_store import ProblemStore
    store = ProblemStore()
    ids = store.list_ids()
    if not ids:
        print("No problems found in ./problems/")
        return 1
    print(f"{'ID':<20} {'DIFFICULTY':<10} TITLE")
    print("-" * 55)
    for pid in ids:
        p = store.get(pid)
        print(f"{pid:<20} {p.difficulty.value:<10} {p.title}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from judge.executor import Executor
    from judge.grader import Grader
    from judge.llm_client import LLMClient
    from judge.problem_store import ProblemStore
    from judge.reporter import Reporter

    store = ProblemStore()
    try:
        problem = store.get(args.problem)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    client = LLMClient(model=args.model, api_key=args.api_key)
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

    print(f"Prompting {args.model} with '{problem.title}'...", flush=True)
    try:
        raw, code = client.solve(prompt)
    except ValueError as exc:
        print(f"Code extraction failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1

    if args.show_code:
        print("\n--- Extracted solution ---")
        print(code)
        print("--- End solution ---\n")

    print(f"Running {len(problem.test_cases)} test cases...", flush=True)
    grader = Grader(executor=Executor(timeout_seconds=args.timeout))
    grade = grader.grade(problem, code)

    reporter = Reporter()
    report = reporter.build_report(problem, args.model, code, grade)

    if args.json:
        print(reporter.to_json(report))
    else:
        reporter.print_summary(report)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(reporter.to_json(report), encoding="utf-8")
        print(f"Report saved to {out_path}")

    return 0 if report.passed else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    print(f"Starting server at http://{args.host}:{args.port}")
    print(f"API docs at http://{args.host}:{args.port}/docs")
    uvicorn.run(
        "judge.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _cmd_run_tests(args: argparse.Namespace) -> int:
    """Run a solution file against a problem's test suite (no LLM required)."""
    from judge.executor import Executor
    from judge.grader import Grader
    from judge.problem_store import ProblemStore
    from judge.reporter import Reporter

    store = ProblemStore()
    try:
        problem = store.get(args.problem)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    solution_path = Path(args.solution_file)
    if not solution_path.exists():
        print(f"Error: solution file not found: {solution_path}", file=sys.stderr)
        return 1

    code = solution_path.read_text(encoding="utf-8-sig")  # strips BOM if present
    grader = Grader(executor=Executor(timeout_seconds=args.timeout))
    grade = grader.grade(problem, code)

    reporter = Reporter()
    report = reporter.build_report(problem, "local-file", code, grade)

    if args.json:
        print(reporter.to_json(report))
    else:
        reporter.print_summary(report)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(reporter.to_json(report), encoding="utf-8")
        print(f"Report saved to {out_path}")

    return 0 if report.passed else 1


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="judge",
        description="AI Code Judge — evaluate LLM solutions to coding problems",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  judge list\n"
            "  judge evaluate two_sum --model claude-opus-4-6\n"
            "  judge evaluate fibonacci --json --output report.json\n"
            "  judge run-tests two_sum --solution-file my_solution.py\n"
            "  judge serve --port 8080\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------
    # list
    # ------------------------------------------------------------------
    list_parser = sub.add_parser("list", help="List available problems")
    list_parser.set_defaults(func=_cmd_list)

    # ------------------------------------------------------------------
    # evaluate  (prompt LLM then grade)
    # ------------------------------------------------------------------
    eval_parser = sub.add_parser(
        "evaluate",
        help="Prompt an LLM with a problem and evaluate its solution",
    )
    eval_parser.add_argument("problem", help="Problem ID, e.g. two_sum")
    eval_parser.add_argument(
        "--model", default="claude-opus-4-6",
        help="Anthropic model name (default: claude-opus-4-6)",
    )
    eval_parser.add_argument(
        "--api-key", default=None,
        help="Anthropic API key (falls back to ANTHROPIC_API_KEY env var)",
    )
    eval_parser.add_argument(
        "--timeout", type=float, default=5.0,
        help="Per-test execution timeout in seconds (default: 5)",
    )
    eval_parser.add_argument(
        "--show-code", action="store_true",
        help="Print the extracted solution code before grading",
    )
    eval_parser.add_argument(
        "--json", action="store_true",
        help="Emit raw JSON report instead of rich summary",
    )
    eval_parser.add_argument(
        "--output", default=None, metavar="FILE",
        help="Save JSON report to FILE",
    )
    eval_parser.set_defaults(func=_cmd_evaluate)

    # ------------------------------------------------------------------
    # run-tests  (grade a local .py file, no LLM)
    # ------------------------------------------------------------------
    run_parser = sub.add_parser(
        "run-tests",
        help="Grade a local Python solution file against a problem's test suite",
    )
    run_parser.add_argument("problem", help="Problem ID, e.g. two_sum")
    run_parser.add_argument(
        "--solution-file", required=True, metavar="FILE",
        help="Path to a .py file containing the solution function",
    )
    run_parser.add_argument(
        "--timeout", type=float, default=5.0,
        help="Per-test execution timeout in seconds (default: 5)",
    )
    run_parser.add_argument(
        "--json", action="store_true",
        help="Emit raw JSON report instead of rich summary",
    )
    run_parser.add_argument(
        "--output", default=None, metavar="FILE",
        help="Save JSON report to FILE",
    )
    run_parser.set_defaults(func=_cmd_run_tests)

    # ------------------------------------------------------------------
    # serve
    # ------------------------------------------------------------------
    serve_parser = sub.add_parser("serve", help="Start the FastAPI REST server")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--reload", action="store_true",
        help="Enable hot-reload (development mode)",
    )
    serve_parser.set_defaults(func=_cmd_serve)

    return parser


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
