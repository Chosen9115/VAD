#!/usr/bin/env python3
"""Compare multiple blueprint versions against the same task.

Usage:
    python -m runner.compare blueprints/banking-agent-v*.json --task "Generate GTM report"
    python -m runner.compare blueprints/banking-agent-v*.json --benchmark benchmarks/banking-gtm.yaml
"""

import argparse
import glob
import json
import os
from datetime import datetime

from .engine import load_benchmark, load_blueprint, run_blueprint


def compare_blueprints(
    blueprint_paths: list[str],
    task: str,
    rubric: list[str] | None = None,
    expected: str | None = None,
    judge_model: str = "claude-sonnet-4-6",
    verbose: bool = False,
) -> list[dict]:
    """Run the same task through multiple blueprints and collect results."""
    results = []

    for path in sorted(blueprint_paths):
        print(f"\n{'─'*60}")
        print(f"Blueprint: {os.path.basename(path)}")
        print(f"{'─'*60}")

        blueprint = load_blueprint(path)
        result = run_blueprint(
            blueprint=blueprint,
            task=task,
            rubric=rubric,
            expected=expected,
            judge_model=judge_model,
            verbose=verbose,
        )
        results.append(result.to_dict())

    return results


def print_comparison(results: list[dict]):
    """Print a comparison table of results."""
    if not results:
        return

    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}\n")

    # Header
    versions = [f"v{r['version']}" for r in results]
    header = f"{'Metric':<30}" + "".join(f"{v:>15}" for v in versions)
    print(header)
    print("─" * len(header))

    # Metrics rows
    metrics = [
        ("Time (ms)", "time_to_completion_ms", True),
        ("Tokens (total)", "total_tokens", True),
        ("Tokens (in)", "tokens_in", True),
        ("Tokens (out)", "tokens_out", True),
        ("Completed", "task_completed", False),
        ("Correctness (/10)", "task_correctness_score", False),
    ]

    for label, key, lower_better in metrics:
        values = [r["metrics"].get(key, "—") for r in results]
        row = f"{label:<30}"
        for v in values:
            if isinstance(v, float):
                row += f"{v:>15.1f}"
            elif isinstance(v, bool):
                row += f"{'Yes' if v else 'No':>15}"
            elif isinstance(v, int):
                row += f"{v:>15,}"
            else:
                row += f"{v!s:>15}"
        print(row)

    print()


def main():
    parser = argparse.ArgumentParser(description="Compare blueprint versions")
    parser.add_argument("blueprints", nargs="+", help="Blueprint JSON files (supports globs)")
    parser.add_argument("--task", "-t", help="Task to execute")
    parser.add_argument("--benchmark", "-b", help="Benchmark YAML with task + rubric")
    parser.add_argument("--judge-model", default="claude-sonnet-4-6")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    if not args.task and not args.benchmark:
        parser.error("Provide --task or --benchmark")

    # Expand globs
    paths = []
    for pattern in args.blueprints:
        expanded = glob.glob(pattern)
        paths.extend(expanded if expanded else [pattern])

    if not paths:
        parser.error("No blueprint files found")

    # Get task and rubric
    if args.benchmark:
        bench = load_benchmark(args.benchmark)
        task = bench.get("task", args.task or "")
        rubric = bench.get("rubric")
        expected = bench.get("expected")
    else:
        task = args.task
        rubric = None
        expected = None

    results = compare_blueprints(
        blueprint_paths=paths,
        task=task,
        rubric=rubric,
        expected=expected,
        judge_model=args.judge_model,
        verbose=args.verbose,
    )

    print_comparison(results)

    # Save combined results
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H%M")
    out_path = f"results/{ts}-comparison.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
