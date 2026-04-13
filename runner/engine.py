#!/usr/bin/env python3
"""Agent Architecture Runner — execute tasks through blueprint graphs.

Usage:
    python -m runner.engine blueprints/banking-agent-v1.json --task "Generate a GTM report"
    python -m runner.engine blueprints/banking-agent-v1.json --benchmark benchmarks/banking-gtm.yaml
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from .components import execute_component
from .judge import score_output
from .metrics import MetricsCollector, RunMetrics


def load_blueprint(path: str) -> dict:
    """Load a blueprint JSON file exported from the designer."""
    with open(path) as f:
        return json.load(f)


def load_benchmark(path: str) -> dict:
    """Load a benchmark YAML file with task + rubric."""
    with open(path) as f:
        return yaml.safe_load(f)


def build_graph(blueprint: dict) -> tuple[dict, dict, list]:
    """
    Build an execution graph from a blueprint.

    Returns:
        components: {id: {type, config, label}}
        adjacency: {id: [target_ids]}  (forward edges)
        reverse: {id: [source_ids]}    (backward edges)
    """
    components = {}
    for comp in blueprint.get("components", []):
        cid = comp["id"]
        components[cid] = {
            "type": comp["type"],
            "config": comp.get("config", {}),
            "label": comp.get("label", cid),
            "node_id": comp.get("node_id"),
        }

    # Build adjacency lists
    adjacency = {cid: [] for cid in components}
    reverse = {cid: [] for cid in components}

    for conn in blueprint.get("connections", []):
        src = conn["from"]
        dst = conn["to"]
        if src in adjacency and dst in adjacency:
            adjacency[src].append(dst)
            reverse[dst].append(src)

    return components, adjacency, reverse


def topological_sort(components: dict, adjacency: dict, reverse: dict) -> list[str]:
    """Topological sort of the component graph (Kahn's algorithm)."""
    in_degree = {cid: len(reverse[cid]) for cid in components}
    queue = [cid for cid, deg in in_degree.items() if deg == 0]
    order = []

    while queue:
        # Process nodes with no remaining dependencies
        node = queue.pop(0)
        order.append(node)
        for neighbor in adjacency.get(node, []):
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if len(order) != len(components):
        # Cycle detected — fall back to input order
        remaining = [c for c in components if c not in order]
        order.extend(remaining)

    return order


def run_blueprint(
    blueprint: dict,
    task: str,
    rubric: list[str] | None = None,
    expected: str | None = None,
    judge_model: str = "claude-sonnet-4-6",
    verbose: bool = False,
) -> RunMetrics:
    """Execute a task through a blueprint and collect metrics."""
    bp_info = blueprint.get("blueprint", {})
    name = bp_info.get("name", "unknown")
    version = bp_info.get("version", 0)

    if verbose:
        print(f"\n{'='*60}")
        print(f"Running: {name} v{version}")
        print(f"Task: {task[:80]}...")
        print(f"{'='*60}")

    components, adjacency, reverse = build_graph(blueprint)
    exec_order = topological_sort(components, adjacency, reverse)

    collector = MetricsCollector()
    collector.start_run()

    # Data flowing through the graph
    node_outputs: dict[str, str] = {}
    final_output = ""

    for cid in exec_order:
        comp = components[cid]
        comp_type = comp["type"]
        comp_config = comp["config"]
        category = comp_type.split("/")[0]

        # Determine input: concatenate outputs from all source nodes
        sources = reverse.get(cid, [])
        if sources:
            input_parts = [node_outputs[s] for s in sources if s in node_outputs]
            input_data = "\n\n".join(input_parts) if input_parts else task
        elif category == "io":
            # I/O input nodes get the task directly
            input_data = task
        else:
            input_data = task

        if verbose:
            print(f"\n  [{comp['label']}] ({comp_type})")
            print(f"    Input: {input_data[:100]}...")

        # Execute with metrics
        start = collector.start_component(cid, comp_type)
        try:
            result = execute_component(comp_type, comp_config, input_data, task)
            collector.end_component(
                cid, start,
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                extra=result.extra,
            )
            node_outputs[cid] = result.output
        except Exception as e:
            collector.end_component(cid, start, extra={"error": str(e)})
            node_outputs[cid] = f"[ERROR: {e}]"
            if verbose:
                print(f"    ERROR: {e}")

        if verbose:
            output_preview = node_outputs[cid][:100]
            print(f"    Output: {output_preview}...")

        # Track the final output (last node with no outgoing edges)
        if not adjacency.get(cid):
            final_output = node_outputs[cid]

    elapsed = collector.elapsed_ms()

    # If no terminal node found, use the last executed node's output
    if not final_output and node_outputs:
        final_output = list(node_outputs.values())[-1]

    # Score with judge
    task_completed = bool(final_output and "[ERROR" not in final_output)
    correctness_score = 0.0
    correctness_reasoning = ""

    if task_completed and (rubric or expected):
        if verbose:
            print(f"\n  [Judge] Scoring output...")
        correctness_score, correctness_reasoning = score_output(
            task=task,
            output=final_output,
            rubric=rubric,
            expected=expected,
            model=judge_model,
        )
        if verbose:
            print(f"    Score: {correctness_score}/10")
            print(f"    Reasoning: {correctness_reasoning[:100]}...")

    # Aggregate metrics
    total_in = sum(cm.tokens_in for cm in collector.components.values())
    total_out = sum(cm.tokens_out for cm in collector.components.values())

    return RunMetrics(
        blueprint_name=name,
        blueprint_version=version,
        task=task,
        timestamp=datetime.now().isoformat(),
        time_to_completion_ms=elapsed,
        total_tokens=total_in + total_out,
        tokens_in=total_in,
        tokens_out=total_out,
        task_completed=task_completed,
        task_correctness_score=correctness_score,
        task_correctness_reasoning=correctness_reasoning,
        component_metrics=collector.components,
        output=final_output,
    )


def main():
    parser = argparse.ArgumentParser(description="Run a task through an agent blueprint")
    parser.add_argument("blueprint", help="Path to blueprint JSON file")
    parser.add_argument("--task", "-t", help="Task to execute")
    parser.add_argument("--benchmark", "-b", help="Path to benchmark YAML with task + rubric")
    parser.add_argument("--judge-model", default="claude-sonnet-4-6", help="Model for quality scoring")
    parser.add_argument("--output", "-o", help="Output results file path")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print execution details")
    args = parser.parse_args()

    if not args.task and not args.benchmark:
        parser.error("Provide --task or --benchmark")

    blueprint = load_blueprint(args.blueprint)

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

    result = run_blueprint(
        blueprint=blueprint,
        task=task,
        rubric=rubric,
        expected=expected,
        judge_model=args.judge_model,
        verbose=args.verbose,
    )

    # Save results
    result_dict = result.to_dict()
    if args.output:
        out_path = args.output
    else:
        os.makedirs("results", exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d-%H%M")
        bp_name = blueprint.get("blueprint", {}).get("name", "unknown")
        bp_ver = blueprint.get("blueprint", {}).get("version", 0)
        out_path = f"results/{ts}-{bp_name}-v{bp_ver}.json"

    with open(out_path, "w") as f:
        json.dump(result_dict, f, indent=2)

    print(f"\nResults saved to: {out_path}")
    print(f"  Time: {result.time_to_completion_ms:.0f}ms")
    print(f"  Tokens: {result.total_tokens} ({result.tokens_in} in + {result.tokens_out} out)")
    print(f"  Completed: {result.task_completed}")
    if result.task_correctness_score > 0:
        print(f"  Correctness: {result.task_correctness_score}/10")


if __name__ == "__main__":
    main()
