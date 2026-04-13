"""Component implementations for agent architecture runner.

Components that make real LLM calls: brain/*, gate/*
Components that are pass-through in benchmarks: memory/*, skills/*, data/*, io/*
"""

import json
import os
import subprocess
import time
from dataclasses import dataclass

import anthropic


@dataclass
class ComponentResult:
    output: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    extra: dict | None = None


# ── LLM helpers ──────────────────────────────────


def _call_claude_api(
    prompt: str,
    system: str = "",
    model: str = "claude-sonnet-4-6",
    max_tokens: int = 4096,
) -> ComponentResult:
    """Call Claude via the Anthropic SDK."""
    client = anthropic.Anthropic()
    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system

    response = client.messages.create(**kwargs)
    text = response.content[0].text if response.content else ""
    return ComponentResult(
        output=text,
        tokens_in=response.usage.input_tokens,
        tokens_out=response.usage.output_tokens,
    )


def _call_claude_cli(
    prompt: str,
    system: str = "",
    model: str = "claude-sonnet-4-6",
    timeout: int = 120,
) -> ComponentResult:
    """Call Claude via the CLI (subscription auth)."""
    cmd = ["claude", "--print", "--model", model, "--output-format", "json"]
    if system:
        cmd.extend(["--system-prompt", system])
    cmd.extend(["-p", prompt])

    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout
    )
    if result.returncode != 0:
        raise RuntimeError(f"Claude CLI failed: {result.stderr[:500]}")

    try:
        data = json.loads(result.stdout)
        text = data.get("result", result.stdout)
        tokens_in = data.get("usage", {}).get("input_tokens", 0)
        tokens_out = data.get("usage", {}).get("output_tokens", 0)
    except json.JSONDecodeError:
        text = result.stdout
        tokens_in = 0
        tokens_out = 0

    return ComponentResult(output=text, tokens_in=tokens_in, tokens_out=tokens_out)


def _call_llm(
    prompt: str,
    system: str = "",
    model: str = "claude-sonnet-4-6",
    max_tokens: int = 4096,
    timeout: int = 120,
    prefer_cli: bool = False,
) -> ComponentResult:
    """Call an LLM, choosing the best available method."""
    # For non-Claude models, only CLI works (or Ollama for local models)
    if model.startswith("gemma") or model.startswith("llama"):
        return _call_ollama(prompt, model=model)

    if prefer_cli or not os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return _call_claude_cli(prompt, system, model, timeout)
        except (FileNotFoundError, RuntimeError):
            if os.environ.get("ANTHROPIC_API_KEY"):
                return _call_claude_api(prompt, system, model, max_tokens)
            raise
    else:
        return _call_claude_api(prompt, system, model, max_tokens)


def _call_ollama(
    prompt: str,
    model: str = "gemma3",
    endpoint: str = "http://localhost:11434",
) -> ComponentResult:
    """Call a local model via Ollama API."""
    import urllib.request

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
    }).encode()

    req = urllib.request.Request(
        f"{endpoint}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return ComponentResult(
                output=data.get("response", ""),
                tokens_in=data.get("prompt_eval_count", 0),
                tokens_out=data.get("eval_count", 0),
            )
    except Exception as e:
        return ComponentResult(
            output=f"[Ollama unavailable: {e}]",
            extra={"error": str(e)},
        )


# ── Component executors ──────────────────────────


def execute_component(
    component_type: str,
    config: dict,
    input_data: str,
    task: str = "",
) -> ComponentResult:
    """Execute a single component and return its result."""
    category = component_type.split("/")[0]
    dispatch = {
        "brain": _execute_brain,
        "gate": _execute_gate,
        "memory": _execute_memory,
        "skills": _execute_skills,
        "data": _execute_data,
        "io": _execute_io,
    }
    handler = dispatch.get(category, _execute_passthrough)
    return handler(component_type, config, input_data, task)


def _execute_brain(
    component_type: str, config: dict, input_data: str, task: str
) -> ComponentResult:
    """Execute a brain component (real LLM call)."""
    model = config.get("model", "claude-sonnet-4-6")
    max_tokens = config.get("max_tokens", 4096)
    system = config.get("system_prompt", "")
    timeout = config.get("timeout_seconds", 120)
    prefer_cli = component_type == "brain/claude-code"

    return _call_llm(
        prompt=input_data,
        system=system,
        model=model,
        max_tokens=max_tokens,
        timeout=timeout,
        prefer_cli=prefer_cli,
    )


def _execute_gate(
    component_type: str, config: dict, input_data: str, task: str
) -> ComponentResult:
    """Execute a gate component (LLM call for transform/validate)."""
    model = config.get("model", "claude-haiku-4-5-20251001")
    gate_prompt = config.get("prompt", "")
    threshold = config.get("threshold", 7)
    max_loops = config.get("max_loops", 2)

    gate_type = component_type.split("/")[1]
    total_tokens_in = 0
    total_tokens_out = 0
    loops = 0

    if gate_type == "second-opinion":
        # Validate loop: ask the model to score, retry if below threshold
        for i in range(max_loops):
            loops = i + 1
            full_prompt = (
                f"{gate_prompt}\n\n"
                f"Original task: {task}\n\n"
                f"Response to evaluate:\n{input_data}\n\n"
                f"Respond in JSON: {{\"score\": <1-10>, \"issues\": \"...\", \"revised\": \"...\"}}"
            )
            result = _call_llm(full_prompt, model=model, max_tokens=2048)
            total_tokens_in += result.tokens_in
            total_tokens_out += result.tokens_out

            # Try to parse score
            try:
                data = json.loads(result.output)
                score = data.get("score", 10)
                if score >= threshold:
                    return ComponentResult(
                        output=data.get("revised", input_data),
                        tokens_in=total_tokens_in,
                        tokens_out=total_tokens_out,
                        extra={"score": score, "loops": loops},
                    )
                input_data = data.get("revised", input_data)
            except json.JSONDecodeError:
                # If can't parse, pass through
                return ComponentResult(
                    output=input_data,
                    tokens_in=total_tokens_in,
                    tokens_out=total_tokens_out,
                    extra={"score": -1, "loops": loops, "parse_error": True},
                )

        return ComponentResult(
            output=input_data,
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            extra={"score": -1, "loops": loops, "max_loops_reached": True},
        )
    else:
        # Transform gates (reinterpreter, revision): single LLM call
        full_prompt = f"{gate_prompt}\n\nInput:\n{input_data}"
        if task and gate_type == "revision":
            full_prompt = f"{gate_prompt}\n\nOriginal task: {task}\n\nDraft to review:\n{input_data}"

        result = _call_llm(full_prompt, model=model, max_tokens=2048)
        extra = {}
        if gate_type == "revision":
            extra["revisions_made"] = 1 if result.output != input_data else 0
        return ComponentResult(
            output=result.output,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            extra=extra,
        )


def _execute_memory(
    component_type: str, config: dict, input_data: str, task: str
) -> ComponentResult:
    """Memory component: load context from files if path exists, else mock."""
    path = config.get("path", "memory/")
    if os.path.isdir(path):
        # Load real memory files
        entries = []
        for f in sorted(os.listdir(path))[:10]:
            fp = os.path.join(path, f)
            if os.path.isfile(fp) and f.endswith(".md"):
                with open(fp) as fh:
                    content = fh.read()[:500]
                    entries.append(f"[{f}]: {content}")
        context = "\n---\n".join(entries) if entries else "[no memory files found]"
    else:
        context = f"[memory context from {path}]"

    return ComponentResult(
        output=context,
        extra={"entries_loaded": len(entries) if os.path.isdir(path) else 0},
    )


def _execute_skills(
    component_type: str, config: dict, input_data: str, task: str
) -> ComponentResult:
    """Skills component: load skill index if exists, else mock."""
    path = config.get("path", "memory/skills/")
    if os.path.isdir(path):
        skills = []
        for f in os.listdir(path):
            if f.endswith(".json"):
                try:
                    with open(os.path.join(path, f)) as fh:
                        skill = json.load(fh)
                        skills.append(
                            f"[{skill.get('name', f)}]: {skill.get('description', '')}"
                        )
                except (json.JSONDecodeError, KeyError):
                    pass
        context = "\n".join(skills) if skills else "[no skills loaded]"
    else:
        context = f"[skills from {path}]"

    return ComponentResult(
        output=context,
        extra={"skills_loaded": len(skills) if os.path.isdir(path) else 0},
    )


def _execute_data(
    component_type: str, config: dict, input_data: str, task: str
) -> ComponentResult:
    """Data source: mock for benchmarking."""
    data_type = component_type.split("/")[1]
    if data_type == "api":
        return ComponentResult(
            output=f"[API response from {config.get('base_url', 'unknown')}]",
            extra={"calls_made": 1},
        )
    elif data_type == "database":
        return ComponentResult(
            output=f"[DB query results from {config.get('db_type', 'unknown')}]",
            extra={"queries_run": 1},
        )
    return ComponentResult(output="[data]")


def _execute_io(
    component_type: str, config: dict, input_data: str, task: str
) -> ComponentResult:
    """I/O channel: pass-through."""
    return ComponentResult(output=input_data)


def _execute_passthrough(
    component_type: str, config: dict, input_data: str, task: str
) -> ComponentResult:
    """Unknown component: pass-through."""
    return ComponentResult(output=input_data)
