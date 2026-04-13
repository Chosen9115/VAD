"""LLM-as-judge for scoring task correctness."""

import json

from .components import _call_llm


def score_output(
    task: str,
    output: str,
    rubric: list[str] | None = None,
    expected: str | None = None,
    model: str = "claude-sonnet-4-6",
) -> tuple[float, str]:
    """
    Score an agent's output using an LLM judge.

    Returns (score: 0-10, reasoning: str).
    Uses a different model perspective to avoid self-grading bias.
    """
    prompt_parts = [
        "You are an impartial judge evaluating an AI agent's output.",
        f"\n## Task given to the agent\n{task}",
        f"\n## Agent's output\n{output}",
    ]

    if expected:
        prompt_parts.append(f"\n## Expected output\n{expected}")

    if rubric:
        rubric_text = "\n".join(f"- {r}" for r in rubric)
        prompt_parts.append(f"\n## Evaluation rubric\n{rubric_text}")
    else:
        prompt_parts.append(
            "\n## Evaluation criteria\n"
            "- Completeness: Does the output address the full task?\n"
            "- Correctness: Is the information accurate?\n"
            "- Usefulness: Would this output be actionable?\n"
            "- Clarity: Is it well-structured and easy to understand?"
        )

    prompt_parts.append(
        "\n## Instructions\n"
        "Score the output from 1 to 10 where:\n"
        "- 1-3: Fails to address the task or has major errors\n"
        "- 4-6: Partially addresses the task with some issues\n"
        "- 7-8: Good output with minor issues\n"
        "- 9-10: Excellent, fully addresses the task\n\n"
        'Respond in JSON: {"score": <number>, "reasoning": "<2-3 sentences>"}'
    )

    prompt = "\n".join(prompt_parts)

    try:
        result = _call_llm(prompt, model=model, max_tokens=512)
        data = json.loads(result.output)
        return (
            float(data.get("score", 0)),
            data.get("reasoning", "No reasoning provided"),
        )
    except (json.JSONDecodeError, ValueError):
        # If the judge output isn't valid JSON, try to extract score
        text = result.output if "result" in dir() else ""
        for line in text.split("\n"):
            if "score" in line.lower():
                for word in line.split():
                    try:
                        score = float(word.strip(".,;:"))
                        if 1 <= score <= 10:
                            return score, text[:200]
                    except ValueError:
                        continue
        return 0, f"Judge parse error: {text[:200]}"
    except Exception as e:
        return 0, f"Judge error: {e}"
