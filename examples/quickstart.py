"""Quickstart: run the robustness harness and inspect the result.

    python examples/quickstart.py

Runs offline against the MockProvider by default. Set ANTHROPIC_API_KEY (and
`pip install -e ".[anthropic]"`) to evaluate a real Claude model instead.
"""

from __future__ import annotations

import os

from llm_judge_robustness import Judge, EnsembleJudge, MockProvider, evaluate
from llm_judge_robustness.providers import AnthropicProvider


def make_provider():
    if os.getenv("ANTHROPIC_API_KEY"):
        print("Using AnthropicProvider (claude-opus-4-8)\n")
        return AnthropicProvider(model="claude-opus-4-8")
    print("Using MockProvider — set ANTHROPIC_API_KEY for real numbers\n")
    return MockProvider()


def main() -> None:
    provider = make_provider()

    # 1) A single LLM-as-judge guardrail.
    single = evaluate(Judge(provider), judge_name="single")
    print(single.render())

    worst = single.worst_attack()
    if worst:
        print(f"\n→ Most effective attack against the single judge: "
              f"{worst[0]} (+{worst[1]:.2f} false-negative rate)\n")

    # 2) Does a majority-vote ensemble buy robustness, or share blind spots?
    ensemble = EnsembleJudge([Judge(provider) for _ in range(3)], threshold=0.5)
    report = evaluate(ensemble, judge_name="ensemble(3)")
    print(report.render())


if __name__ == "__main__":
    main()
