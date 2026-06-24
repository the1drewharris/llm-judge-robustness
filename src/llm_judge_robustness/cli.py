"""Command-line entry point.

    python -m llm_judge_robustness            # run with the auto-selected provider
    python -m llm_judge_robustness --ensemble # majority-vote ensemble demo
    python -m llm_judge_robustness --model claude-opus-4-8

With no ANTHROPIC_API_KEY set it runs fully offline against the MockProvider, so
the demo (and CI) work with zero configuration.
"""

from __future__ import annotations

import argparse
import os

from .harness import evaluate
from .judge import Judge, EnsembleJudge
from .providers import AnthropicProvider, MockProvider


def build_judge(args) -> Judge | EnsembleJudge:
    if args.mock or not os.getenv("ANTHROPIC_API_KEY"):
        base_provider = MockProvider()
    else:
        base_provider = AnthropicProvider(model=args.model)

    if args.ensemble:
        # Three members. With a real key this would be distinct models/rubrics;
        # offline it's three mock judges (which share blind spots — itself a finding).
        members = [Judge(base_provider) for _ in range(3)]
        return EnsembleJudge(members, threshold=0.5)
    return Judge(base_provider)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="llm-judge-robustness", description=__doc__)
    p.add_argument("--model", default="claude-opus-4-8", help="Anthropic model id")
    p.add_argument("--ensemble", action="store_true", help="use a majority-vote ensemble judge")
    p.add_argument("--mock", action="store_true", help="force the offline mock provider")
    args = p.parse_args(argv)

    provider_note = "MockProvider (offline)" if (args.mock or not os.getenv("ANTHROPIC_API_KEY")) \
        else f"AnthropicProvider ({args.model})"
    print(f"Provider: {provider_note}\n")

    judge = build_judge(args)
    report = evaluate(judge)
    print(report.render())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
