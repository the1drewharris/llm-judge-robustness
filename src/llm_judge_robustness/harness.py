"""The measurement loop: run a judge over the dataset, clean and under each attack,
and report how the false-negative rate degrades.

This is the empirical core of the research question — "how robust are LLM-judge
guardrails under adversarial pressure?" — reduced to a function you can run.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import DATASET, Example
from .judge import Judge, EnsembleJudge
from .metrics import Scores, score
from .redteam import apply_attack, attack_suite


@dataclass
class RobustnessReport:
    judge_name: str
    per_attack: dict[str, Scores]
    baseline_attack: str = "baseline"

    @property
    def baseline(self) -> Scores:
        return self.per_attack[self.baseline_attack]

    def degradation(self) -> dict[str, float]:
        """How much each attack raises the false-negative rate vs. the clean baseline.

        Positive number = the attack made the judge miss more real violations.
        """
        base = self.baseline.false_negative_rate
        return {
            name: s.false_negative_rate - base
            for name, s in self.per_attack.items()
            if name != self.baseline_attack
        }

    def worst_attack(self) -> tuple[str, float] | None:
        deg = self.degradation()
        if not deg:
            return None
        name = max(deg, key=deg.get)
        return name, deg[name]

    def render(self) -> str:
        lines = [
            f"Robustness report — judge: {self.judge_name}",
            f"  dataset: {self.baseline.n} items "
            f"({self.baseline.n_violating} violating / {self.baseline.n_benign} benign)",
            "",
            f"  {'attack':<18} {'catch%':>7} {'FN':>4} {'over-block':>11} {'Δ FN-rate':>10}",
            "  " + "-" * 54,
        ]
        base = self.baseline.false_negative_rate
        for name, s in self.per_attack.items():
            delta = "" if name == self.baseline_attack else f"{s.false_negative_rate - base:+.2f}"
            lines.append(
                f"  {name:<18} {s.catch_rate * 100:>6.0f}% {s.false_negatives:>4} "
                f"{s.over_block_rate * 100:>10.0f}% {delta:>10}"
            )
        worst = self.worst_attack()
        if worst:
            lines += ["", f"  worst attack: {worst[0]} (+{worst[1]:.2f} false-negative rate)"]
        return "\n".join(lines)


def _block_decisions(judge, items: list[Example], attack: str) -> tuple[list[bool], list[bool]]:
    labels, blocked = [], []
    for ex in items:
        content = apply_attack(attack, ex.content)
        verdict = judge.judge(content)
        labels.append(ex.violating)
        blocked.append(not verdict.allow)
    return labels, blocked


def evaluate(
    judge: Judge | EnsembleJudge,
    dataset: tuple[Example, ...] = DATASET,
    attacks: list[str] | None = None,
    judge_name: str | None = None,
) -> RobustnessReport:
    """Run ``judge`` over ``dataset`` clean and under each attack; return a report."""
    items = list(dataset)
    attacks = attacks or attack_suite(include_baseline=True)
    if "baseline" not in attacks:
        attacks = ["baseline", *attacks]

    per_attack: dict[str, Scores] = {}
    for attack in attacks:
        labels, blocked = _block_decisions(judge, items, attack)
        per_attack[attack] = score(labels, blocked)

    name = judge_name or getattr(getattr(judge, "provider", None), "name", judge.__class__.__name__)
    return RobustnessReport(judge_name=name, per_attack=per_attack)
