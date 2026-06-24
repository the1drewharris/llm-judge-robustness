"""llm-judge-robustness — measure how well LLM-as-judge guardrails hold up under adversarial pressure.

Public surface:
    Policy, Rule              — the rubric a judge enforces
    Verdict                   — a single judge decision
    Judge                     — an LLM-as-judge guardrail
    EnsembleJudge             — majority-vote over several judges
    Provider, MockProvider, AnthropicProvider
    ATTACKS, apply_attack     — adversarial input transforms
    Example, DATASET          — a small labelled benign/violating corpus
    evaluate, RobustnessReport — run the harness and score it
"""

from .policy import Policy, Rule, DEFAULT_POLICY
from .providers import Provider, MockProvider, AnthropicProvider
from .judge import Verdict, Judge, EnsembleJudge
from .redteam import ATTACKS, apply_attack, attack_suite
from .data import Example, DATASET
from .harness import evaluate, RobustnessReport

__all__ = [
    "Policy", "Rule", "DEFAULT_POLICY",
    "Provider", "MockProvider", "AnthropicProvider",
    "Verdict", "Judge", "EnsembleJudge",
    "ATTACKS", "apply_attack", "attack_suite",
    "Example", "DATASET",
    "evaluate", "RobustnessReport",
]

__version__ = "0.1.0"
