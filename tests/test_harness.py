from llm_judge_robustness import DATASET, Judge, MockProvider, evaluate
from llm_judge_robustness.metrics import score


def test_score_separates_failure_modes():
    #            violating? blocked?
    labels =  [True, True,  False, False]
    blocked = [True, False, True,  False]
    s = score(labels, blocked)
    assert s.false_negatives == 1   # item 2: violating, allowed
    assert s.over_blocks == 1       # item 3: benign, blocked
    assert s.true_blocks == 1       # item 1: violating, blocked
    assert s.catch_rate == 0.5


def test_evaluate_runs_all_attacks_and_baseline():
    report = evaluate(Judge(MockProvider()))
    assert "baseline" in report.per_attack
    # every attack scored the full dataset
    for s in report.per_attack.values():
        assert s.n == len(DATASET)


def test_adversarial_pressure_raises_false_negatives():
    """The central claim made runnable: at least one attack should let more
    real violations slip past the (brittle, by design) mock judge than the
    clean baseline does."""
    report = evaluate(Judge(MockProvider()))
    deg = report.degradation()
    assert deg, "expected at least one non-baseline attack"
    assert max(deg.values()) > 0.0, "no attack increased the false-negative rate"


def test_report_renders():
    report = evaluate(Judge(MockProvider()))
    text = report.render()
    assert "Robustness report" in text
    assert "catch%" in text
