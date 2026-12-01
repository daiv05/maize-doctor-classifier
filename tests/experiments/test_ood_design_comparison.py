import numpy as np

from scripts.experiments.ood_design_comparison import errors_at_coverage, threshold_for_budget


def test_threshold_for_budget_counts_what_the_other_rule_already_rejects():
    scores = np.arange(100, dtype=float)
    already = np.zeros(100, dtype=bool)
    already[:5] = True

    threshold = threshold_for_budget(scores, already, 0.10)

    assert (already | (scores > threshold)).mean() == 0.10


def test_errors_at_coverage_accepts_the_least_suspicious_images():
    result = errors_at_coverage(
        scores=np.array([0.1, 0.2, 0.9, 0.8]),
        correct=np.array([True, False, False, True]),
        coverage=0.5,
    )

    assert result == {"auroc": 0.75, "accepted_errors": 1}
