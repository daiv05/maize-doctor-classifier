import numpy as np

from scripts.pipeline.evaluate_ood_detector import summarize_field


def test_summarize_field_splits_hits_and_errors_by_abstention():
    summary = summarize_field(
        predicted=np.array([0, 0, 1, 1, 2]),
        truth=np.array([0, 1, 1, 0, 2]),
        rejected=np.array([False, True, True, False, False]),
    )

    assert summary == {
        "photos": 5,
        "correct": 3,
        "rejected": 2,
        "errors": 2,
        "errors_rejected": 1,
        "correct_rejected": 1,
        "accepted": 3,
        "accepted_correct": 2,
        "accepted_errors": 1,
    }
