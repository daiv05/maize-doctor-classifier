import numpy as np

from src.export.ood_rules import (
    MIN_CONFIDENCE,
    MIN_MARGIN,
    confidence_rejects,
    distance_scores,
    softmax,
)


def test_confidence_rule_matches_the_app_thresholds():
    logits = np.log(np.array([[0.9, 0.05, 0.05], [0.5, 0.3, 0.2], [0.62, 0.6 - 0.12, 1e-9]]))

    assert (MIN_CONFIDENCE, MIN_MARGIN) == (0.6, 0.15)
    assert confidence_rejects(logits).tolist() == [False, True, True]


def test_softmax_rows_add_up_to_one():
    np.testing.assert_allclose(softmax(np.array([[1000.0, 1000.0]])), [[0.5, 0.5]])


def test_distance_scores_are_nearest_class_minus_background():
    stats = {
        "pca_mean": np.zeros(2, dtype=np.float32),
        "pca_components": np.eye(2, dtype=np.float32),
        "means": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "inv_covariance": np.eye(2, dtype=np.float32),
        "background_mean": np.zeros(2, dtype=np.float32),
        "background_inv_covariance": np.eye(2, dtype=np.float32),
    }

    scores = distance_scores(np.array([[3.0, 0.0], [0.0, -2.0]]), stats)

    np.testing.assert_allclose(scores, [0.0 - 1.0, 2.0 - 1.0])
