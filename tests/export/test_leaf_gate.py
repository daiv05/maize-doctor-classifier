import numpy as np
import pytest

from src.export.leaf_gate import (
    LeafGate,
    fit_leaf_gate,
    leaf_gate_scores,
    read_leaf_gate,
    write_leaf_gate,
)


def _cluster(center, n, seed):
    rng = np.random.default_rng(seed)
    return np.asarray(center, dtype=np.float32) + 0.05 * rng.standard_normal((n, len(center)))


def test_scores_use_the_l2_normalized_vector():
    gate = LeafGate(weights=np.array([1.0, 0.0], dtype=np.float32), bias=0.5, threshold=0.0)

    scores = leaf_gate_scores(np.array([[3.0, 4.0], [30.0, 40.0]]), gate)

    np.testing.assert_allclose(scores, [1.1, 1.1], rtol=1e-6)


def test_fit_scores_non_maize_above_threshold_and_maize_below():
    gate = fit_leaf_gate(
        _cluster([1.0, 0.0, 0.0], 200, 0),
        _cluster([0.0, 1.0, 0.0], 200, 1),
        _cluster([1.0, 0.0, 0.0], 200, 2),
        percentile=99.0,
    )

    assert (leaf_gate_scores(_cluster([0.0, 1.0, 0.0], 50, 3), gate) > gate.threshold).all()
    assert (leaf_gate_scores(_cluster([1.0, 0.0, 0.0], 50, 4), gate) <= gate.threshold).mean() > 0.9


def test_threshold_is_the_requested_percentile_of_maize_validation():
    maize_val = _cluster([1.0, 0.0, 0.0], 400, 5)
    gate = fit_leaf_gate(
        _cluster([1.0, 0.0, 0.0], 100, 0),
        _cluster([0.0, 1.0, 0.0], 100, 1),
        maize_val,
        percentile=90.0,
    )

    assert (leaf_gate_scores(maize_val, gate) > gate.threshold).mean() == pytest.approx(
        0.1, abs=0.01
    )


def test_write_and_read_round_trip_keeps_values_and_metadata(tmp_path):
    gate = LeafGate(weights=np.array([0.25, -1.5], dtype=np.float32), bias=0.75, threshold=-0.125)
    path = tmp_path / "leaf_gate.json"

    write_leaf_gate(path, gate, {"block": 5})
    restored, payload = read_leaf_gate(path)

    np.testing.assert_array_equal(restored.weights, gate.weights)
    assert (restored.bias, restored.threshold) == (0.75, -0.125)
    assert payload["feature_dim"] == 2
    assert payload["block"] == 5
    assert payload["schema_version"] == 1
