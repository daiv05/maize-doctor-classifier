from pathlib import Path

import numpy as np
import pytest

from scripts.pipeline.train_leaf_gate import (
    list_negative_categories,
    split_reserved,
    unseen_category_rejection,
)


def test_split_reserved_is_disjoint_complete_and_deterministic():
    paths = [Path(f"{i:03d}.jpg") for i in range(50)]

    fit, reserved = split_reserved(paths, fraction=0.2, seed=42)
    again = split_reserved(list(reversed(paths)), fraction=0.2, seed=42)

    assert len(reserved) == 10
    assert sorted(fit + reserved) == paths
    assert (fit, reserved) == again


def test_list_negative_categories_reads_one_folder_per_category(tmp_path):
    for name in ("suelo", "macetas"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.jpg").write_bytes(b"x")
        (tmp_path / name / "notas.txt").write_text("x")

    categories = list_negative_categories(tmp_path)

    assert list(categories) == ["macetas", "suelo"]
    assert [p.name for p in categories["suelo"]] == ["a.jpg"]


def test_list_negative_categories_requires_at_least_two(tmp_path):
    (tmp_path / "suelo").mkdir()
    (tmp_path / "suelo" / "a.jpg").write_bytes(b"x")

    with pytest.raises(ValueError, match="dos categorias"):
        list_negative_categories(tmp_path)


def test_unseen_category_rejection_scores_each_category_with_a_gate_that_never_saw_it():
    rng = np.random.default_rng(0)

    def cluster(center):
        return np.asarray(center, dtype=np.float32) + 0.05 * rng.standard_normal((80, 3))

    rates = unseen_category_rejection(
        cluster([1, 0, 0]),
        {"a": cluster([0, 1, 0.1]), "b": cluster([0, 1, -0.1])},
        cluster([1, 0, 0]),
        percentile=99.0,
    )

    assert set(rates) == {"a", "b"}
    assert min(rates.values()) > 0.95
