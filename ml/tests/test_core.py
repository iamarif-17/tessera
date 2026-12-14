import numpy as np
import pandas as pd
import pytest

from tessera_ml.calibrate import expected_calibration_error, fit_temperature, softmax
from tessera_ml.data import add_splits, build_label_maps, filter_rare
from tessera_ml.vectors import joint_embedding, l2_normalize, to_pgvector


def _fake_df(n_per_class=60):
    rows = []
    for cat in ["Tshirts", "Shirts", "Jeans"]:
        for i in range(n_per_class):
            rows.append({"id": len(rows), "title": f"{cat} {i}", "articleType": cat,
                         "baseColour": "Blue" if i % 2 else "Black", "gender": "Men",
                         "season": "Summer", "usage": "Casual"})
    rows.append({"id": 9999, "title": "rare", "articleType": "Tshirts", "baseColour": "Teal",
                 "gender": "Men", "season": "Summer", "usage": "Casual"})
    return pd.DataFrame(rows)


def test_filter_rare_drops_rare_labels():
    out = filter_rare(_fake_df(), min_count=10)
    assert "Teal" not in out["baseColour"].unique()
    assert len(out) == 180


def test_label_maps_sorted():
    maps = build_label_maps(filter_rare(_fake_df(), min_count=10))
    assert maps["category"] == ["Jeans", "Shirts", "Tshirts"]


def test_splits_cover_everything_and_stratify():
    df = add_splits(filter_rare(_fake_df(), min_count=10))
    assert set(df["split"]) == {"train", "val", "test"}
    assert (df["split"] == "train").mean() == pytest.approx(0.7, abs=0.02)
    for s in ("train", "val", "test"):
        assert df[df["split"] == s]["articleType"].nunique() == 3


def test_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 500)
    logits = rng.normal(size=(500, 3)) * 8  # confident but mostly wrong
    assert fit_temperature(logits, y) > 1.5


def test_ece_perfect_and_bad():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0], [0, 1.0], [1.0, 0], [0, 1.0]])
    wrong = np.array([[0, 1.0], [1.0, 0], [0, 1.0], [1.0, 0]])
    assert expected_calibration_error(perfect, y) == pytest.approx(0.0)
    assert expected_calibration_error(wrong, y) == pytest.approx(1.0)
    assert softmax(np.array([[1.0, 1.0]])).sum() == pytest.approx(1.0)


def test_joint_embedding_unit_norm_and_pgvector_format():
    v = joint_embedding(np.random.rand(512), np.random.rand(512))
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)
    s = to_pgvector(l2_normalize(np.ones(4)))
    assert s.startswith("[") and s.endswith("]") and s.count(",") == 3
