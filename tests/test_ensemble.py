import numpy as np

from src import ensemble


def test_percentile_uses_the_reference_only():
    reference = np.array([1.0, 2.0, 3.0, 4.0])
    assert ensemble.percentile(reference, np.array([0.0, 2.5, 9.0])).tolist() == [0, 0.5, 1]


def test_blend_puts_models_on_one_scale():
    # Same ranking on very different scales.
    first = {"val": np.array([0.1, 0.2, 0.3]), "test": np.array([0.25])}
    second = {"val": np.array([10.0, 20.0, 30.0]), "test": np.array([25.0])}
    out = ensemble.blend(first, second, 0.5)
    assert out["test"].tolist() == [2 / 3]


def test_choose_weight_prefers_the_better_model():
    y = np.array([0, 0, 1, 1])
    good = {"val": np.array([0.1, 0.2, 0.8, 0.9]), "test": np.array([0.5])}
    noise = {"val": np.array([0.9, 0.8, 0.2, 0.1]), "test": np.array([0.5])}
    weight, search = ensemble.choose_weight(y, good, noise)
    # Several weights tie on so few rows; any best one must lean on the good model.
    assert search[weight] == max(search.values()) == 1.0
    assert weight > 0.5
    assert search[0.0] < 1.0
