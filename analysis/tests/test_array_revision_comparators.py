import numpy as np
import pytest

from docsemharq.calibration.calibrators import PlattCalibrator, TemperatureScaling
from paper.array_revision_comparators import Grouped, comparison, predict
from paper.array_revision_diagnostics import metrics


def rows():
    return [{"image_id": str(i // 4), "trace_seed": i % 2, "channel_seed": i % 2,
             "raw_conf": [.02, .4, .4, .9][i % 4], "correct": (i % 3 == 0) * 1}
            for i in range(24)]


@pytest.mark.parametrize("method,factory", [("platt", PlattCalibrator), ("temperature", TemperatureScaling)])
def test_weighted_fit_matches_literal_resample(method, factory):
    pack = Grouped(rows())
    weights = pack.draw(np.random.default_rng(81), True).astype(int)
    indices = np.repeat(np.arange(len(pack.x)), weights)
    test_x = np.linspace(0, 1, 31)
    actual, one_class = predict(method, pack.pair_x, pack.pair_y, pack.mass(weights), test_x)
    expected = factory().fit(pack.x[indices].tolist(), pack.y[indices].tolist()).predict(test_x.tolist())
    assert not one_class
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-8)


def test_grouped_metrics_match_observation_weights():
    pack = Grouped(rows())
    weights = pack.draw(np.random.default_rng(7), True)
    actual = metrics(pack.pair_x, pack.pair_y, pack.mass(weights))
    expected = metrics(pack.x, pack.y, weights)
    assert actual == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("method", ["platt", "temperature"])
def test_one_class_constant_fallback(method):
    prediction, one_class = predict(method, np.array([.1, .4]), np.array([0, 0]),
                                    np.array([2., 3.]), np.array([0., .7, 1.]))
    assert one_class
    assert prediction.tolist() == [0., 0., 0.]


def test_refitted_comparison_is_reproducible():
    first = comparison(rows(), rows(), "platt", n_boot=5, seed=10)
    assert first == comparison(rows(), rows(), "platt", n_boot=5, seed=10)
    assert first["n_boot_valid"] == 5
    assert set(first["metrics"]) == {"ece", "brier", "nll"}
    for value in first["metrics"].values():
        assert value["delta"]["point"] == pytest.approx(value["left"]["point"] - value["right"]["point"])
