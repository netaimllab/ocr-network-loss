import numpy as np
import pytest

from docsemharq.calibration.calibrators import PlattCalibrator, TemperatureScaling
from paper.array_revision_bootstrap import Packed
from paper.array_revision_domain_comparators import comparison
from paper.array_revision_diagnostics import metrics


def rows(offset):
    return [{"image_id": str(i // 4), "trace_seed": i % 2, "channel_seed": i % 2,
             "raw_conf": [.02, .4, .4, .9][i % 4], "correct": int((i + offset) % 3 == 0)}
            for i in range(24)]


@pytest.mark.parametrize("method,factory", [("platt", PlattCalibrator), ("temperature", TemperatureScaling)])
def test_domain_points_match_direct_models(method, factory):
    source, target, test = rows(0), rows(1), rows(2)
    result = comparison(source, target, test, method, n_boot=5, seed=7)
    assert result == comparison(source, target, test, method, n_boot=5, seed=7)
    assert result["n_boot_valid"] == 5
    for role, train in (("left", source), ("right", target)):
        model = factory().fit([r["raw_conf"] for r in train], [r["correct"] for r in train])
        expected = metrics(model.predict([r["raw_conf"] for r in test]), [r["correct"] for r in test])
        for metric, value in expected.items():
            np.testing.assert_allclose(result["metrics"][metric][role]["point"], value, atol=2e-8)
    for value in result["metrics"].values():
        assert value["delta"]["point"] == pytest.approx(value["left"]["point"] - value["right"]["point"])


def test_missing_partition_is_not_silently_skipped():
    with pytest.raises(ValueError, match="required"):
        comparison([], rows(0), rows(1), "platt", n_boot=5, seed=7)


def test_one_class_fits_are_recorded():
    source, target = rows(0), rows(1)
    for r in source:
        r["correct"] = 0
    result = comparison(source, target, rows(2), "platt", n_boot=5, seed=7)
    assert result["one_class_point_fits"]["source"]
    assert result["one_class_bootstrap_fits"]["source"] == 5


@pytest.mark.parametrize("method,factory", [("platt", PlattCalibrator), ("temperature", TemperatureScaling)])
def test_nested_interval_matches_literal_resampling(method, factory):
    source, target, test = (Packed(rows(i)) for i in range(3))
    rng = np.random.default_rng(19)
    differences = []
    for _ in range(5):
        indices = [np.repeat(np.arange(len(p.x)), p.draw(rng, True).astype(int))
                   for p in (source, target, test)]
        test_ids = indices[2]
        estimates = []
        for pack, ids in zip((source, target), indices[:2], strict=True):
            model = factory().fit(pack.x[ids].tolist(), pack.y[ids].tolist())
            estimates.append(metrics(model.predict(test.x[test_ids].tolist()), test.y[test_ids])["ece"])
        differences.append(estimates[0] - estimates[1])
    actual = comparison(rows(0), rows(1), rows(2), method, n_boot=5, seed=19)
    np.testing.assert_allclose(actual["metrics"]["ece"]["delta"]["ci90"],
                               np.quantile(differences, [.05, .95]), atol=2e-8, rtol=2e-8)
