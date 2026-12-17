"""Numerical and identifiability checks for descriptive calibration diagnostics."""

import numpy as np
import pytest

from docsemharq.calibration.reliability import (
    adaptive_calibration_error,
    calibration_fit_diagnostic,
)


def test_logistic_fit_matches_grouped_binomial_solution():
    scores = [.2] * 10 + [.8] * 10
    labels = [1] * 3 + [0] * 7 + [1] * 8 + [0] * 2
    fit = calibration_fit_diagnostic(scores, labels)
    slope = (np.log(.8 / .2) - np.log(.3 / .7)) / (2 * np.log(4))
    intercept = np.log(.3 / .7) + slope * np.log(4)
    assert fit.status == "complete"
    assert fit.intercept == pytest.approx(intercept, abs=1e-7)
    assert fit.slope == pytest.approx(slope, abs=1e-7)


@pytest.mark.parametrize("scores,labels,reason", [
    ([], [], "no_observations"),
    ([.2, .8], [1, 1], "one_class_labels"),
    ([.5, .5], [0, 1], "constant_score"),
    ([.1, .2, .8, .9], [0, 0, 1, 1], "complete_or_quasi_separation"),
    ([.1, .5, .5, .9], [0, 0, 1, 1], "complete_or_quasi_separation"),
    ([.1, .5, .5, .9], [1, 1, 0, 0], "complete_or_quasi_separation"),
])
def test_logistic_fit_distinguishes_undefined_cases(scores, labels, reason):
    fit = calibration_fit_diagnostic(scores, labels)
    assert fit.status == "undefined"
    assert fit.reason == reason
    assert fit.intercept is None and fit.slope is None


def test_logistic_fit_does_not_accept_finite_non_solution(monkeypatch):
    from scipy.optimize import OptimizeResult
    monkeypatch.setattr("scipy.optimize.minimize", lambda *a, **kw:
                        OptimizeResult(x=np.zeros(2), success=True))
    fit = calibration_fit_diagnostic([.2] * 10 + [.8] * 10, [1] * 3 + [0] * 7 + [1] * 8 + [0] * 2)
    assert fit.status == "failed"
    assert fit.reason == "numerical_nonconvergence"


def test_logistic_fit_checks_solution_despite_precision_warning(monkeypatch):
    from scipy.optimize import minimize
    def warning(*args, **kwargs):
        result = minimize(*args, **kwargs)
        result.success = False
        return result
    monkeypatch.setattr("scipy.optimize.minimize", warning)
    fit = calibration_fit_diagnostic([.2] * 10 + [.8] * 10, [1] * 3 + [0] * 7 + [1] * 8 + [0] * 2)
    assert fit.status == "complete"


def test_ace_is_invariant_to_row_order_and_keeps_ties_together():
    scores = np.array([.2] * 17 + [.5] * 11 + [.9] * 7)
    labels = np.array([0, 1, 1, 0, 1] * 7)
    expected = adaptive_calibration_error(scores.tolist(), labels.tolist())
    rng = np.random.default_rng(42)
    for _ in range(50):
        order = rng.permutation(len(scores))
        assert adaptive_calibration_error(scores[order].tolist(), labels[order].tolist()) == expected
    assert adaptive_calibration_error([.8] * 10, [1] * 3 + [0] * 7) == pytest.approx(.5)


def test_ace_without_ties_preserves_equal_count_bins():
    scores = np.linspace(.01, .99, 23)
    labels = np.array([0, 1] * 11 + [0])
    expected = sum(len(i) / len(scores) * abs(scores[i].mean() - labels[i].mean())
                   for i in np.array_split(np.arange(23), 7))
    assert adaptive_calibration_error(scores.tolist(), labels.tolist(), 7) == pytest.approx(expected)


@pytest.mark.parametrize("scores,labels", [([.1], []), ([float("nan")], [0]),
                                            ([1.1], [1]), ([.3], [2])])
def test_diagnostics_reject_invalid_observations(scores, labels):
    with pytest.raises(ValueError):
        adaptive_calibration_error(scores, labels)
    with pytest.raises(ValueError):
        calibration_fit_diagnostic(scores, labels)


def test_ace_requires_positive_integer_bins():
    for bins in (0, -1, 1.5):
        with pytest.raises(ValueError):
            adaptive_calibration_error([.2], [0], bins)
