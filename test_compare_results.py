import pytest

from compare_results import compare_results


def test_small_numeric_roundoff_is_allowed():
    assert compare_results({"ci": [0.02 + 1e-14], "status": "inconclusive", "n": 8},
                           {"ci": [0.02], "status": "inconclusive", "n": 8}) < 1e-12


@pytest.mark.parametrize("actual,expected", [
    ({"status": "equivalent"}, {"status": "inconclusive"}),
    ({"n": 9}, {"n": 8}), ({"n": 8.}, {"n": 8}),
    ({"missing": 0.}, {"missing": None}),
    ({"x": float("nan")}, {"x": 0.}),
    ({"x": .021}, {"x": .02}),
    ({"x": .02, "extra": True}, {"x": .02}),
    ({"ci": [.01]}, {"ci": [.01, .02]}),
])
def test_meaningful_or_discrete_changes_fail(actual, expected):
    with pytest.raises(ValueError, match="result"):
        compare_results(actual, expected)


@pytest.mark.parametrize("before,after", [
    ([0., .1], [1e-14, .1]), ([-.1, 0.], [-.1, -1e-14]),
    ([-.02, .02], [-.02, .02 + 1e-14]),
    ([.01, .03], [.01 + 1e-14, .03]),
])
def test_interval_boundary_changes_fail(before, after):
    with pytest.raises(ValueError, match="boundary"):
        compare_results({"ci95": after}, {"ci95": before})


def test_interval_roundoff_without_decision_change_passes():
    assert compare_results({"ci90": [-.015, .015 + 1e-14]},
                           {"ci90": [-.015, .015]}) < 1e-12
