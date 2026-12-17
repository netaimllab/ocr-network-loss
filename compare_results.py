"""Compare numerical estimates within tolerance and discrete outcomes exactly."""

import math

ABS_TOL = 1e-12
REL_TOL = 1e-10


def interval_decisions(interval):
    """Keep sign and prespecified margin decisions exact despite numeric tolerance."""
    lo, hi = interval
    return (lo > 0, hi < 0, *((lo >= -m and hi <= m, lo > m or hi < -m)
                              for m in (0.01, 0.02)))


def compare_results(actual, expected, path="result"):
    """Raise at the first mismatch; return the largest absolute numeric difference."""
    if isinstance(expected, float):
        if (not isinstance(actual, float) or not math.isfinite(actual)
                or not math.isfinite(expected)
                or not math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL)):
            raise ValueError(f"{path}: expected {expected!r}, got {actual!r}")
        return abs(actual - expected)
    if type(actual) is not type(expected):
        raise ValueError(f"{path}: expected {type(expected).__name__}, got {type(actual).__name__}")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{path}: missing {sorted(expected.keys()-actual.keys())}; "
                             f"unexpected {sorted(actual.keys()-expected.keys())}")
        return max((compare_results(actual[k], v, f"{path}.{k}") for k, v in expected.items()), default=0.)
    if isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{path}: expected {len(expected)} entries, got {len(actual)}")
        if (path.rsplit(".", 1)[-1] in {"ci90", "ci95"} and len(expected) == 2
                and interval_decisions(actual) != interval_decisions(expected)):
            raise ValueError(f"{path}: interval crosses a sign or equivalence boundary")
        return max((compare_results(a, e, f"{path}[{i}]")
                    for i, (a, e) in enumerate(zip(actual, expected, strict=True))), default=0.)
    if actual != expected:
        raise ValueError(f"{path}: expected {expected!r}, got {actual!r}")
    return 0.
