from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def expected_calibration_error(
    confidence: list[float],
    correct: list[int],
    num_bins: int = 15,
) -> float:
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.shape != corr.shape:
        raise ValueError("confidence and correct must have same shape")
    if conf.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for i in range(num_bins):
        left, right = bins[i], bins[i + 1]
        if i == num_bins - 1:
            mask = (conf >= left) & (conf <= right)
        else:
            mask = (conf >= left) & (conf < right)
        if not mask.any():
            continue
        ece += mask.mean() * abs(corr[mask].mean() - conf[mask].mean())
    return float(ece)


def brier_score(confidence: list[float], correct: list[int]) -> float:
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.shape != corr.shape:
        raise ValueError("confidence and correct must have same shape")
    return float(np.mean((conf - corr) ** 2)) if conf.size else 0.0


def negative_log_likelihood(
    confidence: list[float], correct: list[int], epsilon: float = 1e-12
) -> float:
    """Mean Bernoulli negative log-likelihood (log loss)."""
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.shape != corr.shape:
        raise ValueError("confidence and correct must have same shape")
    if conf.size == 0:
        return 0.0
    if not 0.0 < epsilon < 0.5:
        raise ValueError("epsilon must be in (0, 0.5)")
    clipped = np.clip(conf, epsilon, 1.0 - epsilon)
    return float(-np.mean(corr * np.log(clipped) + (1.0 - corr) * np.log1p(-clipped)))


def calibration_intercept_slope(
    confidence: list[float], correct: list[int], epsilon: float = 1e-6
) -> dict[str, float | None]:
    """Unpenalized logistic calibration intercept and slope on confidence logits."""
    fit = calibration_fit_diagnostic(confidence, correct, epsilon)
    return {"intercept": fit.intercept, "slope": fit.slope}


@dataclass(frozen=True)
class CalibrationFit:
    intercept: float | None = None
    slope: float | None = None
    status: str = "undefined"
    reason: str | None = None


def _validated_scores(confidence: list[float], correct: list[int]) -> tuple[np.ndarray, np.ndarray]:
    conf, corr = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    if conf.ndim != 1 or conf.shape != corr.shape:
        raise ValueError("confidence and correct must be one-dimensional with the same shape")
    if not np.all(np.isfinite(conf)) or np.any((conf < 0) | (conf > 1)):
        raise ValueError("confidence must be finite and in [0, 1]")
    if not np.all((corr == 0) | (corr == 1)):
        raise ValueError("correct must contain binary labels")
    return conf, corr


def calibration_fit_diagnostic(
    confidence: list[float], correct: list[int], epsilon: float = 1e-6
) -> CalibrationFit:
    """Fit stable logistic diagnostics; distinguish nonexistence from solver failure."""
    from scipy.optimize import minimize
    from scipy.special import expit

    conf, corr = _validated_scores(confidence, correct)
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be in (0, 0.5)")
    if not conf.size:
        return CalibrationFit(reason="no_observations")
    if np.unique(corr).size < 2:
        return CalibrationFit(reason="one_class_labels")
    clipped = np.clip(conf, epsilon, 1 - epsilon)
    logits = np.log(clipped) - np.log1p(-clipped)
    if np.unique(logits).size < 2:
        return CalibrationFit(reason="constant_score")
    zeros, ones = logits[corr == 0], logits[corr == 1]
    if zeros.max() <= ones.min() or ones.max() <= zeros.min():
        return CalibrationFit(reason="complete_or_quasi_separation")

    # Group ties and standardize the predictor before optimizing mean log loss.
    values, inverse, counts = np.unique(logits, return_inverse=True, return_counts=True)
    weight = counts / conf.size
    positive = np.bincount(inverse, weights=corr) / conf.size
    center = float(weight @ values)
    scale = float(np.sqrt(weight @ ((values - center) ** 2)))
    design = np.column_stack((np.ones(values.size), (values - center) / scale))

    def objective(parameters: np.ndarray) -> float:
        z = design @ parameters
        return float(weight @ np.logaddexp(0, z) - positive @ z)

    def gradient(parameters: np.ndarray) -> np.ndarray:
        return design.T @ (weight * expit(design @ parameters) - positive)

    def hessian(parameters: np.ndarray) -> np.ndarray:
        p = expit(design @ parameters)
        return design.T @ ((weight * p * (1 - p))[:, None] * design)

    start = np.zeros(2)
    for method in ("BFGS", "trust-exact"):
        options = {"gtol": 1e-11, "maxiter": 1000}
        result = minimize(objective, start, jac=gradient, method=method,
                          hess=hessian if method == "trust-exact" else None, options=options)
        if not np.all(np.isfinite(result.x)):
            continue
        start = result.x
        grad, curvature = gradient(start), hessian(start)
        eigenvalues = np.linalg.eigvalsh(curvature)
        if eigenvalues[0] <= np.finfo(float).eps * max(1., eigenvalues[-1]):
            continue
        step = np.linalg.solve(curvature, grad)
        if np.max(np.abs(grad)) <= 1e-8 and np.max(np.abs(step)) <= 1e-6:
            slope = float(start[1] / scale)
            return CalibrationFit(float(start[0] - slope * center), slope, "complete")
    return CalibrationFit(status="failed", reason="numerical_nonconvergence")


def area_under_risk_coverage(scores: list[float], correct: list[int]) -> float:
    """Tie-aware expected AURC under random ordering within equal-score blocks."""
    values = np.asarray(scores, dtype=float)
    labels = np.asarray(correct, dtype=float)
    if values.shape != labels.shape:
        raise ValueError("scores and correct must have same shape")
    if values.size == 0:
        return 0.0
    order = np.argsort(-values, kind="mergesort")
    values, errors = values[order], 1.0 - labels[order]
    total_risk = 0.0
    accepted = 0
    cumulative_errors = 0.0
    cursor = 0
    while cursor < values.size:
        end = cursor + 1
        while end < values.size and values[end] == values[cursor]:
            end += 1
        block_errors = float(errors[cursor:end].sum())
        block_size = end - cursor
        for offset in range(1, block_size + 1):
            expected_errors = cumulative_errors + block_errors * offset / block_size
            total_risk += expected_errors / (accepted + offset)
        accepted += block_size
        cumulative_errors += block_errors
        cursor = end
    return float(total_risk / values.size)


def coverage_at_target_risk(
    scores: list[float], correct: list[int], target_risk: float
) -> dict[str, float | int | None]:
    """Maximum whole-tie-block coverage whose empirical accepted risk meets target."""
    if not 0.0 <= target_risk <= 1.0:
        raise ValueError("target_risk must be in [0, 1]")
    values = np.asarray(scores, dtype=float)
    labels = np.asarray(correct, dtype=float)
    if values.shape != labels.shape:
        raise ValueError("scores and correct must have same shape")
    if values.size == 0:
        return {"target_risk": target_risk, "coverage": 0.0, "n_accepted": 0, "risk": None}
    order = np.argsort(-values, kind="mergesort")
    values, labels = values[order], labels[order]
    best_count = 0
    best_risk: float | None = None
    cumulative_correct = 0.0
    cursor = 0
    while cursor < values.size:
        end = cursor + 1
        while end < values.size and values[end] == values[cursor]:
            end += 1
        cumulative_correct += float(labels[cursor:end].sum())
        risk = 1.0 - cumulative_correct / end
        if risk <= target_risk:
            best_count, best_risk = end, risk
        cursor = end
    return {
        "target_risk": target_risk,
        "coverage": best_count / values.size,
        "n_accepted": best_count,
        "risk": best_risk,
    }


def adaptive_calibration_error(confidence: list[float], correct: list[int], num_bins: int = 15) -> float:
    """Quantile-bin ACE, moving count boundaries to the right end of score ties.

    Duplicate boundaries are merged, so bins may be unequal or fewer than requested.
    Boundaries depend only on scores; the result is invariant to observation order.
    """
    conf, corr = _validated_scores(confidence, correct)
    if not isinstance(num_bins, (int, np.integer)) or num_bins < 1:
        raise ValueError("num_bins must be a positive integer")
    if conf.size == 0:
        return 0.0
    values, inverse, counts = np.unique(conf, return_inverse=True, return_counts=True)
    positives = np.bincount(inverse, weights=corr)
    bins = min(num_bins, conf.size)
    sizes = np.full(bins, conf.size // bins)
    sizes[:conf.size % bins] += 1
    ends = np.unique(np.searchsorted(np.cumsum(counts), np.cumsum(sizes)) + 1)
    ace = 0.0
    start = 0
    for end in ends:
        ace += abs(positives[start:end].sum() - counts[start:end] @ values[start:end]) / conf.size
        start = end
    return float(ace)


def max_calibration_error(confidence: list[float], correct: list[int], num_bins: int = 15) -> float:
    """MCE: worst-case per-bin calibration gap (equal-width bins)."""
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    mce = 0.0
    for i in range(num_bins):
        left, right = bins[i], bins[i + 1]
        mask = (conf >= left) & (conf <= right) if i == num_bins - 1 else (conf >= left) & (conf < right)
        if mask.any():
            mce = max(mce, abs(corr[mask].mean() - conf[mask].mean()))
    return float(mce)


def bootstrap_metric_ci(
    confidence: list[float],
    correct: list[int],
    metric_fn,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> dict:
    """Percentile bootstrap CI for a calibration metric over (confidence, correct).

    Resamples paired confidence and correctness observations with replacement.
    Use cluster resampling when observations share pages or channel realizations.
    """
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=int)
    n = conf.size
    if n == 0:
        return {"point": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    stats = [metric_fn(conf[idx].tolist(), corr[idx].tolist())
             for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return {
        "point": float(metric_fn(conf.tolist(), corr.tolist())),
        "lo": float(np.percentile(stats, 100 * alpha / 2)),
        "hi": float(np.percentile(stats, 100 * (1 - alpha / 2))),
        "n": int(n),
    }


def page_cluster_bootstrap_ci(
    rows: list[dict],
    value_fn,
    *,
    group_key: str = "image_id",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> dict:
    """Resample complete page groups and recompute the metric.

    Keep all rows from a selected group together. The value_fn callback takes the
    resampled rows and returns one metric value. Page grouping preserves dependence
    among observations from the same page."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.get(group_key), []).append(r)
    gids = list(groups)
    G = len(gids)
    if G == 0:
        return {"point": 0.0, "lo": 0.0, "hi": 0.0, "n_groups": 0}
    rng = np.random.default_rng(seed)
    point = float(value_fn(rows))
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        boot_rows = [r for gi in pick for r in groups[gids[gi]]]
        stats.append(value_fn(boot_rows))
    return {
        "point": point,
        "lo": float(np.percentile(stats, 100 * alpha / 2)),
        "hi": float(np.percentile(stats, 100 * (1 - alpha / 2))),
        "n_groups": G,
    }


def risk_coverage_curve(scores: list[float], correct: list[int], coverages: list[float]) -> list[dict]:
    """Tie-aware expected accepted accuracy at each target coverage.

    If a requested cutoff falls inside an equal-score block, the result averages
    over random orderings within that block. Calibration reliability is therefore
    not confused with arbitrary discrimination changes caused by tie order.
    """
    s = np.asarray(scores, dtype=float)
    c = np.asarray(correct, dtype=float)
    out: list[dict] = []
    if s.shape != c.shape:
        raise ValueError("scores and correct must have same shape")
    if s.size == 0:
        return out
    if any(not 0.0 < coverage <= 1.0 for coverage in coverages):
        raise ValueError("coverages must be in (0, 1]")
    order = np.argsort(-s, kind="mergesort")
    sorted_scores, sorted_correct = s[order], c[order]
    for cov in coverages:
        k = max(1, int(round(cov * s.size)))
        accepted = 0
        expected_correct = 0.0
        cursor = 0
        while cursor < sorted_scores.size and accepted < k:
            end = cursor + 1
            while end < sorted_scores.size and sorted_scores[end] == sorted_scores[cursor]:
                end += 1
            take = min(k - accepted, end - cursor)
            expected_correct += float(sorted_correct[cursor:end].sum()) * take / (end - cursor)
            accepted += take
            cursor = end
        accuracy = expected_correct / k
        out.append(
            {
                "coverage": cov,
                "n_accepted": k,
                "accepted_accuracy": accuracy,
                "accepted_risk": 1.0 - accuracy,
            }
        )
    return out


def _t_cdf(t: float, df: int) -> float:
    try:
        from scipy import stats  # Use the Student t distribution when available.
        return float(stats.t.cdf(t, df))
    except Exception:  # pragma: no cover - normal-distribution fallback
        import math
        return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))


def tost_paired_equivalence(
    mean_diff: float, sd_diff: float, n: int, margin: float, alpha: float = 0.05
) -> dict:
    """Apply two one-sided tests to a paired mean difference.

    Equivalence requires both one-sided p-values to be below alpha for the specified
    margin. A nonsignificant difference test alone does not establish equivalence.
    The returned ci90 fields use a fixed normal approximation; the test p-values
    use the Student t distribution when SciPy is available."""
    import math

    se = sd_diff / math.sqrt(n)
    df = n - 1
    t_upper = (mean_diff - margin) / se       # H0: diff >= +margin  -> reject if t_upper small
    t_lower = (mean_diff + margin) / se       # H0: diff <= -margin  -> reject if t_lower large
    p_upper = _t_cdf(t_upper, df)
    p_lower = 1.0 - _t_cdf(t_lower, df)
    return {
        "mean_diff": mean_diff, "se": se, "n": n, "margin": margin,
        "p_upper": p_upper, "p_lower": p_lower,
        "equivalent": bool(max(p_upper, p_lower) < alpha),
        "ci90_lo": mean_diff - 1.6449 * se, "ci90_hi": mean_diff + 1.6449 * se,
    }


def min_detectable_effect(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Approximate the detectable paired mean difference using normal quantiles.

    Compute (z_(1-alpha/2) + z_power) * sd_diff / sqrt(n). This is a planning
    approximation, not a guarantee of power for a particular data distribution."""
    import math

    def _z(p: float) -> float:  # inverse standard-normal CDF (Acklam approximation)
        a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00]
        pl = 0.02425
        if p < pl:
            q = math.sqrt(-2 * math.log(p))
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        if p <= 1 - pl:
            q = p - 0.5
            r = q * q
            return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)

    return float((_z(1 - alpha / 2) + _z(power)) * sd_diff / math.sqrt(n))


def reliability_diagram(
    confidence: list[float],
    correct: list[int],
    num_bins: int = 15,
) -> list[dict]:
    """Return mean confidence, observed accuracy and count for each nonempty bin."""
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    out = []
    for i in range(num_bins):
        left, right = bins[i], bins[i + 1]
        mask = (conf >= left) & (conf <= right) if i == num_bins - 1 else (conf >= left) & (conf < right)
        if not mask.any():
            continue
        out.append(
            {
                "bin_lo": float(left),
                "bin_hi": float(right),
                "mean_conf": float(conf[mask].mean()),
                "mean_acc": float(corr[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return out


def risk_coverage(confidence: list[float], correct: list[int], thresholds: list[float]) -> list[dict]:
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    out = []
    for threshold in thresholds:
        mask = conf >= threshold
        coverage = float(mask.mean()) if conf.size else 0.0
        risk = float(1.0 - corr[mask].mean()) if mask.any() else 0.0
        out.append({"threshold": threshold, "coverage": coverage, "risk": risk})
    return out


def threshold_reliability(scores: list[float], correct: list[int], thresholds: list[float]) -> list[dict]:
    """Report coverage and observed accuracy among scores at or above each threshold.

    The reliability_gap field is the absolute difference between the threshold
    and accepted accuracy. It is not a calibration-error estimate: even with perfect
    calibration, mean confidence among accepted items can exceed the threshold."""
    s = np.asarray(scores, dtype=float)
    c = np.asarray(correct, dtype=float)
    out = []
    for t in thresholds:
        mask = s >= t
        n = int(mask.sum())
        accepted_accuracy = float(c[mask].mean()) if n else 0.0
        out.append(
            {
                "threshold": t,
                "coverage": float(mask.mean()) if s.size else 0.0,
                "n_accepted": n,
                "accepted_accuracy": accepted_accuracy,
                "accepted_error": (1.0 - accepted_accuracy) if n else 0.0,
                "reliability_gap": abs(t - accepted_accuracy) if n else 0.0,
            }
        )
    return out


def abstention_metrics(scores: list[float], correct: list[int], tau: float) -> dict:
    """Accept items with score>=tau, abstain below. Report coverage, accepted error,
    and abstention precision (fraction of abstained items that were actually wrong)."""
    s = np.asarray(scores, dtype=float)
    c = np.asarray(correct, dtype=float)
    if s.size == 0:
        return {"tau": tau, "coverage": 0.0, "accepted_error": 0.0, "abstention_precision": 0.0,
                "n_accepted": 0, "n_abstained": 0}
    acc_mask = s >= tau
    abs_mask = ~acc_mask
    n_acc, n_abs = int(acc_mask.sum()), int(abs_mask.sum())
    accepted_error = float(1.0 - c[acc_mask].mean()) if n_acc else 0.0
    abstention_precision = float(1.0 - c[abs_mask].mean()) if n_abs else 0.0  # abstained & actually wrong
    return {
        "tau": tau,
        "coverage": float(acc_mask.mean()),
        "accepted_error": accepted_error,
        "abstention_precision": abstention_precision,
        "n_accepted": n_acc,
        "n_abstained": n_abs,
    }


@dataclass(frozen=True)
class ReliabilityConfig:
    accept_threshold: float = 0.85
    manual_review_threshold: float = 0.40
    field_low_p: float = 0.50
    recapture_threshold: float = 0.30
    escalate_max_fields: int = 2
    escalate_bits_required: int = 8192
    min_retransmit_bits: int = 4096
    h_max: int = 3


def reliability_gate(
    calibrated_confidence: dict[int, float],
    base_page_quality_score: float,
    has_budget_for_retransmit: bool,
    cfg: ReliabilityConfig = ReliabilityConfig(),
    residual_budget_bits: int | None = None,
    harq_round: int = 0,
) -> str:
    if not calibrated_confidence:
        return "manual_review"
    probs = list(calibrated_confidence.values())
    min_p = min(probs)
    mean_p = float(np.mean(probs))
    n_low = sum(1 for p in probs if p < cfg.field_low_p)
    if min_p >= cfg.accept_threshold:
        return "accept"
    if base_page_quality_score < cfg.recapture_threshold:
        return "recapture"
    if mean_p < cfg.manual_review_threshold:
        return "manual_review"

    if residual_budget_bits is None:
        residual_budget_bits = cfg.escalate_bits_required if has_budget_for_retransmit else 0

    if residual_budget_bits < cfg.min_retransmit_bits or harq_round >= cfg.h_max:
        return "manual_review" if mean_p < cfg.accept_threshold else "accept"
    if 0 < n_low <= cfg.escalate_max_fields and residual_budget_bits >= cfg.escalate_bits_required:
        return "escalate"
    return "retransmit"
