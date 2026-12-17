"""Nested clustered inference for fitted confidence calibrators."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Mapping

import numpy as np

MetricFn = Callable[[list[float], list[int]], float]
CalibratorFactory = Callable[[], Any]


def _group_count(rows: list[dict[str, Any]], key: str) -> int:
    return len({row.get(key) for row in rows})


def cluster_resample(
    rows: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    group_key: str = "image_id",
    nested_key: str | None = None,
) -> list[dict[str, Any]]:
    """Resample page clusters and, optionally, trace clusters within each page."""
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if group_key not in row:
            raise ValueError(f"row lacks required cluster key {group_key!r}")
        grouped[row[group_key]].append(row)
    group_ids = list(grouped)
    if not group_ids:
        return []
    selected_groups = rng.integers(0, len(group_ids), len(group_ids))
    output: list[dict[str, Any]] = []
    for group_position in selected_groups:
        group_rows = grouped[group_ids[int(group_position)]]
        if nested_key is None:
            output.extend(group_rows)
            continue
        nested: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for row in group_rows:
            nested[row.get(nested_key)].append(row)
        nested_ids = list(nested)
        selected_nested = rng.integers(0, len(nested_ids), len(nested_ids))
        for nested_position in selected_nested:
            output.extend(nested[nested_ids[int(nested_position)]])
    return output


def align_paired_cluster_support(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    *,
    group_key: str = "image_id",
    nested_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Restrict two samples to common page/trace clusters without row-level pairing."""
    if nested_key is None:
        left_groups = {row[group_key] for row in left_rows}
        right_groups = {row[group_key] for row in right_rows}
        common = left_groups & right_groups
        aligned_left = [row for row in left_rows if row[group_key] in common]
        aligned_right = [row for row in right_rows if row[group_key] in common]
    else:
        left_support = {(row[group_key], row.get(nested_key)) for row in left_rows}
        right_support = {(row[group_key], row.get(nested_key)) for row in right_rows}
        common = left_support & right_support
        aligned_left = [
            row for row in left_rows if (row[group_key], row.get(nested_key)) in common
        ]
        aligned_right = [
            row for row in right_rows if (row[group_key], row.get(nested_key)) in common
        ]
    if not aligned_left or not aligned_right:
        raise ValueError("paired calibrator fits have no common cluster support")
    return aligned_left, aligned_right


def paired_cluster_resample(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    group_key: str = "image_id",
    nested_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Resample common page/trace clusters jointly while retaining all rows per side."""
    left_rows, right_rows = align_paired_cluster_support(
        left_rows, right_rows, group_key=group_key, nested_key=nested_key
    )
    left_groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    right_groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in left_rows:
        left_groups[row[group_key]].append(row)
    for row in right_rows:
        right_groups[row[group_key]].append(row)
    group_ids = sorted(set(left_groups) & set(right_groups), key=str)
    selected_groups = rng.integers(0, len(group_ids), len(group_ids))
    left_output: list[dict[str, Any]] = []
    right_output: list[dict[str, Any]] = []
    for group_position in selected_groups:
        group_id = group_ids[int(group_position)]
        if nested_key is None:
            left_output.extend(left_groups[group_id])
            right_output.extend(right_groups[group_id])
            continue
        left_nested: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        right_nested: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for row in left_groups[group_id]:
            left_nested[row.get(nested_key)].append(row)
        for row in right_groups[group_id]:
            right_nested[row.get(nested_key)].append(row)
        nested_ids = sorted(set(left_nested) & set(right_nested), key=str)
        selected_nested = rng.integers(0, len(nested_ids), len(nested_ids))
        for nested_position in selected_nested:
            nested_id = nested_ids[int(nested_position)]
            left_output.extend(left_nested[nested_id])
            right_output.extend(right_nested[nested_id])
    return left_output, right_output


def pair_condition_rows(
    clean_rows: list[dict[str, Any]],
    degraded_rows: list[dict[str, Any]],
    *,
    unit_keys: tuple[str, ...] = ("image_id", "gt_id"),
    nested_key: str = "trace_seed",
    score_key: str = "raw_conf",
    label_key: str = "correct",
) -> list[dict[str, Any]]:
    """Align a clean anchor with degraded observations on common detected GT units.

    A clean row is repeated only as the counterpart of an observed degraded trace.
    The resulting rows are the Scope A-paired estimand; page and trace identifiers
    remain available for hierarchical resampling.
    """
    clean_by_unit: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in clean_rows:
        unit = tuple(row[key] for key in unit_keys)
        if unit in clean_by_unit:
            raise ValueError(f"duplicate clean Scope A unit: {unit}")
        clean_by_unit[unit] = row

    seen_degraded: set[tuple[Any, ...]] = set()
    paired: list[dict[str, Any]] = []
    for row in degraded_rows:
        unit = tuple(row[key] for key in unit_keys)
        trace_unit = (*unit, row.get(nested_key))
        if trace_unit in seen_degraded:
            raise ValueError(f"duplicate degraded Scope A unit/trace: {trace_unit}")
        seen_degraded.add(trace_unit)
        clean = clean_by_unit.get(unit)
        if clean is None:
            continue
        paired.append(
            {
                "image_id": row["image_id"],
                "gt_id": row.get("gt_id"),
                nested_key: row.get(nested_key),
                "clean_score": float(clean[score_key]),
                "clean_label": int(clean[label_key]),
                "degraded_score": float(row[score_key]),
                "degraded_label": int(row[label_key]),
            }
        )
    return paired


def _fit_predict(
    factory: CalibratorFactory,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    score_key: str,
    label_key: str,
) -> list[float]:
    if not train_rows:
        raise ValueError("calibrator training rows must not be empty")
    train_scores = [float(row[score_key]) for row in train_rows]
    train_labels = [int(row[label_key]) for row in train_rows]
    test_scores = [float(row[score_key]) for row in test_rows]
    unique_labels = set(train_labels)
    if len(unique_labels) == 1:
        return [float(train_labels[0])] * len(test_scores)
    calibrator = factory().fit(train_scores, train_labels)
    return [float(value) for value in calibrator.predict(test_scores)]


def _interval(values: list[float], alpha: float) -> tuple[float, float]:
    return (
        float(np.percentile(values, 100.0 * alpha / 2.0)),
        float(np.percentile(values, 100.0 * (1.0 - alpha / 2.0))),
    )


def _estimate(point: float, values: list[float], alpha: float) -> dict[str, float]:
    low, high = _interval(values, alpha)
    return {"point": float(point), "lo": low, "hi": high}


def nested_calibration_comparison(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    calibrator_factory: CalibratorFactory,
    metric_fn: MetricFn,
    *,
    score_key: str = "raw_conf",
    label_key: str = "correct",
    group_key: str = "image_id",
    nested_key: str | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> dict[str, Any]:
    """Compare calibrated and raw metrics while refitting in every bootstrap replicate."""
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    test_scores = [float(row[score_key]) for row in test_rows]
    test_labels = [int(row[label_key]) for row in test_rows]
    calibrated = _fit_predict(
        calibrator_factory,
        train_rows,
        test_rows,
        score_key=score_key,
        label_key=label_key,
    )
    raw_point = float(metric_fn(test_scores, test_labels))
    calibrated_point = float(metric_fn(calibrated, test_labels))

    rng = np.random.default_rng(seed)
    raw_values: list[float] = []
    calibrated_values: list[float] = []
    delta_values: list[float] = []
    for _ in range(n_boot):
        train_boot = cluster_resample(
            train_rows, rng, group_key=group_key, nested_key=nested_key
        )
        test_boot = cluster_resample(
            test_rows, rng, group_key=group_key, nested_key=nested_key
        )
        labels = [int(row[label_key]) for row in test_boot]
        raw = [float(row[score_key]) for row in test_boot]
        fitted = _fit_predict(
            calibrator_factory,
            train_boot,
            test_boot,
            score_key=score_key,
            label_key=label_key,
        )
        raw_value = float(metric_fn(raw, labels))
        fitted_value = float(metric_fn(fitted, labels))
        raw_values.append(raw_value)
        calibrated_values.append(fitted_value)
        delta_values.append(fitted_value - raw_value)

    return {
        "raw": _estimate(raw_point, raw_values, alpha),
        "calibrated": _estimate(calibrated_point, calibrated_values, alpha),
        "delta_calibrated_minus_raw": _estimate(
            calibrated_point - raw_point, delta_values, alpha
        ),
        "n_boot": n_boot,
        "n_train_rows": len(train_rows),
        "n_test_rows": len(test_rows),
        "n_train_pages": _group_count(train_rows, group_key),
        "n_test_pages": _group_count(test_rows, group_key),
        "resampling": "page_cluster" if nested_key is None else f"page_by_{nested_key}",
    }


def nested_transfer_comparison(
    source_train_rows: list[dict[str, Any]],
    target_train_rows: list[dict[str, Any]],
    target_test_rows: list[dict[str, Any]],
    calibrator_factory: CalibratorFactory,
    metric_fn: MetricFn,
    *,
    score_key: str = "raw_conf",
    label_key: str = "correct",
    group_key: str = "image_id",
    nested_key: str | None = None,
    n_boot: int = 2000,
    seed: int = 20260101,
    equivalence_margins: tuple[float, ...] = (0.02, 0.01),
) -> dict[str, Any]:
    """Cross-source versus target-fitted calibration on identical target test rows."""
    target_labels = [int(row[label_key]) for row in target_test_rows]
    cross_predictions = _fit_predict(
        calibrator_factory,
        source_train_rows,
        target_test_rows,
        score_key=score_key,
        label_key=label_key,
    )
    in_domain_predictions = _fit_predict(
        calibrator_factory,
        target_train_rows,
        target_test_rows,
        score_key=score_key,
        label_key=label_key,
    )
    cross_point = float(metric_fn(cross_predictions, target_labels))
    in_domain_point = float(metric_fn(in_domain_predictions, target_labels))

    rng = np.random.default_rng(seed)
    cross_values: list[float] = []
    in_domain_values: list[float] = []
    delta_values: list[float] = []
    for _ in range(n_boot):
        source_boot = cluster_resample(
            source_train_rows, rng, group_key=group_key, nested_key=nested_key
        )
        target_train_boot = cluster_resample(
            target_train_rows, rng, group_key=group_key, nested_key=nested_key
        )
        target_test_boot = cluster_resample(
            target_test_rows, rng, group_key=group_key, nested_key=nested_key
        )
        labels = [int(row[label_key]) for row in target_test_boot]
        cross = _fit_predict(
            calibrator_factory,
            source_boot,
            target_test_boot,
            score_key=score_key,
            label_key=label_key,
        )
        in_domain = _fit_predict(
            calibrator_factory,
            target_train_boot,
            target_test_boot,
            score_key=score_key,
            label_key=label_key,
        )
        cross_value = float(metric_fn(cross, labels))
        in_domain_value = float(metric_fn(in_domain, labels))
        cross_values.append(cross_value)
        in_domain_values.append(in_domain_value)
        delta_values.append(cross_value - in_domain_value)

    delta_point = cross_point - in_domain_point
    ci90_low, ci90_high = _interval(delta_values, 0.10)
    ci95_low, ci95_high = _interval(delta_values, 0.05)
    equivalence = {
        str(margin): bool(ci90_low > -margin and ci90_high < margin)
        for margin in equivalence_margins
    }
    return {
        "cross": _estimate(cross_point, cross_values, 0.05),
        "in_domain": _estimate(in_domain_point, in_domain_values, 0.05),
        "delta_cross_minus_in_domain": {
            "point": delta_point,
            "ci90": [ci90_low, ci90_high],
            "ci95": [ci95_low, ci95_high],
        },
        "equivalent": equivalence,
        "n_boot": n_boot,
        "n_source_train_pages": _group_count(source_train_rows, group_key),
        "n_target_train_pages": _group_count(target_train_rows, group_key),
        "n_target_test_pages": _group_count(target_test_rows, group_key),
        "n_target_test_rows": len(target_test_rows),
        "resampling": "page_cluster" if nested_key is None else f"page_by_{nested_key}",
    }


def nested_calibration_metrics(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    calibrator_factory: CalibratorFactory,
    metric_fns: Mapping[str, MetricFn],
    *,
    score_key: str = "raw_conf",
    label_key: str = "correct",
    group_key: str = "image_id",
    nested_key: str | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> dict[str, Any]:
    """Joint nested bootstrap for several metrics using one fit per replicate."""
    if not metric_fns:
        raise ValueError("metric_fns must not be empty")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    labels = [int(row[label_key]) for row in test_rows]
    raw = [float(row[score_key]) for row in test_rows]
    fitted = _fit_predict(
        calibrator_factory,
        train_rows,
        test_rows,
        score_key=score_key,
        label_key=label_key,
    )
    points = {
        name: (float(metric(raw, labels)), float(metric(fitted, labels)))
        for name, metric in metric_fns.items()
    }
    values: dict[str, dict[str, list[float]]] = {
        name: {"raw": [], "calibrated": [], "delta": []} for name in metric_fns
    }
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        train_boot = cluster_resample(
            train_rows, rng, group_key=group_key, nested_key=nested_key
        )
        test_boot = cluster_resample(
            test_rows, rng, group_key=group_key, nested_key=nested_key
        )
        boot_labels = [int(row[label_key]) for row in test_boot]
        boot_raw = [float(row[score_key]) for row in test_boot]
        boot_fitted = _fit_predict(
            calibrator_factory,
            train_boot,
            test_boot,
            score_key=score_key,
            label_key=label_key,
        )
        for name, metric in metric_fns.items():
            raw_value = float(metric(boot_raw, boot_labels))
            fitted_value = float(metric(boot_fitted, boot_labels))
            values[name]["raw"].append(raw_value)
            values[name]["calibrated"].append(fitted_value)
            values[name]["delta"].append(fitted_value - raw_value)

    metrics: dict[str, dict[str, Any]] = {}
    for name, (raw_point, fitted_point) in points.items():
        metrics[name] = {
            "raw": _estimate(raw_point, values[name]["raw"], alpha),
            "calibrated": _estimate(
                fitted_point, values[name]["calibrated"], alpha
            ),
            "delta_calibrated_minus_raw": _estimate(
                fitted_point - raw_point, values[name]["delta"], alpha
            ),
        }
    return {
        "metrics": metrics,
        "n_boot": n_boot,
        "n_train_rows": len(train_rows),
        "n_test_rows": len(test_rows),
        "n_train_pages": _group_count(train_rows, group_key),
        "n_test_pages": _group_count(test_rows, group_key),
        "resampling": "page_cluster" if nested_key is None else f"page_by_{nested_key}",
    }


def nested_transfer_metrics(
    source_train_rows: list[dict[str, Any]],
    target_train_rows: list[dict[str, Any]],
    target_test_rows: list[dict[str, Any]],
    calibrator_factory: CalibratorFactory,
    metric_fns: Mapping[str, MetricFn],
    *,
    score_key: str = "raw_conf",
    label_key: str = "correct",
    group_key: str = "image_id",
    nested_key: str | None = None,
    n_boot: int = 2000,
    seed: int = 20260101,
    equivalence_metric: str = "ece",
    equivalence_margins: tuple[float, ...] = (0.02, 0.01),
    paired_training: bool = False,
) -> dict[str, Any]:
    """Joint cross-source/in-domain comparison on one target test population."""
    if not metric_fns:
        raise ValueError("metric_fns must not be empty")
    if equivalence_metric not in metric_fns:
        raise ValueError("equivalence_metric must name one of metric_fns")
    if paired_training:
        source_train_rows, target_train_rows = align_paired_cluster_support(
            source_train_rows,
            target_train_rows,
            group_key=group_key,
            nested_key=nested_key,
        )
    target_labels = [int(row[label_key]) for row in target_test_rows]
    cross = _fit_predict(
        calibrator_factory,
        source_train_rows,
        target_test_rows,
        score_key=score_key,
        label_key=label_key,
    )
    in_domain = _fit_predict(
        calibrator_factory,
        target_train_rows,
        target_test_rows,
        score_key=score_key,
        label_key=label_key,
    )
    points = {
        name: (float(metric(cross, target_labels)), float(metric(in_domain, target_labels)))
        for name, metric in metric_fns.items()
    }
    values: dict[str, dict[str, list[float]]] = {
        name: {"cross": [], "in_domain": [], "delta": []} for name in metric_fns
    }
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        if paired_training:
            source_boot, target_train_boot = paired_cluster_resample(
                source_train_rows,
                target_train_rows,
                rng,
                group_key=group_key,
                nested_key=nested_key,
            )
        else:
            source_boot = cluster_resample(
                source_train_rows, rng, group_key=group_key, nested_key=nested_key
            )
            target_train_boot = cluster_resample(
                target_train_rows, rng, group_key=group_key, nested_key=nested_key
            )
        target_test_boot = cluster_resample(
            target_test_rows, rng, group_key=group_key, nested_key=nested_key
        )
        labels = [int(row[label_key]) for row in target_test_boot]
        cross_boot = _fit_predict(
            calibrator_factory,
            source_boot,
            target_test_boot,
            score_key=score_key,
            label_key=label_key,
        )
        in_domain_boot = _fit_predict(
            calibrator_factory,
            target_train_boot,
            target_test_boot,
            score_key=score_key,
            label_key=label_key,
        )
        for name, metric in metric_fns.items():
            cross_value = float(metric(cross_boot, labels))
            in_domain_value = float(metric(in_domain_boot, labels))
            values[name]["cross"].append(cross_value)
            values[name]["in_domain"].append(in_domain_value)
            values[name]["delta"].append(cross_value - in_domain_value)

    metrics: dict[str, dict[str, Any]] = {}
    for name, (cross_point, in_domain_point) in points.items():
        delta90 = _interval(values[name]["delta"], 0.10)
        delta95 = _interval(values[name]["delta"], 0.05)
        metrics[name] = {
            "cross": _estimate(cross_point, values[name]["cross"], 0.05),
            "in_domain": _estimate(in_domain_point, values[name]["in_domain"], 0.05),
            "delta_cross_minus_in_domain": {
                "point": cross_point - in_domain_point,
                "ci90": list(delta90),
                "ci95": list(delta95),
            },
        }
    equivalence_interval = metrics[equivalence_metric]["delta_cross_minus_in_domain"]["ci90"]
    equivalence = {
        str(margin): bool(
            equivalence_interval[0] >= -margin and equivalence_interval[1] <= margin
        )
        for margin in equivalence_margins
    }
    return {
        "metrics": metrics,
        "equivalence_metric": equivalence_metric,
        "equivalent": equivalence,
        "n_boot": n_boot,
        "n_source_train_pages": _group_count(source_train_rows, group_key),
        "n_target_train_pages": _group_count(target_train_rows, group_key),
        "n_target_test_pages": _group_count(target_test_rows, group_key),
        "n_target_test_rows": len(target_test_rows),
        "resampling": "page_cluster" if nested_key is None else f"page_by_{nested_key}",
        "training_cluster_pairing": "paired" if paired_training else "independent",
    }


def nested_paired_condition_metrics(
    train_pairs: list[dict[str, Any]],
    test_pairs: list[dict[str, Any]],
    calibrator_factory: CalibratorFactory,
    metric_fns: Mapping[str, MetricFn],
    *,
    group_key: str = "image_id",
    nested_key: str = "trace_seed",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> dict[str, Any]:
    """Compare clean and degraded calibration on identical Scope A-paired rows.

    Clean and degraded mappings are fitted separately on paired validation rows.
    Every bootstrap replicate resamples page/trace clusters jointly, refits both
    mappings, and computes clean, degraded, and paired degraded-minus-clean metrics.
    """
    if not train_pairs or not test_pairs:
        raise ValueError("paired validation and test rows must not be empty")
    if not metric_fns:
        raise ValueError("metric_fns must not be empty")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")

    def evaluate(
        train: list[dict[str, Any]], test: list[dict[str, Any]]
    ) -> dict[str, tuple[float, float, float, float, float, float]]:
        clean_labels = [int(row["clean_label"]) for row in test]
        degraded_labels = [int(row["degraded_label"]) for row in test]
        clean_raw = [float(row["clean_score"]) for row in test]
        degraded_raw = [float(row["degraded_score"]) for row in test]
        clean_fitted = _fit_predict(
            calibrator_factory,
            train,
            test,
            score_key="clean_score",
            label_key="clean_label",
        )
        degraded_fitted = _fit_predict(
            calibrator_factory,
            train,
            test,
            score_key="degraded_score",
            label_key="degraded_label",
        )
        evaluated = {}
        for name, metric in metric_fns.items():
            clean_raw_value = float(metric(clean_raw, clean_labels))
            degraded_raw_value = float(metric(degraded_raw, degraded_labels))
            clean_fitted_value = float(metric(clean_fitted, clean_labels))
            degraded_fitted_value = float(metric(degraded_fitted, degraded_labels))
            evaluated[name] = (
                clean_raw_value,
                degraded_raw_value,
                degraded_raw_value - clean_raw_value,
                clean_fitted_value,
                degraded_fitted_value,
                degraded_fitted_value - clean_fitted_value,
            )
        return evaluated

    points = evaluate(train_pairs, test_pairs)
    values: dict[str, dict[str, list[float]]] = {
        name: {
            "clean_raw": [],
            "degraded_raw": [],
            "raw_delta": [],
            "clean_calibrated": [],
            "degraded_calibrated": [],
            "calibrated_delta": [],
        }
        for name in metric_fns
    }
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        train_boot = cluster_resample(
            train_pairs, rng, group_key=group_key, nested_key=nested_key
        )
        test_boot = cluster_resample(
            test_pairs, rng, group_key=group_key, nested_key=nested_key
        )
        evaluated = evaluate(train_boot, test_boot)
        for name, result in evaluated.items():
            for key, value in zip(values[name], result, strict=True):
                values[name][key].append(value)

    metrics: dict[str, Any] = {}
    for name, point_values in points.items():
        metrics[name] = {
            "raw": {
                "clean": _estimate(point_values[0], values[name]["clean_raw"], alpha),
                "degraded": _estimate(
                    point_values[1], values[name]["degraded_raw"], alpha
                ),
                "delta_degraded_minus_clean": _estimate(
                    point_values[2], values[name]["raw_delta"], alpha
                ),
            },
            "calibrated": {
                "clean": _estimate(
                    point_values[3], values[name]["clean_calibrated"], alpha
                ),
                "degraded": _estimate(
                    point_values[4], values[name]["degraded_calibrated"], alpha
                ),
                "delta_degraded_minus_clean": _estimate(
                    point_values[5], values[name]["calibrated_delta"], alpha
                ),
            },
        }
    return {
        "metrics": metrics,
        "n_boot": n_boot,
        "n_validation_pairs": len(train_pairs),
        "n_test_pairs": len(test_pairs),
        "n_validation_pages": _group_count(train_pairs, group_key),
        "n_test_pages": _group_count(test_pairs, group_key),
        "resampling": f"paired_{group_key}_by_{nested_key}",
    }
