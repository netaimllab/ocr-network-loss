"""Protocol-v2 calibration and bidirectional transfer analysis."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from docsemharq.calibration.calibrators import (
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureScaling,
)
from docsemharq.calibration.ground_truth import region_correct_vs_gt
from docsemharq.calibration.inference import (
    nested_calibration_metrics,
    nested_paired_condition_metrics,
    nested_transfer_metrics,
    pair_condition_rows,
)
from docsemharq.calibration.reliability import (
    adaptive_calibration_error,
    area_under_risk_coverage,
    calibration_intercept_slope,
    coverage_at_target_risk,
    expected_calibration_error,
    max_calibration_error,
    negative_log_likelihood,
    risk_coverage_curve,
)
from docsemharq.calibration.reliability import brier_score
from docsemharq.experiments.io import iter_jsonl, read_json
from docsemharq.protocol import is_supported_protocol

METRICS = {
    "ece": expected_calibration_error,
    "brier": brier_score,
    "nll": negative_log_likelihood,
}
CALIBRATORS = {
    "isotonic": IsotonicCalibrator,
    "platt": PlattCalibrator,
    "scalar_score_temperature": TemperatureScaling,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--datasets", nargs="+", default=["sroie", "funsd"])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260101)
    return parser.parse_args()


def _load_rows(
    run_dir: Path,
    dataset: str,
    *,
    run_id: str,
    purpose: str,
    protocol_version: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = run_dir / f"gt_{dataset}_samples.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing protocol-v2 samples: {path}")
    required = {
        "image_id",
        "split",
        "matched",
        "gt_id",
        "raw_conf",
        "correct",
        "reconstruction_mode",
        "confidence_interface",
        "model_revision",
        "protocol_version",
        "run_id",
    }
    projected_fields = (
        "image_id",
        "split",
        "matched",
        "gt_id",
        "raw_conf",
        "correct",
        "reconstruction_mode",
        "codec",
        "nominal_budget_bits",
        "loss_rate",
        "channel_model",
        "burst_profile",
        "trace_seed",
        "budget_infeasible",
        "matching_iou_threshold",
        "experiment_arm",
    )
    selected: list[dict[str, Any]] = []
    total_rows = 0
    matched_rows = 0
    infeasible_rows = 0
    pages: set[str] = set()
    for row_index, row in enumerate(iter_jsonl(path)):
        total_rows += 1
        missing = sorted(required - row.keys())
        if missing:
            raise ValueError(f"{dataset} row {row_index} lacks fields: {missing}")
        if row["run_id"] != run_id or row["protocol_version"] != protocol_version:
            raise ValueError(f"{dataset} row {row_index} has mixed run/protocol provenance")
        if str(row["model_revision"]).startswith("unverified"):
            raise ValueError(f"{dataset} row {row_index} has an unverified model revision")
        if row["split"] not in {"val", "test"}:
            raise ValueError(f"{dataset} row {row_index} is outside canonical val/test splits")
        pages.add(str(row["image_id"]))
        matched_rows += int(bool(row["matched"]))
        infeasible = bool(
            row["reconstruction_mode"] != "clean" and row.get("budget_infeasible")
        )
        infeasible_rows += int(infeasible)
        if not row["matched"] or infeasible:
            continue
        if row.get("experiment_arm", "custom") not in {"primary", "custom"}:
            continue
        projected = {field: row.get(field) for field in projected_fields}
        projected["experiment_arm"] = row.get("experiment_arm") or "custom"
        if float(row.get("matching_iou_threshold", 0.50)) == 0.50:
            gt_text = str(row.get("gt_text", ""))
            recon_text = str(row.get("recon_text", ""))
            projected["correct_ned_0.0"] = int(
                region_correct_vs_gt(gt_text, recon_text, ned_threshold=0.0)
            )
            projected["correct_ned_0.05"] = int(
                region_correct_vs_gt(gt_text, recon_text, ned_threshold=0.05)
            )
            projected["correct_ned_0.2"] = int(
                region_correct_vs_gt(gt_text, recon_text, ned_threshold=0.20)
            )
        selected.append(projected)
    if purpose == "confirmatory" and infeasible_rows:
        raise ValueError(
            f"confirmatory {dataset} run contains {infeasible_rows} budget-infeasible rows"
        )
    return selected, {
        "rows": total_rows,
        "matched_rows": matched_rows,
        "budget_infeasible_rows": infeasible_rows,
        "pages": len(pages),
        "analysis_rows_retained": len(selected),
        "analysis_projection": "matched feasible primary-arm rows; compact fields",
    }


def _load_detection(run_dir: Path, dataset: str) -> list[dict[str, Any]]:
    path = run_dir / f"gt_{dataset}_detection.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing protocol-v2 Scope B rows: {path}")
    projected_fields = (
        "image_id",
        "split",
        "trace_seed",
        "n_gt",
        "n_predictions",
        "n_matched",
        "reconstruction_mode",
        "codec",
        "nominal_budget_bits",
        "loss_rate",
        "channel_model",
        "burst_profile",
        "experiment_arm",
    )
    rows = []
    for row in iter_jsonl(path):
        arm = row.get("experiment_arm") or "custom"
        if (
            float(row.get("matching_iou_threshold", 0.50)) == 0.50
            and arm in {"primary", "custom"}
        ):
            projected = {field: row.get(field) for field in projected_fields}
            projected["experiment_arm"] = arm
            rows.append(projected)
    return rows


def _scope_a(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["matched"]
        and not row.get("budget_infeasible", False)
        and float(row.get("matching_iou_threshold", 0.50)) == 0.50
    ]


def _primary_scope_a(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row for row in _scope_a(rows) if row.get("experiment_arm", "custom") in {"primary", "custom"}
    ]


def _fit_predict(factory, train: list[dict[str, Any]], test: list[dict[str, Any]]) -> list[float]:
    labels = [int(row["correct"]) for row in train]
    if len(set(labels)) == 1:
        return [float(labels[0])] * len(test)
    calibrator = factory().fit([float(row["raw_conf"]) for row in train], labels)
    return [float(value) for value in calibrator.predict([row["raw_conf"] for row in test])]


def _secondary_metrics(scores: list[float], labels: list[int]) -> dict[str, Any]:
    return {
        "ace": adaptive_calibration_error(scores, labels),
        "mce": max_calibration_error(scores, labels),
        "ece_bin_sensitivity": {
            str(n_bins): expected_calibration_error(scores, labels, n_bins)
            for n_bins in (10, 15, 20, 30)
        },
        "calibration_intercept_slope": calibration_intercept_slope(scores, labels),
        "aurc": area_under_risk_coverage(scores, labels),
        "risk_at_matched_coverage": risk_coverage_curve(
            scores, labels, [0.25, 0.50, 0.75, 1.0]
        ),
        "coverage_at_target_risk": [
            coverage_at_target_risk(scores, labels, risk) for risk in (0.05, 0.10, 0.20)
        ],
    }


def _point_metrics(scores: list[float], labels: list[int]) -> dict[str, float]:
    return {name: float(metric(scores, labels)) for name, metric in METRICS.items()}


def _label_sensitivity(
    mode_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for threshold in (0.0, 0.05, 0.20):
        relabeled = [
            {
                **row,
                "correct": int(
                    row[f"correct_ned_{threshold}"]
                    if f"correct_ned_{threshold}" in row
                    else region_correct_vs_gt(
                        str(row.get("gt_text", "")),
                        str(row.get("recon_text", "")),
                        ned_threshold=threshold,
                    )
                ),
            }
            for row in mode_rows
        ]
        train = [row for row in relabeled if row["split"] == "val"]
        test = [row for row in relabeled if row["split"] == "test"]
        labels = [int(row["correct"]) for row in test]
        raw = [float(row["raw_conf"]) for row in test]
        output[str(threshold)] = {
            "definition": "exact normalized match" if threshold == 0.0 else f"NED<={threshold}",
            "n_test_rows": len(test),
            "test_positive_rate": sum(labels) / len(labels),
            "raw": _point_metrics(raw, labels),
            "calibrated": {
                name: _point_metrics(_fit_predict(factory, train, test), labels)
                for name, factory in CALIBRATORS.items()
            },
        }
    return output


def _condition_key(row: dict[str, Any]) -> str:
    if row["reconstruction_mode"] == "clean":
        return "clean"
    channel = (
        f"GE={row.get('burst_profile')}"
        if row.get("channel_model") == "gilbert_elliott"
        else f"L={row['loss_rate']}"
    )
    return (
        f"{row.get('experiment_arm', 'custom')}|{row['reconstruction_mode']}|"
        f"{row['codec']}|B={row['nominal_budget_bits']}|{channel}"
    )


def _analyze_mode(
    rows: list[dict[str, Any]], mode: str, *, n_boot: int, seed: int
) -> dict[str, Any]:
    mode_rows = [row for row in _primary_scope_a(rows) if row["reconstruction_mode"] == mode]
    train = [row for row in mode_rows if row["split"] == "val"]
    test = [row for row in mode_rows if row["split"] == "test"]
    if not train or not test:
        raise ValueError(f"mode {mode!r} lacks canonical validation or test rows")
    # The frozen grid defines the analysis distribution. Every observed
    # page-condition-trace row is retained, including deterministic repetitions,
    # and stochastic channel modes resample complete trace clusters within pages.
    nested_key = None if mode == "clean" else "trace_seed"
    labels = [int(row["correct"]) for row in test]
    raw = [float(row["raw_conf"]) for row in test]
    output: dict[str, Any] = {
        "estimand": (
            "all matched emitted predictions under the frozen page-condition-trace design; "
            "no recognizer-output de-duplication"
        ),
        "weighting": (
            "one contribution per archived Scope-A row; the condition grid and trace seeds are "
            "balanced by design, while matched-region counts remain outcome-dependent"
        ),
        "outcome_based_dedup": False,
        "n_validation_pages": len({row["image_id"] for row in train}),
        "n_test_pages": len({row["image_id"] for row in test}),
        "n_validation_rows": len(train),
        "n_test_rows": len(test),
        "n_validation_page_trace_clusters": len(
            {(row["image_id"], row.get("trace_seed")) for row in train}
        ),
        "n_test_page_trace_clusters": len(
            {(row["image_id"], row.get("trace_seed")) for row in test}
        ),
        "test_positive_rate": sum(labels) / len(labels),
        "raw_secondary": _secondary_metrics(raw, labels),
        "calibrators": {},
        "label_sensitivity_descriptive": _label_sensitivity(mode_rows),
    }
    for offset, (name, factory) in enumerate(CALIBRATORS.items()):
        nested = nested_calibration_metrics(
            train,
            test,
            factory,
            METRICS,
            nested_key=nested_key,
            n_boot=n_boot,
            seed=seed + offset * 1009,
        )
        fitted = _fit_predict(factory, train, test)
        nested["secondary"] = _secondary_metrics(fitted, labels)
        output["calibrators"][name] = nested

    # Condition-level point estimates use the mode-fitted calibrators. These are
    # descriptive; confirmatory uncertainty is the nested mode-level analysis above.
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in test:
        by_condition[_condition_key(row)].append(row)
    output["condition_points"] = {}
    fitted_by_name = {name: _fit_predict(factory, train, test) for name, factory in CALIBRATORS.items()}
    row_position = {id(row): index for index, row in enumerate(test)}
    for condition, condition_rows in sorted(by_condition.items()):
        indices = [row_position[id(row)] for row in condition_rows]
        condition_labels = [labels[index] for index in indices]
        condition_raw = [raw[index] for index in indices]
        output["condition_points"][condition] = {
            "n_rows": len(indices),
            "n_pages": len({row["image_id"] for row in condition_rows}),
            "raw": {name: metric(condition_raw, condition_labels) for name, metric in METRICS.items()},
            "calibrated": {
                calibrator: {
                    metric_name: metric(
                        [predictions[index] for index in indices], condition_labels
                    )
                    for metric_name, metric in METRICS.items()
                }
                for calibrator, predictions in fitted_by_name.items()
            },
        }
    return output


def _detection_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_gt = sum(int(row["n_gt"]) for row in rows)
    n_predictions = sum(int(row["n_predictions"]) for row in rows)
    n_matched = sum(int(row["n_matched"]) for row in rows)
    return {
        "page_condition_rows": len(rows),
        "pages": len({row["image_id"] for row in rows}),
        "n_gt": n_gt,
        "n_predictions": n_predictions,
        "n_matched": n_matched,
        "precision": n_matched / n_predictions if n_predictions else None,
        "recall": n_matched / n_gt if n_gt else None,
    }


def _paired_detection_summaries(
    clean_rows: list[dict[str, Any]], degraded_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare Scope B on the degraded condition's exact page-trace support."""
    clean_by_page = {str(row["image_id"]): row for row in clean_rows}
    if len(clean_by_page) != len(clean_rows):
        raise ValueError("duplicate clean Scope B page")
    repeated_clean: list[dict[str, Any]] = []
    support: set[tuple[str, Any]] = set()
    for row in degraded_rows:
        page_id = str(row["image_id"])
        unit = (page_id, row.get("trace_seed"))
        if unit in support:
            raise ValueError(f"duplicate degraded Scope B page/trace: {unit}")
        support.add(unit)
        if page_id not in clean_by_page:
            raise ValueError(f"degraded Scope B page lacks clean anchor: {page_id}")
        repeated_clean.append(clean_by_page[page_id])
    return {
        "support": "identical degraded page-trace units; clean anchor repeated per trace",
        "page_trace_units": len(support),
        "clean": _detection_summary(repeated_clean),
        "degraded": _detection_summary(degraded_rows),
    }


def _paired_degradation(
    rows: list[dict[str, Any]],
    detection_rows: list[dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    scope_a = _primary_scope_a(rows)
    clean = [row for row in scope_a if row["reconstruction_mode"] == "clean"]
    degraded_by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scope_a:
        if row["reconstruction_mode"] != "clean":
            degraded_by_condition[_condition_key(row)].append(row)

    primary_detection = [
        row
        for row in detection_rows
        if float(row.get("matching_iou_threshold", 0.50)) == 0.50
        and row.get("experiment_arm", "custom") in {"primary", "custom"}
        and row["split"] == "test"
    ]
    clean_detection = [
        row for row in primary_detection if row["reconstruction_mode"] == "clean"
    ]
    detection_by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in primary_detection:
        if row["reconstruction_mode"] != "clean":
            detection_by_condition[_condition_key(row)].append(row)

    output: dict[str, Any] = {}
    for condition_index, (condition, degraded) in enumerate(
        sorted(degraded_by_condition.items())
    ):
        train_pairs = pair_condition_rows(
            [row for row in clean if row["split"] == "val"],
            [row for row in degraded if row["split"] == "val"],
        )
        test_pairs = pair_condition_rows(
            [row for row in clean if row["split"] == "test"],
            [row for row in degraded if row["split"] == "test"],
        )
        if not train_pairs or not test_pairs:
            raise ValueError(f"condition {condition!r} has no paired validation/test units")
        output[condition] = {
            "scope": "common GT units detected in both clean and degraded inputs",
            "primary_calibrator": "isotonic",
            "scope_b": _paired_detection_summaries(
                clean_detection, detection_by_condition[condition]
            ),
            "comparison": nested_paired_condition_metrics(
                train_pairs,
                test_pairs,
                IsotonicCalibrator,
                METRICS,
                n_boot=n_boot,
                seed=seed + condition_index * 7919,
            ),
        }
    return output


def _matching_sensitivity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    thresholds = sorted({float(row.get("matching_iou_threshold", 0.50)) for row in rows})
    modes = sorted({str(row["reconstruction_mode"]) for row in rows})
    for threshold in thresholds:
        threshold_output: dict[str, Any] = {}
        for mode in modes:
            selected = [
                row
                for row in rows
                if row["matched"]
                and not row.get("budget_infeasible", False)
                and float(row.get("matching_iou_threshold", 0.50)) == threshold
                and row.get("experiment_arm", "custom") in {"primary", "custom"}
                and row["reconstruction_mode"] == mode
            ]
            train = [row for row in selected if row["split"] == "val"]
            test = [row for row in selected if row["split"] == "test"]
            if not train or not test:
                continue
            labels = [int(row["correct"]) for row in test]
            raw = [float(row["raw_conf"]) for row in test]
            threshold_output[mode] = {
                "n_test_rows": len(test),
                "n_test_pages": len({row["image_id"] for row in test}),
                "raw": _point_metrics(raw, labels),
                "isotonic": _point_metrics(
                    _fit_predict(IsotonicCalibrator, train, test), labels
                ),
            }
        output[str(threshold)] = threshold_output
    return output


def _transfer_direction(
    source: list[dict[str, Any]],
    target: list[dict[str, Any]],
    mode: str,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    source_train = [
        row
        for row in _primary_scope_a(source)
        if row["split"] == "val" and row["reconstruction_mode"] == mode
    ]
    target_train = [
        row
        for row in _primary_scope_a(target)
        if row["split"] == "val" and row["reconstruction_mode"] == mode
    ]
    target_test = [
        row
        for row in _primary_scope_a(target)
        if row["split"] == "test" and row["reconstruction_mode"] == mode
    ]
    if not source_train or not target_train or not target_test:
        raise ValueError(f"transfer mode {mode!r} lacks source-val/target-val/target-test rows")
    nested_key = None if mode == "clean" else "trace_seed"
    return {
        name: nested_transfer_metrics(
            source_train,
            target_train,
            target_test,
            factory,
            METRICS,
            nested_key=nested_key,
            n_boot=n_boot,
            seed=seed + offset * 1009,
        )
        for offset, (name, factory) in enumerate(CALIBRATORS.items())
    }


def main() -> None:
    args = _parse_args()
    manifest_path = args.run_dir / "run_manifest.json"
    manifest = read_json(manifest_path)
    configuration = manifest.get("configuration", {})
    if manifest.get("status") != "complete":
        raise SystemExit(f"generation run is not complete: {manifest_path}")
    run_id = str(configuration["run_id"])
    purpose = str(configuration["purpose"])
    protocol_version = str(configuration.get("protocol_version", ""))
    if not is_supported_protocol(protocol_version, purpose):
        raise SystemExit(
            "analysis requires a supported protocol version/purpose combination"
        )

    loaded = {
        dataset: _load_rows(
            args.run_dir,
            dataset,
            run_id=run_id,
            purpose=purpose,
            protocol_version=protocol_version,
        )
        for dataset in args.datasets
    }
    data = {dataset: value[0] for dataset, value in loaded.items()}
    detection_data = {
        dataset: _load_detection(args.run_dir, dataset) for dataset in args.datasets
    }
    validation = {dataset: value[1] for dataset, value in loaded.items()}
    modes = sorted(
        set.intersection(
            *[
                {row["reconstruction_mode"] for row in _primary_scope_a(rows)}
                for rows in data.values()
            ]
        )
    )
    report: dict[str, Any] = {
        "protocol_version": protocol_version,
        "run_id": run_id,
        "purpose": purpose,
        "n_boot": args.n_boot,
        "validation": validation,
        "in_domain": {},
        "cross_domain": {},
        "paired_degradation": {},
        "matching_iou_sensitivity_descriptive": {},
    }
    for dataset, rows in data.items():
        report["in_domain"][dataset] = {
            mode: _analyze_mode(rows, mode, n_boot=args.n_boot, seed=args.seed)
            for mode in modes
        }
        report["paired_degradation"][dataset] = _paired_degradation(
            rows,
            detection_data[dataset],
            n_boot=args.n_boot,
            seed=args.seed + 50_003,
        )
        report["matching_iou_sensitivity_descriptive"][dataset] = _matching_sensitivity(rows)
    if len(data) == 2:
        first, second = data
        report["cross_domain"][f"{first}_to_{second}"] = {
            mode: _transfer_direction(
                data[first], data[second], mode, n_boot=args.n_boot, seed=args.seed + 17
            )
            for mode in modes
        }
        report["cross_domain"][f"{second}_to_{first}"] = {
            mode: _transfer_direction(
                data[second], data[first], mode, n_boot=args.n_boot, seed=args.seed + 31
            )
            for mode in modes
        }

    output = args.output or args.run_dir / "analysis" / "gt_calibration_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
