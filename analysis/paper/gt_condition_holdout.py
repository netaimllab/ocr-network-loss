"""Protocol-v2 leave-one-condition-out calibration stability analysis."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from docsemharq.calibration.calibrators import (
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureScaling,
)
from docsemharq.calibration.inference import nested_transfer_metrics
from docsemharq.calibration.reliability import (
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
)
from docsemharq.experiments.io import iter_jsonl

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
    parser.add_argument(
        "--allow-sparse",
        action="store_true",
        help=(
            "Permit pilot holdouts with fewer than two generated "
            "conditions. Outcome-empty Scope-A cells are always recorded as unevaluable "
            "and can never support a positive stability claim."
        ),
    )
    return parser.parse_args()


def _load(run_dir: Path, dataset: str, kind: str) -> list[dict[str, Any]]:
    path = run_dir / f"gt_{dataset}_{kind}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    common_fields = (
        "image_id",
        "split",
        "reconstruction_mode",
        "trace_seed",
        "loss_rate",
        "nominal_budget_bits",
        "codec",
        "burst_profile",
        "experiment_arm",
    )
    if kind == "samples":
        fields: tuple[str, ...] = (
            *common_fields,
            "matched",
            "budget_infeasible",
            "raw_conf",
            "correct",
        )
        rows = []
        for row in iter_jsonl(path):
            if (
                row.get("matched")
                and not row.get("budget_infeasible", False)
                and float(row.get("matching_iou_threshold", 0.50)) == 0.50
            ):
                projected = {field: row.get(field) for field in fields}
                projected["experiment_arm"] = row.get("experiment_arm") or "custom"
                rows.append(projected)
        return rows
    if kind == "detection":
        fields = (*common_fields, "n_gt", "n_predictions", "n_matched")
        rows = []
        for row in iter_jsonl(path):
            if float(row.get("matching_iou_threshold", 0.50)) == 0.50:
                projected = {field: row.get(field) for field in fields}
                projected["experiment_arm"] = row.get("experiment_arm") or "custom"
                rows.append(projected)
        return rows
    raise ValueError(f"unsupported protocol row kind: {kind}")


def _detection_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gt = sum(int(row["n_gt"]) for row in rows)
    predictions = sum(int(row["n_predictions"]) for row in rows)
    matched = sum(int(row["n_matched"]) for row in rows)
    return {
        "n_gt": gt,
        "n_predictions": predictions,
        "n_matched": matched,
        "precision": matched / predictions if predictions else None,
        "recall": matched / gt if gt else None,
    }


def _trace_support(rows: list[dict[str, Any]]) -> set[tuple[Any, Any]]:
    """Page/trace clusters used by the paired-training common-support restriction."""
    return {(row["image_id"], row.get("trace_seed")) for row in rows}


def _fit_distribution_by_cluster(
    rows: list[dict[str, Any]], support: set[tuple[Any, Any]]
) -> dict[
    tuple[Any, Any], tuple[Fraction, tuple[tuple[float, int, Fraction], ...]]
]:
    """Exact empirical score/label distribution within every paired cluster."""
    counts: dict[tuple[Any, Any], Counter[tuple[float, int]]] = {}
    for row in rows:
        cluster = (row["image_id"], row.get("trace_seed"))
        if cluster not in support:
            continue
        counts.setdefault(cluster, Counter())[
            (round(float(row["raw_conf"]), 12), int(row["correct"]))
        ] += 1
    total = sum(sum(cluster_counts.values()) for cluster_counts in counts.values())
    return {
        cluster: (
            Fraction(sum(cluster_counts.values()), total),
            tuple(
                (score, label, Fraction(count, sum(cluster_counts.values())))
                for (score, label), count in sorted(cluster_counts.items())
            ),
        )
        for cluster, cluster_counts in counts.items()
    }


def _holdout(
    samples: list[dict[str, Any]],
    detection: list[dict[str, Any]],
    *,
    mode: str,
    axis: str,
    n_boot: int,
    seed: int,
    allow_sparse: bool = False,
    skipped: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    mode_rows = [
        row
        for row in samples
        if row["matched"]
        and not row.get("budget_infeasible", False)
        and float(row.get("matching_iou_threshold", 0.50)) == 0.50
        and row["reconstruction_mode"] == mode
    ]
    detection_rows = [
        row
        for row in detection
        if row["reconstruction_mode"] == mode
        and float(row.get("matching_iou_threshold", 0.50)) == 0.50
    ]
    # Scope B contains the validator-enforced complete page-condition matrix.
    # Enumerating from matched Scope A rows could silently erase a condition with
    # zero matched predictions and incorrectly weaken the intersection-union rule.
    conditions = sorted(
        {row[axis] for row in detection_rows if row.get(axis) is not None}, key=str
    )
    if not conditions:
        return []
    if len(conditions) == 1:
        message = f"{mode}/{axis} holdout has fewer than two generated conditions"
        if not allow_sparse:
            raise ValueError(message)
        if skipped is not None:
            skipped.append(
                {
                    "mode": mode,
                    "axis": axis,
                    "held_out": conditions[0],
                    "degenerate": "single_generated_condition",
                    "reason": message,
                }
            )
        return []
    results = []
    for condition_index, held_out in enumerate(conditions):
        source_val = [
            row for row in mode_rows if row["split"] == "val" and row[axis] != held_out
        ]
        target_val = [
            row for row in mode_rows if row["split"] == "val" and row[axis] == held_out
        ]
        target_test = [
            row for row in mode_rows if row["split"] == "test" and row[axis] == held_out
        ]
        target_detection = [
            row
            for row in detection_rows
            if row["split"] == "test" and row[axis] == held_out
        ]
        source_detection = [
            row
            for row in detection_rows
            if row["split"] == "val" and row[axis] != held_out
        ]
        target_validation_detection = [
            row
            for row in detection_rows
            if row["split"] == "val" and row[axis] == held_out
        ]
        if not source_detection or not target_validation_detection or not target_detection:
            raise ValueError(
                f"generated Scope B matrix lacks a required {mode}/{axis}/{held_out} "
                "validation or test partition"
            )
        if not source_val or not target_val or not target_test:
            empty = [
                name
                for name, partition in (
                    ("source_val", source_val),
                    ("target_val", target_val),
                    ("target_test", target_test),
                )
                if not partition
            ]
            if skipped is not None:
                skipped.append(
                    {
                        "mode": mode,
                        "axis": axis,
                        "held_out": held_out,
                        "degenerate": "outcome_empty_scope_a",
                        "empty_partitions": empty,
                        "generated_scope_b_rows": {
                            "source_validation": len(source_detection),
                            "target_validation": len(target_validation_detection),
                            "target_test": len(target_detection),
                        },
                        "scope_b_target_test": _detection_summary(target_detection),
                        "positive_equivalence_claim_eligible": False,
                        "reason": (
                            "generated condition has no matched Scope-A rows in one or more "
                            "required partitions; calibration is undefined and the broad "
                            "stability claim fails"
                        ),
                    }
                )
            continue
        common_support = _trace_support(source_val) & _trace_support(target_val)
        if not common_support:
            if skipped is not None:
                skipped.append(
                    {
                        "mode": mode,
                        "axis": axis,
                        "held_out": held_out,
                        "degenerate": "no_common_paired_support",
                        "scope_b_target_test": _detection_summary(target_detection),
                        "positive_equivalence_claim_eligible": False,
                        "reason": (
                            "held-out and retained Scope-A rows share no page/trace cluster; "
                            "the broad stability claim fails"
                        ),
                    }
                )
            continue
        structural_identity = _fit_distribution_by_cluster(
            source_val, common_support
        ) == _fit_distribution_by_cluster(target_val, common_support)
        target_val_labels = {int(row["correct"]) for row in target_val}
        target_test_labels = {int(row["correct"]) for row in target_test}
        target_val_single_label = len(target_val_labels) < 2
        target_test_single_label = len(target_test_labels) < 2
        positive_claim_eligible = not (
            structural_identity or target_val_single_label or target_test_single_label
        )
        calibrator_results = {
            name: nested_transfer_metrics(
                source_val,
                target_val,
                target_test,
                factory,
                METRICS,
                nested_key="trace_seed",
                n_boot=n_boot,
                seed=seed + condition_index * 7919 + offset * 1009,
                paired_training=True,
            )
            for offset, (name, factory) in enumerate(CALIBRATORS.items())
        }
        results.append(
            {
                "held_out": held_out,
                "condition_stability_pass_0.02": bool(
                    positive_claim_eligible
                    and calibrator_results["isotonic"]["equivalent"]["0.02"]
                ),
                "diagnostics": {
                    "common_page_trace_clusters": len(common_support),
                    "structurally_identical_training_distributions": structural_identity,
                    "target_validation_labels": sorted(target_val_labels),
                    "target_test_labels": sorted(target_test_labels),
                    "target_validation_single_label": target_val_single_label,
                    "target_test_single_label": target_test_single_label,
                    "positive_equivalence_claim_eligible": positive_claim_eligible,
                    "interpretation": (
                        "ordinary paired transfer comparison"
                        if positive_claim_eligible
                        else (
                            "computed but structurally identical training distributions cannot "
                            "support a positive stability claim"
                            if structural_identity
                            else "computed one-class target; failure counts against stability, "
                            "but passing equivalence cannot support a positive stability claim"
                        )
                    ),
                },
                "scope_b_target_test": _detection_summary(target_detection),
                "calibrators": calibrator_results,
            }
        )
    return results


def main() -> None:
    args = _parse_args()
    report: dict[str, Any] = {
        "interpretation": (
            "Equivalence compares a calibrator fit without the held condition against a "
            "condition-specific calibrator on identical target test rows. Structurally identical "
            "or one-class targets are computed and disclosed but cannot provide affirmative "
            "evidence for a broad stability claim."
        ),
        "n_boot": args.n_boot,
        "allow_sparse": args.allow_sparse,
        "skipped_conditions": [],
        "datasets": {},
    }
    skipped_conditions: list[dict[str, Any]] = report["skipped_conditions"]
    for dataset_index, dataset in enumerate(args.datasets):
        samples = _load(args.run_dir, dataset, "samples")
        detection = _load(args.run_dir, dataset, "detection")
        # Detection rows, unlike Scope A samples, retain conditions and modes even
        # when the recognizer emits no match (or no prediction at all).
        modes = sorted(
            {
                row["reconstruction_mode"]
                for row in detection
                if row["reconstruction_mode"] != "clean"
            }
        )
        primary_samples = [
            row
            for row in samples
            if row.get("experiment_arm", "custom") in {"primary", "custom"}
        ]
        primary_detection = [
            row
            for row in detection
            if row.get("experiment_arm", "custom") in {"primary", "custom"}
        ]
        codec_samples = [row for row in samples if row.get("experiment_arm") == "codec_holdout"]
        codec_detection = [
            row for row in detection if row.get("experiment_arm") == "codec_holdout"
        ]
        codec_budgets = {row["nominal_budget_bits"] for row in codec_samples}
        codec_losses = {row["loss_rate"] for row in codec_samples}
        codec_samples.extend(
            row
            for row in primary_samples
            if row["codec"] == "webp"
            and row["nominal_budget_bits"] in codec_budgets
            and row["loss_rate"] in codec_losses
            and row["reconstruction_mode"] in {"full_page", "tiled"}
        )
        codec_detection.extend(
            row
            for row in primary_detection
            if row["codec"] == "webp"
            and row["nominal_budget_bits"] in codec_budgets
            and row["loss_rate"] in codec_losses
            and row["reconstruction_mode"] in {"full_page", "tiled"}
        )
        burst_samples = [row for row in samples if row.get("experiment_arm") == "burst_holdout"]
        burst_detection = [
            row for row in detection if row.get("experiment_arm") == "burst_holdout"
        ]

        dataset_report: dict[str, Any] = {}
        dataset_skips: list[dict[str, Any]] = []
        for mode_index, mode in enumerate(modes):
            base_seed = args.seed + dataset_index * 100_003 + mode_index * 10_007
            mode_report: dict[str, Any] = {
                "primary": {
                    "leave_one_loss_out": _holdout(
                        primary_samples,
                        primary_detection,
                        mode=mode,
                        axis="loss_rate",
                        n_boot=args.n_boot,
                        seed=base_seed,
                        allow_sparse=args.allow_sparse,
                        skipped=dataset_skips,
                    ),
                    "leave_one_budget_out": _holdout(
                        primary_samples,
                        primary_detection,
                        mode=mode,
                        axis="nominal_budget_bits",
                        n_boot=args.n_boot,
                        seed=base_seed + 101,
                        allow_sparse=args.allow_sparse,
                        skipped=dataset_skips,
                    ),
                }
            }
            codec_holdout = _holdout(
                codec_samples,
                codec_detection,
                mode=mode,
                axis="codec",
                n_boot=args.n_boot,
                seed=base_seed + 211,
                allow_sparse=args.allow_sparse,
                skipped=dataset_skips,
            )
            if codec_holdout:
                mode_report["codec_holdout"] = codec_holdout
            burst_holdout = _holdout(
                burst_samples,
                burst_detection,
                mode=mode,
                axis="burst_profile",
                n_boot=args.n_boot,
                seed=base_seed + 307,
                allow_sparse=args.allow_sparse,
                skipped=dataset_skips,
            )
            if burst_holdout:
                mode_report["burst_profile_holdout"] = burst_holdout
            dataset_report[mode] = mode_report
        for record in dataset_skips:
            record["dataset"] = dataset
        skipped_conditions.extend(dataset_skips)
        report["datasets"][dataset] = dataset_report
    evaluated = [
        entry
        for modes in report["datasets"].values()
        for mode_result in modes.values()
        for family, payload in mode_result.items()
        for entries in (payload.values() if family == "primary" else (payload,))
        for entry in entries
    ]
    report["claim_gate"] = {
        "rule": (
            "every prespecified holdout must be evaluable, eligible for affirmative evidence, "
            "and isotonic-equivalent within +/-0.02"
        ),
        "n_evaluated": len(evaluated),
        "n_unevaluable": len(skipped_conditions),
        "broad_condition_stability": bool(evaluated)
        and not skipped_conditions
        and all(entry["condition_stability_pass_0.02"] for entry in evaluated),
    }
    output = args.output or args.run_dir / "analysis" / "gt_condition_holdout.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
