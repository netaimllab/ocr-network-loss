"""Protocol-v2 score-interface transfer on identical oracle GT crops."""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--dataset", default="sroie", choices=("sroie", "funsd"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260101)
    return parser.parse_args()


def _load(run_dir: Path, backbone: str, dataset: str) -> list[dict[str, Any]]:
    path = run_dir / f"gtrec_{backbone}_{dataset}_samples.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing score-interface rows: {path}")
    fields = (
        "image_id",
        "gt_id",
        "split",
        "reconstruction_mode",
        "codec",
        "nominal_budget_bits",
        "loss_rate",
        "trace_seed",
        "raw_conf",
        "correct",
        "confidence_interface",
    )
    rows = []
    for row_index, row in enumerate(iter_jsonl(path)):
        if row.get("budget_infeasible"):
            raise ValueError(f"{backbone} score row {row_index} is budget-infeasible")
        rows.append({field: row.get(field) for field in fields})
    return rows


def _unit(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["image_id"],
        row["gt_id"],
        row["split"],
        row["reconstruction_mode"],
        row["codec"],
        row["nominal_budget_bits"],
        row["loss_rate"],
        row["trace_seed"],
    )


def _validate_identical_units(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> None:
    left_units = {_unit(row) for row in left}
    right_units = {_unit(row) for row in right}
    if len(left_units) != len(left) or len(right_units) != len(right):
        raise ValueError("duplicate oracle unit in score-interface rows")
    if left_units != right_units:
        raise ValueError(
            "Paddle and TrOCR rows do not contain identical page/GT/condition units "
            f"(left-only={len(left_units - right_units)}, right-only={len(right_units - left_units)})"
        )


def _direction(
    source: list[dict[str, Any]],
    target: list[dict[str, Any]],
    mode: str,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    source_val = [
        row for row in source if row["split"] == "val" and row["reconstruction_mode"] == mode
    ]
    target_val = [
        row for row in target if row["split"] == "val" and row["reconstruction_mode"] == mode
    ]
    target_test = [
        row for row in target if row["split"] == "test" and row["reconstruction_mode"] == mode
    ]
    if not source_val or not target_val or not target_test:
        raise ValueError(f"mode {mode!r} lacks source-val/target-val/target-test rows")
    nested_key = None if mode == "clean" else "trace_seed"
    return {
        calibrator_name: nested_transfer_metrics(
            source_val,
            target_val,
            target_test,
            calibrator_factory,
            METRICS,
            nested_key=nested_key,
            n_boot=n_boot,
            seed=seed + offset * 1009,
            paired_training=True,
        )
        for offset, (calibrator_name, calibrator_factory) in enumerate(CALIBRATORS.items())
    }


def main() -> None:
    args = _parse_args()
    paddle = _load(args.run_dir, "paddle", args.dataset)
    trocr = _load(args.run_dir, "trocr", args.dataset)
    _validate_identical_units(paddle, trocr)
    modes = sorted(
        {row["reconstruction_mode"] for row in paddle}
        & {row["reconstruction_mode"] for row in trocr}
    )
    report = {
        "scope": "score-interface transfer on oracle GT crops; not recognizer causality",
        "estimand": (
            "all identical oracle page/GT/condition/trace units in the frozen reduced matrix; "
            "no recognizer-output de-duplication"
        ),
        "weighting": "one contribution per archived paired oracle unit",
        "dataset": args.dataset,
        "n_boot": args.n_boot,
        "n_paired_units": len(paddle),
        "outcome_based_dedup": False,
        "paddle_confidence_interface": sorted({row["confidence_interface"] for row in paddle}),
        "trocr_confidence_interface": sorted({row["confidence_interface"] for row in trocr}),
        "directions": {
            "paddle_score_to_trocr_score": {
                mode: _direction(
                    paddle,
                    trocr,
                    mode,
                    n_boot=args.n_boot,
                    seed=args.seed + 17,
                )
                for mode in modes
            },
            "trocr_score_to_paddle_score": {
                mode: _direction(
                    trocr,
                    paddle,
                    mode,
                    n_boot=args.n_boot,
                    seed=args.seed + 31,
                )
                for mode in modes
            },
        },
    }
    output = args.output or args.run_dir / "analysis" / f"gt_score_interface_{args.dataset}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
