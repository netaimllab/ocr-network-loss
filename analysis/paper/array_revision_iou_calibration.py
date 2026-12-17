"""Report descriptive raw and isotonic calibration at alternate matching thresholds."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from sklearn.isotonic import IsotonicRegression

from docsemharq.experiments.manifests import sha256_file
from paper.array_revision_diagnostics import MODES, metrics


def summarize(rows):
    results = {}
    for dataset in ("sroie", "funsd"):
        for threshold in (.3, .7):
            for mode in MODES:
                cell = [r for r in rows if r["dataset"] == dataset
                        and r["matching_iou_threshold"] == threshold and r["reconstruction_mode"] == mode]
                train = [r for r in cell if r["split"] == "val"]
                test = [r for r in cell if r["split"] == "test"]
                if not train or not test:
                    raise ValueError(f"Empty calibration cell: {dataset}/{threshold}/{mode}")
                model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
                    [r["raw_conf"] for r in train], [r["correct"] for r in train])
                x, y = [r["raw_conf"] for r in test], [r["correct"] for r in test]
                raw, calibrated = metrics(x, y), metrics(model.predict(x), y)
                results[f"{dataset}/{threshold}/{mode}"] = {
                    "validation_rows": len(train), "test_rows": len(test),
                    "validation_pages": len({r["image_id"] for r in train}),
                    "test_pages": len({r["image_id"] for r in test}),
                    "raw": raw, "isotonic": calibrated,
                    "all_three_lower": all(calibrated[m] < raw[m] for m in raw),
                }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new output filename")
    manifest = json.loads((args.data / "manifest.json").read_text())
    rows = []
    for name, digest in manifest["files"].items():
        if sha256_file(args.data / name) != digest:
            raise ValueError(f"Observation hash mismatch: {name}")
        rows.extend(pq.read_table(args.data / name).to_pylist())
    results = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"status": "complete", "scope": "descriptive_point_estimates",
        "script_sha256": sha256_file(Path(__file__)),
        "input_manifest_sha256": sha256_file(args.data / "manifest.json"), "cells": results},
        indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"Complete: {len(results)} calibration cells; all three lower in "
          f"{sum(r['all_three_lower'] for r in results.values())}")


if __name__ == "__main__":
    main()
