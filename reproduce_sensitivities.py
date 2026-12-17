"""Reproduce matching-threshold calibration and secondary domain-transfer results."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from compare_results import compare_results

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/sensitivities")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Output directory already exists; use --output with a new directory")
    output.mkdir(parents=True)
    subprocess.run([sys.executable, str(ROOT / "verify_package.py")], check=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "analysis/src"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    difference = 0.
    jobs = [("iou_calibration", "cells", "array_revision_iou_calibration", "--data", ROOT / "data/iou"),
            ("domain_comparators", "contrasts", "array_revision_domain_comparators", "--projection", ROOT / "data/projection")]
    for name, key, module, flag, data in jobs:
        with (output / f"{name}.log").open("x") as log:
            subprocess.run([sys.executable, "-m", f"paper.{module}", flag, str(data),
                            "--output", str(output / f"{name}.json")],
                           cwd=ROOT / "analysis", env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        actual = json.loads((output / f"{name}.json").read_text())
        expected = json.loads((ROOT / f"results/{name}.json").read_text())
        if actual["status"] != "complete":
            raise ValueError(f"Incomplete analysis: {name}")
        difference = max(difference, compare_results(actual[key], expected[key], name))
    subprocess.run([sys.executable, "-m", "paper.array_revision_sensitivity_tables",
                    "--iou", str(output / "iou_calibration.json"),
                    "--domain", str(output / "domain_comparators.json"),
                    "--output", str(output / "tables")], cwd=ROOT / "analysis", env=env, check=True)
    (output / "verification.json").write_text(json.dumps({
        "status": "pass", "iou_cells": 16, "domain_comparisons": 16,
        "maximum_absolute_difference": difference,
    }, indent=2) + "\n")
    print(f"PASS: 16 IoU cells and 16 domain comparisons; maximum difference {difference:.3g}")


if __name__ == "__main__":
    main()
