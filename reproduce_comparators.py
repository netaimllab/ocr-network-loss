"""Reproduce the 16 Platt/temperature-versus-raw comparisons and their tables."""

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
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/comparators")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Output directory already exists; use --output with a new directory")
    output.mkdir(parents=True)
    subprocess.run([sys.executable, str(ROOT / "verify_package.py")], check=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "analysis/src"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    target = output / "comparators.json"
    with (output / "analysis.log").open("x") as log:
        subprocess.run([sys.executable, "-m", "paper.array_revision_comparators",
                        "--projection", str(ROOT / "data/projection"), "--output", str(target)],
                       cwd=ROOT / "analysis", env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    actual = json.loads(target.read_text())
    expected = json.loads((ROOT / "results/comparator_intervals.json").read_text())
    if actual["status"] != "complete":
        raise ValueError("Incomplete comparator analysis")
    difference = compare_results(actual["contrasts"], expected["contrasts"], "comparators")
    subprocess.run([sys.executable, "-m", "paper.array_revision_comparator_tables",
                    "--input", str(target), "--output", str(output / "comparator_results.tex")],
                   cwd=ROOT / "analysis", env=env, check=True)
    (output / "verification.json").write_text(json.dumps({
        "status": "pass", "comparisons": len(actual["contrasts"]),
        "paired_metric_intervals": 48, "maximum_absolute_difference": difference,
    }, indent=2) + "\n")
    print(f"PASS: 16 comparator contrasts, 48 metric intervals; maximum difference {difference:.3g}")


if __name__ == "__main__":
    main()
