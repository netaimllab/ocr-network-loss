"""Recompute condition and secondary tables and render the transfer summaries."""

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
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/tables")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Output directory already exists; use --output with a new directory")
    subprocess.run([sys.executable, str(ROOT / "verify_package.py")], check=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "analysis/src"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-m", "paper.array_revision_tables", "--projection",
                    str(ROOT / "data/projection"), "--output", str(output)],
                   cwd=ROOT / "analysis", env=env, check=True)
    actual = json.loads((output / "tables.json").read_text())
    differences = {}
    for field, name in (("conditions", "condition_points.json"), ("secondary", "secondary_metrics.json")):
        differences[field] = compare_results(actual[field], json.loads((ROOT / "results" / name).read_text()), field)
    subprocess.run([sys.executable, "-m", "paper.array_revision_transfer_tables", "--evidence",
                    str(ROOT / "results/evidence.json"), "--output", str(output / "transfer_results.tex")],
                   cwd=ROOT / "analysis", env=env, check=True)
    (output / "verification.json").write_text(json.dumps({"status": "pass", "maximum_differences": differences}, indent=2)+"\n")
    print("PASS: condition and secondary values reproduced; transfer table rendered from supplied diagnostics")


if __name__ == "__main__":
    main()
