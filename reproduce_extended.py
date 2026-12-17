"""Reproduce paired conditions, comparator metrics and descriptive sensitivities."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from compare_results import ABS_TOL, REL_TOL, compare_results

ROOT = Path(__file__).resolve().parent
TRACES = (20260101, 20260108, 20260115, 20260122, 20260129)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("points", "paired"), required=True)
    parser.add_argument("--omit-trace", type=int, choices=TRACES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.omit_trace is not None and args.task != "paired":
        parser.error("trace omissions apply to paired analyses")
    name = args.task + (f"_omit_{args.omit_trace}" if args.omit_trace else "")
    output = (args.output or ROOT / "reproduced" / name).resolve()
    if output.exists():
        parser.error("Output directory already exists; use --output with a new directory")
    output.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, str(ROOT / "verify_package.py")], check=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "analysis/src"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, "-m", "paper.array_revision_remaining", "--numerical-only",
               "--projection", str(ROOT / "data/projection"), "--n-boot", "2000",
               "--output", str(output / "result.json"),
               "--points-only" if args.task == "points" else "--paired-only"]
    if args.omit_trace:
        command += ["--omit-trace", str(args.omit_trace)]
    with (output / "run.log").open("x") as log:
        subprocess.run(command, cwd=ROOT / "analysis", env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    actual = json.loads((output / "result.json").read_text())
    expected = json.loads((ROOT / "results/extended_reference.json").read_text())[name]
    if actual["status"] != "complete":
        raise ValueError("analysis did not complete")
    maximum = compare_results({k: actual[k] for k in expected}, expected, name)
    result = {"status": "pass", "task": name, "maximum_absolute_difference": maximum,
              "float_absolute_tolerance": ABS_TOL, "float_relative_tolerance": REL_TOL}
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
