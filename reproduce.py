"""Reproduce the 94 primary comparisons from the supplied numerical records."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from compare_results import ABS_TOL, REL_TOL, compare_results

ROOT = Path(__file__).resolve().parent
TASKS = ("in_domain", "cross_domain", "holdouts", "score_interface")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.output or ROOT / "reproduced" / (args.task or "primary")).resolve()
    if output.exists():
        parser.error("Output directory already exists; use --output with a new directory")
    output.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, str(ROOT / "verify_package.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "prepare_data.py")], check=True)
    expected = json.loads((ROOT / "results/reference_comparisons.json").read_text())
    env = dict(os.environ, PYTHONPATH=str(ROOT / "analysis/src"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    # Ensure an editable installation elsewhere cannot supply the imported study code.
    probe = ("from pathlib import Path; import docsemharq, paper; "
             f"p=Path({str(ROOT)!r}); "
             "assert Path(docsemharq.__file__).is_relative_to(p); "
             "assert Path(paper.__file__).is_relative_to(p)")
    subprocess.run([sys.executable, "-c", probe], cwd=ROOT / "analysis", env=env, check=True)
    report = {"status": "running", "comparisons": {}, "maximum_absolute_differences": {},
              "float_absolute_tolerance": ABS_TOL, "float_relative_tolerance": REL_TOL}
    try:
        for task in (args.task,) if args.task else TASKS:
            target = output / f"{task}.json"
            command = [sys.executable, "-m", "paper.array_revision_bootstrap",
                       "--projection", str(ROOT / "data/projection"), "--task", task,
                       "--design", "page_trace", "--n-boot", "2000", "--seed", "20261116",
                       "--output", str(target)]
            if task == "score_interface":
                command.extend(["--parent", str(ROOT / "data/oracle")])
            print(f"Running {task} with 2,000 bootstrap replicates", flush=True)
            with (output / f"{task}.log").open("x") as log:
                subprocess.run(command, cwd=ROOT / "analysis", env=env, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            actual = json.loads(target.read_text())
            if actual["status"] != "complete":
                raise ValueError(f"Incomplete result: {task}")
            report["maximum_absolute_differences"][task] = compare_results(actual["contrasts"], expected[task], task)
            count = len(actual["contrasts"])
            report["comparisons"][task] = count
            print(f"PASS: {task}, {count} comparisons; discrete outcomes exact, "
                  f"maximum numeric difference {report['maximum_absolute_differences'][task]:.3g}", flush=True)
        report["status"] = "pass"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
