"""Compare source- and target-fitted secondary calibrators on identical target test rows."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from docsemharq.experiments.manifests import sha256_file
from paper.array_revision_bootstrap import classification, estimate
from paper.array_revision_comparators import Grouped, predict
from paper.array_revision_data import load_rows
from paper.array_revision_diagnostics import MODES, metrics


def comparison(source_rows, target_rows, test_rows, method, *, n_boot, seed):
    if not source_rows or not target_rows or not test_rows:
        raise ValueError("Source validation, target validation and target test rows are required")
    source, target, test = (Grouped(rows) for rows in (source_rows, target_rows, test_rows))

    def evaluate(sw, tw, ew):
        cross, sc = predict(method, source.pair_x, source.pair_y, source.mass(sw), test.pair_x)
        local, tc = predict(method, target.pair_x, target.pair_y, target.mass(tw), test.pair_x)
        mass = test.mass(ew)
        return metrics(cross, test.pair_y, mass), metrics(local, test.pair_y, mass), sc, tc

    left, right, sc, tc = evaluate(*(np.ones(len(p.x)) for p in (source, target, test)))
    values = {m: {k: [] for k in ("left", "right", "delta")} for m in left}
    rng = np.random.default_rng(seed)
    one_class = Counter(source=0, target=0)
    for _ in range(n_boot):
        lhs, rhs, s_one, t_one = evaluate(source.draw(rng, True), target.draw(rng, True),
                                         test.draw(rng, True))
        one_class.update(source=int(s_one), target=int(t_one))
        for metric in values:
            values[metric]["left"].append(lhs[metric])
            values[metric]["right"].append(rhs[metric])
            values[metric]["delta"].append(lhs[metric] - rhs[metric])
    result = {"status": "complete", "method": method, "design": "page_trace", "seed": seed,
              "n_boot_requested": n_boot, "n_boot_valid": n_boot,
              "left": "cross_fit", "right": "target_fit", "paired_training": False,
              "one_class_point_fits": {"source": sc, "target": tc},
              "one_class_bootstrap_fits": dict(one_class), "support": {}, "metrics": {}}
    for role, pack in (("source_validation", source), ("target_validation", target), ("target_test", test)):
        result["support"][role] = {"pages": len(pack.pages), "rows": len(pack.x)}
    for metric in values:
        result["metrics"][metric] = {
            "left": estimate(left[metric], values[metric]["left"]),
            "right": estimate(right[metric], values[metric]["right"]),
            "delta": estimate(left[metric] - right[metric], values[metric]["delta"]),
        }
    result["inference"] = {str(m): classification(result["metrics"]["ece"]["delta"]["ci90"], m)
                           for m in (.02, .01)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()
    temporary = args.output.with_suffix(".json.tmp")
    if args.output.exists() or temporary.exists():
        parser.error("Output already exists; choose a new output filename")
    if args.n_boot < 2:
        parser.error("At least two bootstrap replicates are required")
    rows = {d: load_rows(args.projection, d, "samples", matched_only=True, primary_only=True)
            for d in ("sroie", "funsd")}
    report = {"status": "running", "n_boot": args.n_boot, "seed": args.seed,
              "script_sha256": sha256_file(Path(__file__)),
              "input_manifest_sha256": sha256_file(args.projection / "manifest.json"), "contrasts": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for dataset_index, source_name in enumerate(("sroie", "funsd")):
        target_name = "funsd" if source_name == "sroie" else "sroie"
        for mode_index, mode in enumerate(MODES):
            def take(name, split):
                return [r for r in rows[name] if r["reconstruction_mode"] == mode and r["split"] == split]
            # Match the existing isotonic domain comparison's resampling seed and role order.
            seed = args.seed + (4 * dataset_index + mode_index) * 7919
            for method in ("platt", "temperature"):
                key = f"{source_name}_to_{target_name}/{mode}/{method}"
                result = comparison(take(source_name, "val"), take(target_name, "val"),
                                    take(target_name, "test"), method, n_boot=args.n_boot, seed=seed)
                report["contrasts"][key] = result
                temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
                print(f"{len(report['contrasts'])}/16 {key}: {result['inference']}", flush=True)
    report["status"] = "complete"
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.rename(args.output)


if __name__ == "__main__":
    main()
