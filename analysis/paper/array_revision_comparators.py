"""Compute validation-refitted intervals for Platt and temperature scaling versus raw scores."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from docsemharq.experiments.manifests import sha256_file
from paper.array_revision_bootstrap import Packed, estimate
from paper.array_revision_data import load_rows
from paper.array_revision_diagnostics import MODES, metrics


class Grouped(Packed):
    """Combine identical score/label pairs without changing observation weights."""

    def __init__(self, rows):
        super().__init__(rows)
        self.pair_group = 2 * self.score_group + self.y.astype(int)
        self.pair_x = np.repeat(self.unique_x, 2)
        self.pair_y = np.tile([0, 1], len(self.unique_x))

    def mass(self, weights):
        return np.bincount(self.pair_group, weights=weights, minlength=len(self.pair_x))


def predict(method, x, y, weights, test_x):
    active = weights > 0
    x, y, weights = x[active], y[active], weights[active]
    if not len(x):
        raise ValueError("No observations remain in the calibration sample")
    if len(np.unique(y)) == 1:
        return np.full(len(test_x), float(y[0])), True
    if method == "platt":
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = LogisticRegression(max_iter=1000).fit(x[:, None], y, sample_weight=weights)
        return model.predict_proba(test_x[:, None])[:, 1].clip(0, 1), False
    if method != "temperature":
        raise ValueError(f"Unknown calibrator: {method}")
    z = np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
    weights = weights / weights.sum()

    def nll(log_t):
        q = np.clip(1 / (1 + np.exp(-z / np.exp(log_t))), 1e-9, 1 - 1e-9)
        return -np.dot(weights, y * np.log(q) + (1 - y) * np.log(1 - q))

    gr = (np.sqrt(5.0) - 1) / 2
    a, b = np.log(.05), np.log(20.)
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(60):
        if nll(c) < nll(d):
            b = d
        else:
            a = c
        c, d = b - gr * (b - a), a + gr * (b - a)
    test_x = np.clip(test_x, 1e-6, 1 - 1e-6)
    test_z = np.log(test_x / (1 - test_x))
    return (1 / (1 + np.exp(-test_z / np.exp((a + b) / 2)))).clip(0, 1), False


def comparison(train_rows, test_rows, method, *, n_boot, seed):
    train, test = Grouped(train_rows), Grouped(test_rows)

    def evaluate(train_weights, test_weights):
        prediction, one_class = predict(method, train.pair_x, train.pair_y,
                                        train.mass(train_weights), test.pair_x)
        mass = test.mass(test_weights)
        return (metrics(prediction, test.pair_y, mass),
                metrics(test.pair_x, test.pair_y, mass), one_class)

    left, right, point_one_class = evaluate(np.ones(len(train.x)), np.ones(len(test.x)))
    values = {m: {role: [] for role in ("left", "right", "delta")} for m in left}
    rng = np.random.default_rng(seed)
    one_class_fits = 0
    for _ in range(n_boot):
        lhs, rhs, one_class = evaluate(train.draw(rng, True), test.draw(rng, True))
        one_class_fits += int(one_class)
        for metric in values:
            values[metric]["left"].append(lhs[metric])
            values[metric]["right"].append(rhs[metric])
            values[metric]["delta"].append(lhs[metric] - rhs[metric])
    result = {
        "status": "complete", "left": method, "right": "raw", "design": "page_trace",
        "seed": seed, "n_boot_requested": n_boot, "n_boot_valid": n_boot,
        "one_class_point_fit": point_one_class, "one_class_bootstrap_fits": one_class_fits,
        "validation_pages": len(train.pages), "test_pages": len(test.pages),
        "validation_rows": len(train.x), "test_rows": len(test.x), "metrics": {},
    }
    for metric in values:
        result["metrics"][metric] = {
            "left": estimate(left[metric], values[metric]["left"]),
            "right": estimate(right[metric], values[metric]["right"]),
            "delta": estimate(left[metric] - right[metric], values[metric]["delta"]),
        }
    result["all_three_improve"] = all(v["delta"]["ci95"][1] < 0 for v in result["metrics"].values())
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
    report = {"status": "running", "n_boot": args.n_boot, "seed": args.seed,
              "script_sha256": sha256_file(Path(__file__)),
              "input_manifest_sha256": sha256_file(args.projection / "manifest.json"),
              "contrasts": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for dataset_index, dataset in enumerate(("sroie", "funsd")):
        rows = [r for r in load_rows(args.projection, dataset, "samples", matched_only=True)
                if r["experiment_arm"] == "primary"]
        for mode_index, mode in enumerate(MODES):
            train = [r for r in rows if r["reconstruction_mode"] == mode and r["split"] == "val"]
            test = [r for r in rows if r["reconstruction_mode"] == mode and r["split"] == "test"]
            # Use the same draws as the corresponding isotonic-versus-raw contrast.
            seed = args.seed + (4 * dataset_index + mode_index) * 7919
            for method in ("platt", "temperature"):
                key = f"{dataset}/{mode}/{method}"
                report["contrasts"][key] = comparison(train, test, method, n_boot=args.n_boot, seed=seed)
                temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
                print(f"{len(report['contrasts'])}/16 {key}: complete", flush=True)
    report["status"] = "complete"
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.rename(args.output)


if __name__ == "__main__":
    main()
