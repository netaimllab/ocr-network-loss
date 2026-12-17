"""Compute clustered bootstrap intervals for isotonic calibration and transfer."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import isotonic_regression

from docsemharq.calibration.inference import align_paired_cluster_support
from docsemharq.experiments.manifests import sha256_file
from paper.array_revision_data import load_rows
from paper.array_revision_diagnostics import MODES, metrics
from paper.gt_condition_holdout import _fit_distribution_by_cluster, _trace_support


class Packed:
    def __init__(self, rows):
        self.rows = rows
        self.x = np.asarray([r["raw_conf"] for r in rows], float)
        self.y = np.asarray([r["correct"] for r in rows], float)
        self.unique_x, self.score_group = np.unique(self.x, return_inverse=True)
        self.pages = sorted({r["image_id"] for r in rows})
        page_lookup = {page: i for i, page in enumerate(self.pages)}
        self.page_group = np.array([page_lookup[r["image_id"]] for r in rows])
        traces = defaultdict(set)
        for row in rows:
            traces[row["image_id"]].add(row.get("trace_seed"))
        self.clusters = [(p, t) for p in self.pages for t in sorted(traces[p], key=str)]
        lookup = {key: i for i, key in enumerate(self.clusters)}
        self.cluster_group = np.array([lookup[(r["image_id"], r.get("trace_seed"))] for r in rows])
        self.page_clusters = [np.array([lookup[(p, t)] for t in sorted(traces[p], key=str)]) for p in self.pages]
        self.seeds = [r.get("channel_seed") for r in rows]

    def draw(self, rng, nested):
        pages = rng.multinomial(len(self.pages), np.ones(len(self.pages))/len(self.pages))
        if not nested:
            return pages[self.page_group].astype(float)
        cluster_counts = np.zeros(len(self.clusters))
        for copies, clusters in zip(pages, self.page_clusters, strict=True):
            if copies:
                cluster_counts[clusters] = rng.multinomial(
                    int(copies)*len(clusters), np.ones(len(clusters))/len(clusters))
        return cluster_counts[self.cluster_group]

    def predict(self, weights, test_x):
        mass = np.bincount(self.score_group, weights=weights, minlength=len(self.unique_x))
        total = mass.sum()
        if total <= 0:
            raise ValueError("empty weighted fitting support")
        positives = np.bincount(self.score_group, weights=weights*self.y, minlength=len(self.unique_x))
        active = mass > 0
        curve = isotonic_regression(positives[active]/mass[active], sample_weight=mass[active],
                                    y_min=0, y_max=1, increasing=True)
        one_class = bool(positives.sum() == 0 or positives.sum() == total)
        return np.interp(test_x, self.unique_x[active], curve), one_class


def paired_weights(left, right, rng, nested):
    if left.clusters != right.clusters:
        raise ValueError("paired fitting supports not aligned")
    weights = left.draw(rng, nested)
    cluster_values = np.zeros(len(left.clusters))
    # Give every row in a selected page-trace cluster the same bootstrap weight.
    cluster_values[left.cluster_group] = weights
    return weights, cluster_values[right.cluster_group]


def classification(ci, margin, *, eligible=True):
    if ci is None:
        return "unevaluable"
    if ci[0] >= -margin and ci[1] <= margin:
        return "equivalent" if eligible else "inconclusive"
    if ci[0] > margin or ci[1] < -margin:
        return "non_equivalent"
    return "inconclusive"


def estimate(point, values):
    return {"point": point,
            "ci90": np.quantile(values, [.05, .95]).tolist() if values else None,
            "ci95": np.quantile(values, [.025, .975]).tolist() if values else None}


def comparison(source_rows, target_rows, test_rows, *, n_boot, seed, design, paired=False):
    """target_rows=None is paired calibrated-minus-raw; otherwise cross-minus-target."""
    if not source_rows or not test_rows or (target_rows is not None and not target_rows):
        return {"status": "unevaluable", "reason": "empty Scope A partition"}
    if paired:
        try:
            source_rows, target_rows = align_paired_cluster_support(source_rows, target_rows, nested_key="trace_seed")
        except ValueError:
            return {"status": "unevaluable", "reason": "no common fitting clusters"}
    source, test = Packed(source_rows), Packed(test_rows)
    target = Packed(target_rows) if target_rows is not None else None
    cross, _ = source.predict(np.ones(len(source.x)), test.x)
    local = target.predict(np.ones(len(target.x)), test.x)[0] if target else test.x
    points = (metrics(cross, test.y), metrics(local, test.y))
    values = {m: {k: [] for k in ("left", "right", "delta")} for m in points[0]}
    rng = np.random.default_rng(seed)
    one_class = Counter(source=0, target=0)
    empty = 0
    nested = design == "page_trace"
    seed_ids = sorted({s for pack in (source, target, test) if pack for s in pack.seeds if s is not None})
    seed_lookup = {s: i for i, s in enumerate(seed_ids)}
    seed_groups = {id(pack): np.array([seed_lookup.get(s, -1) for s in pack.seeds])
                   for pack in (source, target, test) if pack}
    for _ in range(n_boot):
        if target and paired:
            source_weights, target_weights = paired_weights(source, target, rng, nested)
        else:
            source_weights = source.draw(rng, nested)
            target_weights = target.draw(rng, nested) if target else None
        test_weights = test.draw(rng, nested)
        if design == "linked_seed_product":
            # Share one multiplier wherever the same derived random seed occurs.
            factors = np.r_[rng.poisson(1, len(seed_ids)), 1.0]
            source_weights *= factors[seed_groups[id(source)]]
            test_weights *= factors[seed_groups[id(test)]]
            if target:
                target_weights *= factors[seed_groups[id(target)]]
        if (source_weights.sum() == 0 or test_weights.sum() == 0
                or (target is not None and target_weights.sum() == 0)):
            empty += 1
            continue
        cross_boot, one_source = source.predict(source_weights, test.x)
        if target:
            local_boot, one_target = target.predict(target_weights, test.x)
        else:
            local_boot, one_target = test.x, False
        one_class["source"] += int(one_source)
        one_class["target"] += int(one_target)
        left, right = metrics(cross_boot, test.y, test_weights), metrics(local_boot, test.y, test_weights)
        for metric in values:
            values[metric]["left"].append(left[metric])
            values[metric]["right"].append(right[metric])
            values[metric]["delta"].append(left[metric]-right[metric])
    output = {"status": "complete" if empty == 0 else "diagnostic_incomplete_bootstrap_support",
              "design": design, "n_boot_requested": n_boot, "n_boot_valid": n_boot-empty,
              "empty_support_replicates": empty, "one_class_fits": dict(one_class),
              "paired_training": paired, "metrics": {},
              "left": "cross_fit" if target else "isotonic", "right": "target_fit" if target else "raw"}
    for metric in values:
        left, right = points[0][metric], points[1][metric]
        output["metrics"][metric] = {"left": estimate(left, values[metric]["left"]),
                                     "right": estimate(right, values[metric]["right"]),
                                     "delta": estimate(left-right, values[metric]["delta"])}
    if target:
        eligible = True
        if paired:
            common = _trace_support(source_rows) & _trace_support(target_rows)
            identity = (_fit_distribution_by_cluster(source_rows, common)
                        == _fit_distribution_by_cluster(target_rows, common))
            eligible = bool(not identity and len(set(target.y)) > 1 and len(set(test.y)) > 1)
            output["positive_equivalence_eligible"] = eligible
            output["structurally_identical_training_distributions"] = identity
        output["inference"] = {str(margin): classification(output["metrics"]["ece"]["delta"]["ci90"], margin,
                                                           eligible=eligible)
                               for margin in (.02, .01)}
    else:
        output["all_three_improve"] = bool(empty == 0 and all(
            result["delta"]["ci95"] is not None and result["delta"]["ci95"][1] < 0
            for result in output["metrics"].values()))
    return output


def holdout_sets(samples, detection):
    primary = [r for r in samples if r["experiment_arm"] == "primary"]
    primary_det = [r for r in detection if r["experiment_arm"] == "primary"]
    codec = [r for r in samples if r["experiment_arm"] == "codec_holdout"]
    codec_det = [r for r in detection if r["experiment_arm"] == "codec_holdout"]
    # Use all generated conditions, including conditions with no matches.
    budgets = {r["nominal_budget_bits"] for r in codec_det}
    losses = {r["loss_rate"] for r in codec_det}
    for rows, destination in ((primary, codec), (primary_det, codec_det)):
        destination.extend(r for r in rows if r["codec"] == "webp" and r["nominal_budget_bits"] in budgets
                           and r["loss_rate"] in losses and r["reconstruction_mode"] in ("full_page", "tiled"))
    burst = [r for r in samples if r["experiment_arm"] == "burst_holdout"]
    burst_det = [r for r in detection if r["experiment_arm"] == "burst_holdout"]
    for family, axis, rows, det in [("loss", "loss_rate", primary, primary_det),
                                   ("budget", "nominal_budget_bits", primary, primary_det),
                                   ("codec", "codec", codec, codec_det),
                                   ("burst", "burst_profile", burst, burst_det)]:
        for mode in MODES[1:]:
            subset = [r for r in rows if r["reconstruction_mode"] == mode]
            generated = [r for r in det if r["reconstruction_mode"] == mode]
            for value in sorted({r[axis] for r in generated if r[axis] is not None}, key=str):
                source = [r for r in subset if r["split"] == "val" and r[axis] != value]
                target = [r for r in subset if r["split"] == "val" and r[axis] == value]
                test = [r for r in subset if r["split"] == "test" and r[axis] == value]
                yield family, mode, value, source, target, test


def interface_rows(parent):
    from paper.gt_crossbackbone_report import _load, _validate_identical_units
    rows, hashes = {}, {}
    for name in ("paddle", "trocr"):
        manifest_path = parent / f"gtrec_{name}_sroie_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        path = parent / f"gtrec_{name}_sroie_samples.jsonl"
        if sha256_file(path) != manifest["output_sha256"]:
            raise ValueError(f"oracle score hash mismatch: {name}")
        hashes[name] = {"manifest_sha256": sha256_file(manifest_path), "rows_sha256": manifest["output_sha256"]}
        rows[name] = _load(parent, name, "sroie")
    _validate_identical_units(rows["paddle"], rows["trocr"])
    return rows, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("in_domain", "cross_domain", "holdouts", "score_interface"), required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--design", choices=("page_trace", "page_only", "linked_seed_product"), default="page_trace")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--omit-trace", type=int)
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json.tmp").exists():
        raise FileExistsError(args.output)
    if args.n_boot < 2:
        parser.error("at least two bootstrap replicates required")
    input_manifest = json.loads((args.projection / "manifest.json").read_text())
    report = {"status": "running", "task": args.task, "geometry": input_manifest["geometry"],
              "analysis": "post_review_isotonic_sensitivity_v1", "design": args.design,
              "nominal_trace_omitted": args.omit_trace, "n_boot": args.n_boot,
              "script_sha256": sha256_file(Path(__file__)),
              "input_manifest_sha256": sha256_file(args.projection / "manifest.json"), "contrasts": {}}
    samples, detection = {}, {}
    for dataset in (() if args.task == "score_interface" else ("sroie", "funsd")):
        samples[dataset] = [r for r in load_rows(args.projection, dataset, "samples", matched_only=True)
                            if args.omit_trace is None or r["trace_seed"] != args.omit_trace]
        detection[dataset] = [r for r in load_rows(args.projection, dataset, "detection")
                              if args.omit_trace is None or r["trace_seed"] != args.omit_trace]
    jobs = []
    if args.task == "score_interface":
        if args.parent is None:
            parser.error("score_interface requires --parent")
        interface, hashes = interface_rows(args.parent)
        report["oracle_input_hashes"] = hashes
        report["geometry"] = "unchanged_oracle_crop_full_page_tiled_not_base_crops"
        for source_name, target_name in (("paddle", "trocr"), ("trocr", "paddle")):
            for mode in MODES[:3]:
                def take(name, split):
                    return [r for r in interface[name] if r["split"] == split and r["reconstruction_mode"] == mode
                            and (args.omit_trace is None or r["trace_seed"] != args.omit_trace)]
                jobs.append((f"{source_name}_to_{target_name}/{mode}", take(source_name, "val"),
                             take(target_name, "val"), take(target_name, "test"), True))
    elif args.task == "holdouts":
        for dataset in samples:
            for family, mode, value, source, target, test in holdout_sets(samples[dataset], detection[dataset]):
                jobs.append((f"{dataset}/{family}/{mode}/{value}", source, target, test, True))
        if len(jobs) != 72:
            raise ValueError(f"expected 72 generated holdouts, found {len(jobs)}")
    else:
        for dataset in samples:
            for mode in MODES:
                source = [r for r in samples[dataset] if r["experiment_arm"] == "primary"
                          and r["reconstruction_mode"] == mode and r["split"] == "val"]
                target_dataset = dataset if args.task == "in_domain" else ("funsd" if dataset == "sroie" else "sroie")
                target = [r for r in samples[target_dataset] if r["experiment_arm"] == "primary"
                          and r["reconstruction_mode"] == mode and r["split"] == "val"]
                test = [r for r in samples[target_dataset] if r["experiment_arm"] == "primary"
                        and r["reconstruction_mode"] == mode and r["split"] == "test"]
                jobs.append((f"{dataset}_to_{target_dataset}/{mode}", source,
                             target if args.task == "cross_domain" else None, test, False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for i, (name, source, target, test, paired) in enumerate(jobs):
        result = comparison(source, target, test, n_boot=args.n_boot, seed=args.seed+i*7919,
                            design=args.design, paired=paired)
        report["contrasts"][name] = result
        print(f"{i+1}/{len(jobs)} {name}: {result.get('inference', result.get('all_three_improve', result['status']))}", flush=True)
        args.output.with_suffix(".json.tmp").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    report["status"] = "complete"
    args.output.with_suffix(".json.tmp").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.output.with_suffix(".json.tmp").rename(args.output)


if __name__ == "__main__":
    main()
