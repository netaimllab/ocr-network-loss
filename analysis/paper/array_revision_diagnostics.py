"""Compute descriptive calibration, transfer and selective-prediction summaries."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from docsemharq.calibration.inference import align_paired_cluster_support
from docsemharq.calibration.reliability import risk_coverage_curve
from docsemharq.experiments.manifests import sha256_file
from paper.array_revision_data import load_rows

MODES = ("clean", "full_page", "tiled", "base_crops")
THRESHOLDS = (0.80, 0.90, 0.95)


def condition(row):
    return tuple(row.get(key) for key in (
        "experiment_arm", "reconstruction_mode", "codec", "nominal_budget_bits",
        "loss_rate", "burst_profile"))


def arrays(rows):
    return (np.array([r["raw_conf"] for r in rows], dtype=float),
            np.array([r["correct"] for r in rows], dtype=float))


def group_weights(rows, key):
    keys = [key(row) for row in rows]
    counts = Counter(keys)
    return np.array([1.0 / counts[k] for k in keys], dtype=float)


def fit(rows, weights=None):
    if not rows:
        raise ValueError("empty calibration fit")
    x, y = arrays(rows)
    return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        x, y, sample_weight=weights)


def metrics(scores, labels, weights=None):
    x, y = np.asarray(scores, float), np.asarray(labels, float)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    if x.shape != y.shape or x.shape != w.shape:
        raise ValueError("score/label/weight shape mismatch")
    if not len(x) or w.sum() == 0:
        return {"ece": None, "brier": None, "nll": None}
    if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
            or not np.all(np.isfinite(w)) or np.any(w < 0)
            or np.any((x < 0) | (x > 1)) or np.any((y != 0) & (y != 1))):
        raise ValueError("invalid probabilities, labels or weights")
    w = w / w.sum()
    bins = np.linspace(0, 1, 16)
    ids = np.minimum(np.searchsorted(bins, x, side="right") - 1, 14)
    residuals = np.bincount(ids, weights=w * (y - x), minlength=15)
    clipped = np.clip(x, 1e-12, 1 - 1e-12)
    return {"ece": float(np.abs(residuals).sum()),
            "brier": float(np.dot(w, (y-x)**2)),
            "nll": float(-np.dot(w, y*np.log(clipped) + (1-y)*np.log1p(-clipped)))}


def support(rows):
    x, y = arrays(rows)
    return {"rows": len(rows), "pages": len({r["image_id"] for r in rows}),
            "page_trace_clusters": len({(r["image_id"], r.get("trace_seed")) for r in rows}),
            "positives": int(y.sum()), "negatives": int(len(y)-y.sum()),
            "raw_score_quantiles": np.quantile(x, [0, .05, .25, .5, .75, .95, 1]).tolist()
            if len(x) else None,
            "splits": sorted({r["split"] for r in rows}),
            "page_ids": sorted({r["image_id"] for r in rows}),
            "conditions": [list(key) for key in sorted({condition(r) for r in rows}, key=str)]}


def pooling(train, test, detection):
    if not train or not test:
        return {"status": "undefined", "train": support(train), "test": support(test)}
    raw, labels = arrays(test)
    calibrated = fit(train).predict(raw)
    groups = defaultdict(list)
    page_groups = defaultdict(list)
    for i, row in enumerate(test):
        groups[condition(row)].append(i)
        page_groups[row["image_id"]].append(i)
    generated = defaultdict(list)
    for row in detection:
        generated[condition(row)].append(row)
    cells = []
    for key, det in sorted(generated.items(), key=lambda pair: str(pair[0])):
        ids = np.array(groups.get(key, []), dtype=int)
        before, after = metrics(raw[ids], labels[ids]), metrics(calibrated[ids], labels[ids])
        cells.append({"condition": list(key), "matched_rows": len(ids),
                      "generated_pages": len({r["image_id"] for r in det}),
                      "matched_pages": len({test[i]["image_id"] for i in ids}),
                      "gt_exposures": sum(r["n_gt"] for r in det),
                      "raw": before, "isotonic": after,
                      "worsened_metrics": [m for m in before if len(ids) and after[m] > before[m]]})
    weighted = {}
    for name, key in (("equal_page", lambda r: r["image_id"]), ("equal_condition", condition)):
        weights = group_weights(test, key)
        refitted = fit(train, group_weights(train, key)).predict(raw)
        weighted[name] = {"fixed_map": metrics(calibrated, labels, weights),
                          "weighted_validation_refit": metrics(refitted, labels, weights),
                          "raw": metrics(raw, labels, weights)}
    def macro(entries):
        return {name: float(np.mean([cell[name] for cell in entries]))
                for name in ("ece", "brier", "nll")}
    valid = [c for c in cells if c["matched_rows"]]
    weighted_condition = {name: float(sum(c["matched_rows"] * c["isotonic"][name] for c in valid) / len(test))
                          for name in ("ece", "brier", "nll")}
    # Signed residual masses use the same global denominator and bin edges in every condition.
    bin_ids = np.minimum(np.searchsorted(np.linspace(0, 1, 16), calibrated, side="right") - 1, 14)
    residual_matrix = np.array([np.bincount(bin_ids[ids], weights=(labels[ids]-calibrated[ids])/len(test),
                                           minlength=15) for ids in groups.values()])
    return {"status": "complete", "validation": support(train), "test": support(test),
            "pooled_raw": metrics(raw, labels), "pooled_isotonic": metrics(calibrated, labels),
            "macro_condition_isotonic": macro([c["isotonic"] for c in valid]),
            "match_weighted_condition_isotonic": weighted_condition,
            "macro_page_isotonic": macro([metrics(calibrated[ids], labels[ids]) for ids in page_groups.values()]),
            "weighting_sensitivities": weighted,
            "bin_residual_mass": residual_matrix.sum(axis=0).tolist(),
            "sum_absolute_condition_bin_masses": np.abs(residual_matrix).sum(axis=0).tolist(),
            "ece_cancellation_gap": float(np.abs(residual_matrix).sum() - np.abs(residual_matrix.sum(axis=0)).sum()),
            "conditions": cells, "undefined_conditions": len(cells)-len(valid)}


def selective(train, all_test, detection):
    matched = [r for r in all_test if r["matched"]]
    if not train or not matched:
        return {"status": "undefined", "matched_rows": len(matched)}
    model = fit(train)
    raw, labels = arrays(matched)
    isotonic = model.predict(raw)
    all_raw, all_labels = arrays(all_test)
    is_matched = np.array([r["matched"] for r in all_test], dtype=bool)
    gt = sum(r["n_gt"] for r in detection)
    if sum(r["n_predictions"] for r in detection) != len(all_test):
        raise ValueError("selective prediction/detection populations differ")
    policies = []
    for name, scores in (("raw", all_raw), ("isotonic", model.predict(all_raw))):
        for threshold in THRESHOLDS:
            accept = scores >= threshold
            matched_accept = accept & is_matched
            n_matched = int(matched_accept.sum())
            correct = int(all_labels[matched_accept].sum())
            policies.append({"score": name, "illustrative_threshold": threshold,
                             "accepted_matched": n_matched, "correct_accepted_matched": correct,
                             "accepted_unmatched": int((accept & ~is_matched).sum()),
                             "matched_coverage": n_matched/len(matched),
                             "matched_risk": 1-correct/n_matched if n_matched else None,
                             "correct_accepted_gt_fraction": correct/gt if gt else None})
    coverage = [0.25, 0.5, 0.75, 1.0]
    return {"status": "complete", "gt_exposures": gt, "prediction_rows": len(all_test),
            "matched_rows": len(matched), "unmatched_rows": len(all_test)-len(matched),
            "raw_curve": risk_coverage_curve(raw.tolist(), labels.tolist(), coverage),
            "isotonic_curve": risk_coverage_curve(isotonic.tolist(), labels.tolist(), coverage),
            "tie_rule": "expected random ordering within equal-score blocks",
            "policy_scope": "illustrative, not validated operational thresholds; unmatched correctness unknown",
            "policies": policies}


def transfer(source, target, test, *, paired):
    before = {"source_validation": support(source), "target_validation": support(target),
              "target_test": support(test)}
    if not source or not target or not test:
        return {"status": "undefined", "support_before": before, "reason": "empty Scope A partition"}
    if paired:
        try:
            source, target = align_paired_cluster_support(source, target, nested_key="trace_seed")
        except ValueError:
            return {"status": "undefined", "support_before": before, "reason": "no shared fitting clusters"}
    source_map, target_map = fit(source), fit(target)
    raw, labels = arrays(test)
    cross, local = source_map.predict(raw), target_map.predict(raw)
    below, above = raw < source_map.X_min_, raw > source_map.X_max_
    inside = ~(below | above)
    cross_metrics, local_metrics = metrics(cross, labels), metrics(local, labels)
    return {"status": "complete", "support_before": before,
            "support_after": {"source_validation": support(source), "target_validation": support(target)},
            "source_isotonic_range": [float(source_map.X_min_), float(source_map.X_max_)],
            "target_below_source_range": float(below.mean()),
            "target_above_source_range": float(above.mean()),
            "target_outside_source_range": float((below | above).mean()),
            "target_predictions_at_source_endpoints": float(((cross == source_map.y_thresholds_[0]) |
                                                             (cross == source_map.y_thresholds_[-1])).mean()),
            "cross_metrics": cross_metrics, "target_fitted_metrics": local_metrics,
            "delta_cross_minus_target": {m: cross_metrics[m]-local_metrics[m] for m in cross_metrics},
            "within_source_range_rows": int(inside.sum()),
            "within_source_range_cross": metrics(cross[inside], labels[inside]),
            "within_source_range_target_fitted": metrics(local[inside], labels[inside]),
            "probability_mean_absolute_difference": float(np.abs(cross-local).mean()),
            "probability_absolute_difference_p95": float(np.quantile(np.abs(cross-local), .95)),
            "illustrative_decision_disagreement": {str(t): float(((cross >= t) != (local >= t)).mean()) for t in THRESHOLDS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    input_manifest = json.loads((args.projection / "manifest.json").read_text())
    # Treat identifiers as private unless every input is a coded numerical export.
    manifests = [input_manifest]
    if args.parent is not None:
        for engine in ("paddle", "trocr"):
            path = args.parent / f"gtrec_{engine}_sroie_manifest.json"
            manifests.append(json.loads(path.read_text()))
    private_ids = any(m.get("purpose") != "numerical_review_projection" for m in manifests)
    report = {"status": "complete", "analysis": "descriptive_post_review_diagnostics_v1",
              "geometry": input_manifest["geometry"], "private_page_identifiers": private_ids,
              "input_manifest_sha256": sha256_file(args.projection / "manifest.json"),
              "script_sha256": sha256_file(Path(__file__)), "datasets": {}, "cross_domain": {},
              "condition_transfer": {}, "score_interface": {}}
    matched_by_dataset = {}
    for dataset in ("sroie", "funsd"):
        rows = load_rows(args.projection, dataset, "samples", primary_only=True)
        detection = load_rows(args.projection, dataset, "detection", primary_only=True)
        matched_by_dataset[dataset] = [r for r in rows if r["matched"]]
        report["datasets"][dataset] = {}
        for mode in MODES:
            train = [r for r in rows if r["matched"] and r["split"] == "val" and r["reconstruction_mode"] == mode]
            test = [r for r in rows if r["split"] == "test" and r["reconstruction_mode"] == mode]
            det = [r for r in detection if r["split"] == "test" and r["reconstruction_mode"] == mode]
            report["datasets"][dataset][mode] = {
                "pooling": pooling(train, [r for r in test if r["matched"]], det),
                "selective": selective(train, test, det)}
            print(f"diagnostics {dataset}/{mode}", flush=True)
        from paper.array_revision_bootstrap import holdout_sets
        holdout_samples = load_rows(args.projection, dataset, "samples", matched_only=True)
        holdout_detection = load_rows(args.projection, dataset, "detection")
        for family, mode, value, source, target, test in holdout_sets(holdout_samples, holdout_detection):
            report["condition_transfer"][f"{dataset}/{family}/{mode}/{value}"] = transfer(source, target, test, paired=True)
        del holdout_samples, holdout_detection
    for source, target in (("sroie", "funsd"), ("funsd", "sroie")):
        for mode in MODES:
            def select(d, split):
                return [r for r in matched_by_dataset[d]
                        if r["split"] == split and r["reconstruction_mode"] == mode]
            report["cross_domain"][f"{source}_to_{target}/{mode}"] = transfer(
                select(source, "val"), select(target, "val"), select(target, "test"), paired=False)
    if args.parent is not None:
        from paper.array_revision_bootstrap import interface_rows
        interface, hashes = interface_rows(args.parent)
        report["oracle_input_hashes"] = hashes
        for source_name, target_name in (("paddle", "trocr"), ("trocr", "paddle")):
            for mode in MODES[:3]:
                def take(name, split):
                    return [r for r in interface[name] if r["split"] == split and r["reconstruction_mode"] == mode]
                report["score_interface"][f"{source_name}_to_{target_name}/{mode}"] = transfer(
                    take(source_name, "val"), take(target_name, "val"), take(target_name, "test"), paired=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"DONE -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
