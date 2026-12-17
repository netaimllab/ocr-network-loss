"""Compare clean and compressed conditions, fit calibrators and summarize detection."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from docsemharq.calibration.inference import pair_condition_rows
from docsemharq.calibration.reliability import expected_calibration_error, reliability_diagram
from docsemharq.experiments.manifests import sha256_file
from paper.array_revision_bootstrap import Packed, estimate
from paper.array_revision_data import load_rows
from paper.array_revision_diagnostics import MODES, arrays, fit, metrics
from paper.gt_calibration_report import CALIBRATORS, _fit_predict, _label_sensitivity


def paired_comparison(train_pairs, test_pairs, n_boot, seed):
    if not train_pairs or not test_pairs:
        return {"status": "unevaluable", "reason": "no common clean/degraded validation or test GT units",
                "validation_pairs": len(train_pairs), "test_pairs": len(test_pairs)}
    def pack(rows, side):
        return Packed([{**row, "raw_conf": row[f"{side}_score"], "correct": row[f"{side}_label"]} for row in rows])
    clean_train, degraded_train = pack(train_pairs, "clean"), pack(train_pairs, "degraded")
    clean_test, degraded_test = pack(test_pairs, "clean"), pack(test_pairs, "degraded")
    one_class = Counter(clean=0, degraded=0)
    def evaluate(tw, ew):
        output = {}
        for name, train, test in (("clean", clean_train, clean_test), ("degraded", degraded_train, degraded_test)):
            prediction, single_class = train.predict(tw, test.x)
            one_class[name] += int(single_class)
            output[f"{name}_raw"] = metrics(test.x, test.y, ew)
            output[f"{name}_isotonic"] = metrics(prediction, test.y, ew)
        for score in ("raw", "isotonic"):
            output[f"delta_{score}"] = {m: output[f"degraded_{score}"][m]-output[f"clean_{score}"][m]
                                       for m in ("ece", "brier", "nll")}
        return output
    point = evaluate(np.ones(len(train_pairs)), np.ones(len(test_pairs)))
    one_class.clear()
    values = {name: {metric: [] for metric in data} for name, data in point.items()}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        draw = evaluate(clean_train.draw(rng, True), clean_test.draw(rng, True))
        for name in values:
            for metric in values[name]:
                values[name][metric].append(draw[name][metric])
    return {"status": "complete", "validation_pairs": len(train_pairs), "test_pairs": len(test_pairs),
            "validation_pages": len(clean_train.pages), "test_pages": len(clean_test.pages),
            "n_boot": n_boot, "resampling": "joint_page_trace_refitting_both_maps",
            "one_class_bootstrap_fits": dict(one_class), "empty_support_replicates": 0,
            "estimates": {name: {m: estimate(point[name][m], distribution) for m, distribution in data.items()}
                          for name, data in values.items()}}


def detection_summary(rows):
    gt = sum(r["n_gt"] for r in rows)
    pred = sum(r["n_predictions"] for r in rows)
    match = sum(r["n_matched"] for r in rows)
    by_page = defaultdict(list)
    for row in rows:
        by_page[row["image_id"]].append(row)
    page_precision, page_recall = [], []
    for page in by_page.values():
        page_gt = sum(r["n_gt"] for r in page)
        page_pred = sum(r["n_predictions"] for r in page)
        page_match = sum(r["n_matched"] for r in page)
        if page_pred:
            page_precision.append(page_match/page_pred)
        if page_gt:
            page_recall.append(page_match/page_gt)
    return {"gt_exposures": gt, "predictions": pred, "matched": match, "missed": gt-match,
            "unmatched": pred-match, "precision": match/pred if pred else None,
            "recall": match/gt if gt else None, "f1": 2*match/(gt+pred) if gt+pred else None,
            "pages": len(by_page), "page_conditions": len(rows),
            "page_precision_q25_median_q75": np.quantile(page_precision, [.25,.5,.75]).tolist() if page_precision else None,
            "page_recall_q25_median_q75": np.quantile(page_recall, [.25,.5,.75]).tolist() if page_recall else None}


def all_iou_detection(parent, corrected):
    baseline = json.loads((parent / "run_manifest.json").read_text())
    revision = json.loads((corrected / "run_manifest.json").read_text())
    if revision["identity"]["parent_manifest_sha256"] != sha256_file(parent / "run_manifest.json"):
        raise ValueError("correction parent mismatch")
    groups = defaultdict(list)
    for dataset in ("sroie", "funsd"):
        sources = [(parent / f"gt_{dataset}_detection.jsonl", baseline["datasets"][dataset]["detection_sha256"], False)]
        for page in revision["pages"]:
            if page["dataset"] == dataset:
                sources.append((corrected / "pages" / dataset / f"{page['page_index']:03d}-{page['image_id']}" / "detection.jsonl",
                                page["sha256"]["detection.jsonl"], True))
        for path, expected, is_correction in sources:
            if sha256_file(path) != expected:
                raise ValueError(f"detection hash mismatch: {path}")
            for line in path.open():
                row = json.loads(line)
                if (row["split"] != "test" or row["experiment_arm"] != "primary"
                        or (not is_correction and row["reconstruction_mode"] == "base_crops")):
                    continue
                group = (dataset, str(float(row["matching_iou_threshold"])),
                         "clean" if row["reconstruction_mode"] == "clean" else "compressed")
                groups[group].append({k: row[k] for k in ("image_id", "n_gt", "n_predictions", "n_matched")})
    if len(groups) != 12:
        raise ValueError("incomplete 2-dataset/3-IoU/2-grid detection summary")
    return {"/".join(k): detection_summary(v) for k, v in groups.items()}


def validate_inputs(args):
    projection = json.loads((args.projection / "manifest.json").read_text())
    if projection["status"] != "complete" or projection["geometry"] != "corrected":
        raise ValueError("expected complete corrected projection")
    if not args.numerical_only:
        if args.parent is None or args.corrected is None:
            raise ValueError("parent and corrected runs are required unless --numerical-only is used")
        if projection["revision_manifest_sha256"] != sha256_file(args.corrected / "run_manifest.json"):
            raise ValueError("expected matching corrected generation/projection")
    return projection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--corrected", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--paired-only", action="store_true")
    parser.add_argument("--points-only", action="store_true")
    parser.add_argument("--numerical-only", action="store_true",
                        help="Use numerical records only; omit the three-threshold detection regeneration")
    parser.add_argument("--omit-trace", type=int, choices=(20260101,20260108,20260115,20260122,20260129))
    args = parser.parse_args()
    if args.n_boot < 2 or (args.omit_trace is not None and not args.paired_only):
        parser.error("require n_boot >= 2; trace omissions are paired-only analyses")
    if args.points_only and args.paired_only:
        parser.error("points-only and paired-only are mutually exclusive")
    if args.points_only and not args.numerical_only:
        parser.error("points-only requires numerical-only")
    if args.output.exists() or args.output.with_suffix(".json.tmp").exists():
        raise FileExistsError(args.output)
    validate_inputs(args)
    report = {"status": "running", "n_boot": args.n_boot, "seed": 20261116,
              "nominal_trace_omitted": args.omit_trace, "paired_only": args.paired_only,
              "projection_manifest_sha256": sha256_file(args.projection / "manifest.json"),
              "script_sha256": sha256_file(Path(__file__)), "mode_points": {}, "paired": {}, "reliability": {}}
    temporary = args.output.with_suffix(".json.tmp")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    for dataset_index, dataset in enumerate(("sroie", "funsd")):
        rows = load_rows(args.projection, dataset, "samples", matched_only=True, primary_only=True)
        detection = load_rows(args.projection, dataset, "detection", primary_only=True)
        if args.omit_trace is not None:
            rows = [r for r in rows if r["trace_seed"] != args.omit_trace]
            detection = [r for r in detection if r["trace_seed"] != args.omit_trace]
        for mode in (() if args.paired_only else MODES):
            selected = [r for r in rows if r["reconstruction_mode"] == mode]
            train = [r for r in selected if r["split"] == "val"]
            test = [r for r in selected if r["split"] == "test"]
            x, y = arrays(test)
            predictions = {name: _fit_predict(factory, train, test) for name, factory in CALIBRATORS.items()}
            report["mode_points"][f"{dataset}/{mode}"] = {
                "raw": metrics(x, y), "calibrators": {name: metrics(p, y) for name, p in predictions.items()},
                "ece_bin_sensitivity": {name: {str(b): expected_calibration_error(list(p), list(y), b)
                    for b in (10,15,20,30)} for name, p in {"raw": x, **predictions}.items()},
                "label_sensitivity": _label_sensitivity(selected)}
        for group in (() if args.paired_only else ("clean", "pooled_compressed")):
            selected = [r for r in rows if (r["reconstruction_mode"] == "clean") == (group == "clean")]
            train = [r for r in selected if r["split"] == "val"]
            test = [r for r in selected if r["split"] == "test"]
            x, y = arrays(test)
            report["reliability"][f"{dataset}/{group}"] = {
                "mapping_scope": "clean" if group == "clean" else "visualization_only_pooled_compressed_validation_fit",
                "raw": reliability_diagram(list(x), list(y)),
                "isotonic": reliability_diagram(list(fit(train).predict(x)), list(y))}
        clean = [r for r in rows if r["reconstruction_mode"] == "clean"]
        condition_keys = sorted({(r["reconstruction_mode"], r["nominal_budget_bits"], r["loss_rate"])
                                 for r in detection if r["reconstruction_mode"] != "clean"})
        for index, (mode, budget, loss) in enumerate(() if args.points_only else condition_keys):
            selected = [r for r in rows if r["reconstruction_mode"] == mode
                        and r["nominal_budget_bits"] == budget and r["loss_rate"] == loss]
            pairs = {split: pair_condition_rows([r for r in clean if r["split"] == split],
                                               [r for r in selected if r["split"] == split]) for split in ("val", "test")}
            name = f"{dataset}/{mode}/{budget}/{loss}"
            report["paired"][name] = paired_comparison(pairs["val"], pairs["test"], args.n_boot,
                                                       20261116+dataset_index*1000000+index*7919)
            save()
            print(f"paired {dataset} {index+1}/{len(condition_keys)} {name}", flush=True)
    if not args.points_only and len(report["paired"]) != 96:
        raise ValueError("expected 96 paired condition comparisons, including unevaluable cells")
    if not args.paired_only and not args.numerical_only:
        report["detection_iou"] = all_iou_detection(args.parent, args.corrected)
    report["status"] = "complete"
    save()
    temporary.rename(args.output)
    print("ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
