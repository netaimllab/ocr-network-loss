"""Split/merge sensitivity using the pinned, unmodified official CLEval."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from docsemharq.calibration.ground_truth import normalize_text
from docsemharq.codecs.image_codec import rescale_bbox
from docsemharq.experiments.manifests import sha256_file

COMMIT = "513623c4a5833bebf61ae90da205f40ec6cf22d7"
SALT = "array-r1-segmentation-v1"


def select_pages(records):
    ordered = sorted([r for r in records if r["split"] == "test"],
                     key=lambda r: (len(r["gt_boxes"]), r["image_id"]))
    groups = np.array_split(np.arange(len(ordered)), 3)
    selected = []
    for tercile, indices in enumerate(groups):
        candidates = [ordered[i] for i in indices]
        ranked = sorted(candidates, key=lambda r: hashlib.sha256(
            (r["image_id"] + "|" + SALT).encode()).hexdigest())
        if len(ranked) < 4:
            raise ValueError("fewer than four test pages in a GT-count tercile")
        selected.extend({"image_id": r["image_id"], "tercile": tercile,
                         "gt_count": len(r["gt_boxes"]), "split": "test"} for r in ranked[:4])
    return selected


def parameters():
    return SimpleNamespace(E2E=True, CASE_SENSITIVE=True, RECOG_SCORE=True,
                           AREA_PRECISION_CONSTRAINT=0.3,
                           RECALL_GRANULARITY_PENALTY_WEIGHT=1.0,
                           PRECISION_GRANULARITY_PENALTY_WEIGHT=1.0,
                           VERTICAL_ASPECT_RATIO_THRESH=0.5, ORIENTATION=False,
                           DUMP_SAMPLE_RESULT=True)


def quad(box, text):
    from cleval.box_types import QUAD
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("non-positive annotation rectangle")
    return QUAD([x1, y1, x2, y1, x2, y2, x1, y2],
                transcription=normalize_text(text), is_dc=False)


def evaluate(gt_boxes, predictions):
    from cleval.eval_functions import evaluation
    result = evaluation(parameters(), [quad(box, text) for box, text in gt_boxes],
                        [quad(r["pred_bbox_xyxy"], r["recon_text"]) for r in predictions])
    return result


def case_key(row):
    return (row["image_id"], row["reconstruction_mode"], row["nominal_budget_bits"],
            row["loss_rate"], row["trace_seed"])


def selected_condition(row):
    return row["reconstruction_mode"] == "clean" or (
        row["reconstruction_mode"] in ("full_page", "tiled", "base_crops")
        and row["nominal_budget_bits"] in (40960, 327680) and row["loss_rate"] in (0, .2))


def evaluation_pages(records, sample, all_test):
    return ([r["image_id"] for r in records if r["split"] == "test"] if all_test
            else [r["image_id"] for r in sample])


def review_candidates(result, predictions):
    # The evaluator's per-match end-to-end output uses page-wide true positives with local denominators.
    # Use geometry only for candidate selection; never infer recovered text here.
    matched = {r["gt_id"] for r in predictions if r["matched"]}
    return [{"unmatched_gt_ids": [g+1 for g in m.gt_ids if g+1 not in matched],
             "prediction_ids": [predictions[d]["prediction_id"] for d in m.det_ids],
             "relation": m.match_relation,
             "interpretation": "geometric candidate; text recovery requires separate adjudication"}
            for m in result.matches if any(g+1 not in matched for g in m.gt_ids)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--all-test", action="store_true",
                        help="Evaluate every held-out page and all 241 primary conditions")
    args = parser.parse_args()
    canonical = {d: [json.loads(line) for line in (args.annotations / f"{d}_annotations_private.jsonl").read_text().splitlines()]
                 for d in ("sroie", "funsd")}
    selection = {"version": SALT, "criteria": "four SHA256-ranked test pages per GT-count tercile",
                 "datasets": {d: select_pages(records) for d, records in canonical.items()},
                 "annotation_hashes": {d: sha256_file(args.annotations / f"{d}_annotations_private.jsonl") for d in canonical}}
    if args.selection.exists():
        if json.loads(args.selection.read_text()) != selection:
            raise ValueError("frozen representative sample differs")
    else:
        args.selection.parent.mkdir(parents=True, exist_ok=True)
        with args.selection.open("x") as handle:
            json.dump(selection, handle, indent=2, sort_keys=True)
            handle.write("\n")
    if args.select_only:
        print("FROZEN SEGMENTATION SAMPLE: 12 test pages per dataset, 1464 conditions")
        return
    import cleval
    import subprocess
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.vendor, text=True).strip() != COMMIT:
        raise ValueError("CLEval commit differs")
    installed = Path(cleval.__file__).parent
    for path in (args.vendor / "cleval").glob("*.py"):
        committed = subprocess.check_output(["git", "show", f"{COMMIT}:cleval/{path.name}"], cwd=args.vendor)
        if path.read_bytes() != committed or (installed / path.name).read_bytes() != committed:
            raise ValueError(f"CLEval source differs from pinned implementation: {path.name}")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    words_path = args.annotations / "funsd_words_private.json"
    words = {r["image_id"]: r["words"] for r in json.loads(words_path.read_text())["pages"]}
    input_manifest = json.loads((args.projection / "manifest.json").read_text())
    report = {"status": "running", "geometry": input_manifest["geometry"],
              "evaluation_scope": "all_test_primary" if args.all_test else "frozen_representative_sample",
              "cleval_commit": COMMIT, "parameters": vars(parameters()),
              "selection_sha256": sha256_file(args.selection), "word_annotation_sha256": sha256_file(words_path),
              "projection_manifest_sha256": sha256_file(args.projection / "manifest.json"),
              "script_sha256": sha256_file(Path(__file__)), "cases": []}
    report["candidate_policy"] = "geometry only; upstream group-level e2e statistics excluded"
    for dataset in canonical:
        page_ids = evaluation_pages(canonical[dataset], selection["datasets"][dataset], args.all_test)
        annotations = {r["image_id"]: r for r in canonical[dataset]}
        tables = {}
        for kind in ("samples", "detection"):
            entry = input_manifest["datasets"][dataset][kind]
            path = args.projection / entry["path"]
            if sha256_file(path) != entry["sha256"]:
                raise ValueError("projection changed")
            tables[kind] = [r for r in pq.read_table(path, filters=[("image_id", "in", page_ids),
                ("split", "=", "test"), ("experiment_arm", "=", "primary")]).to_pylist()
                if args.all_test or selected_condition(r)]
        grouped = defaultdict(list)
        for row in tables["samples"]:
            grouped[case_key(row)].append(row)
        expected = len(page_ids) * (241 if args.all_test else 61)
        if len(tables["detection"]) != expected or len({case_key(r) for r in tables["detection"]}) != expected:
            raise ValueError("held-out page-condition grid incomplete or duplicated")
        for i, detection in enumerate(tables["detection"]):
            key = case_key(detection)
            predictions = grouped[key]
            record = annotations[detection["image_id"]]
            scale = 1.0 if detection["reconstruction_mode"] == "clean" else min(1.0, 1024/max(record["native_size"]))
            gt_boxes = [(rescale_bbox(tuple(box), scale), text) for box, text in record["gt_boxes"]]
            if detection["n_gt"] != len(gt_boxes) or detection["n_predictions"] != len(predictions):
                raise ValueError("case input counts differ from frozen detection accounting")
            case = {"dataset": dataset, "key": list(key), "one_to_one": {
                "n_gt": detection["n_gt"], "n_predictions": detection["n_predictions"],
                "n_matched": detection["n_matched"],
                "n_correct_matched": sum(r["correct"] for r in predictions if r["matched"])},
                "cleval": {}}
            levels = {"original_annotation_units": gt_boxes}
            if dataset == "funsd":
                levels["native_words"] = [(rescale_bbox(tuple(w["bbox_xyxy"]), scale), w["text"])
                    for w in words[record["image_id"]] if normalize_text(w["text"])
                    and w["bbox_xyxy"][2] > w["bbox_xyxy"][0] and w["bbox_xyxy"][3] > w["bbox_xyxy"][1]]
            for level, boxes in levels.items():
                result = evaluate(boxes, predictions)
                stats = asdict(result.stats)
                for name in ("det", "e2e"):
                    if not all(0 <= stats[name][metric] <= 1+1e-9
                               for metric in ("recall", "precision", "hmean")):
                        raise ValueError("invalid page-level CLEval rate")
                    count = stats[name]["num_char_gt"]
                    stats[name]["unpenalized_character_recall"] = stats[name]["num_char_tp_recall"]/count if count else None
                case["cleval"][level] = {"stats": stats,
                    "match_relations": dict(Counter(m.match_relation for m in result.matches))}
                if level == "original_annotation_units":
                    case["segmentation_review_candidates"] = review_candidates(result, predictions)
            report["cases"].append(case)
            if (i+1) % 100 == 0:
                print(f"CLEval {dataset}: {i+1}/{expected} cases", flush=True)
    report["status"] = "complete"
    (args.output / "case_results.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    lock = subprocess.check_output([str(Path(__import__('sys').executable)), "-m", "pip", "freeze"], text=True)
    (args.output / "evaluator-requirements.txt").write_text(lock)
    print(f"CLEVAL COMPLETE: {len(report['cases'])} cases", flush=True)


if __name__ == "__main__":
    main()
