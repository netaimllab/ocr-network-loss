"""Load numerical observations and verify their source hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from docsemharq.calibration.ground_truth import region_correct_vs_gt
from docsemharq.experiments.manifests import sha256_file

COMMON = [
    ("dataset", pa.string()), ("image_id", pa.string()), ("split", pa.string()),
    ("reconstruction_mode", pa.string()), ("codec", pa.string()),
    ("nominal_budget_bits", pa.int64()), ("loss_rate", pa.float64()),
    ("trace_seed", pa.int64()), ("channel_seed", pa.int64()),
    ("channel_model", pa.string()), ("burst_profile", pa.string()),
    ("experiment_arm", pa.string()), ("matching_iou_threshold", pa.float64()),
    ("budget_infeasible", pa.bool_()), ("run_id", pa.string()),
    ("code_git_sha", pa.string()), ("actual_total_bits", pa.int64()),
]
SCHEMAS = {
    "samples": pa.schema(COMMON + [
        ("matched", pa.bool_()), ("gt_id", pa.int64()), ("prediction_id", pa.int64()),
        ("raw_conf", pa.float64()), ("correct", pa.int8()),
        ("pred_bbox_xyxy", pa.list_(pa.int64())), ("gt_text", pa.string()),
        ("recon_text", pa.string()), ("correct_ned_0.0", pa.int8()),
        ("correct_ned_0.05", pa.int8()), ("correct_ned_0.2", pa.int8()),
    ]),
    "detection": pa.schema(COMMON + [
        ("n_gt", pa.int64()), ("n_predictions", pa.int64()), ("n_matched", pa.int64()),
        ("n_missed_gt", pa.int64()), ("n_unmatched_predictions", pa.int64()),
        ("missed_gt_ids", pa.list_(pa.int64())),
        ("unmatched_prediction_ids", pa.list_(pa.int64())),
    ]),
}


def projected(row: dict, kind: str) -> dict:
    result = {name: row.get(name) for name in SCHEMAS[kind].names}
    if kind == "samples":
        result["matched"] = bool(row["matched"])
        for threshold in (0.0, 0.05, 0.2):
            result[f"correct_ned_{threshold}"] = (
                int(region_correct_vs_gt(str(row.get("gt_text", "")),
                                         str(row.get("recon_text", "")),
                                         ned_threshold=threshold))
                if row["matched"] else None
            )
    return result


def project_files(files, output: Path, kind: str, *, replace_crops: bool) -> dict:
    temporary = output.with_suffix(".parquet.tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(output)
    inputs = []
    kept = 0
    with pq.ParquetWriter(temporary, SCHEMAS[kind], compression="zstd") as writer:
        batch = []
        for path, expected, is_revision in files:
            digest = hashlib.sha256()
            count = 0
            with path.open("rb") as handle:
                for raw in handle:
                    digest.update(raw)
                    row = json.loads(raw)
                    count += 1
                    if float(row["matching_iou_threshold"]) != 0.5:
                        continue
                    if replace_crops and not is_revision and row["reconstruction_mode"] == "base_crops":
                        continue
                    if is_revision and (row["reconstruction_mode"] != "base_crops"
                                        or row["experiment_arm"] != "primary"):
                        raise ValueError("revision file contains an unexpected arm")
                    batch.append(projected(row, kind))
                    kept += 1
                    if len(batch) == 10000:
                        writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMAS[kind]))
                        batch.clear()
            if digest.hexdigest() != expected:
                raise ValueError(f"input hash mismatch: {path}")
            inputs.append({"path": str(path), "sha256": expected, "rows": count,
                           "revision": is_revision})
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMAS[kind]))
    temporary.rename(output)
    return {"path": output.name, "sha256": sha256_file(output), "rows": kept, "inputs": inputs}


def prepare(parent: Path, corrected: Path | None, output: Path) -> None:
    parent_manifest_path = parent / "run_manifest.json"
    parent_manifest = json.loads(parent_manifest_path.read_text())
    if parent_manifest["status"] != "complete":
        raise ValueError("parent run incomplete")
    revision = None
    if corrected is not None:
        revision = json.loads((corrected / "run_manifest.json").read_text())
        if revision["status"] != "complete" or len(revision["pages"]) != 166:
            raise ValueError("corrected run incomplete")
        if revision["identity"]["parent_manifest_sha256"] != sha256_file(parent_manifest_path):
            raise ValueError("revision belongs to a different parent run")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "building", "purpose": "post_review_analysis_projection",
                "geometry": "corrected" if revision else "legacy_only_not_revised_results",
                "matching_iou_threshold": 0.5,
                "parent_manifest_sha256": sha256_file(parent_manifest_path),
                "revision_manifest_sha256": sha256_file(corrected / "run_manifest.json")
                if corrected else None, "private_contains_benchmark_text": True, "datasets": {}}
    for dataset in ("sroie", "funsd"):
        manifest["datasets"][dataset] = {}
        for kind in ("samples", "detection"):
            hash_key = "samples_sha256" if kind == "samples" else "detection_sha256"
            files = [(parent / f"gt_{dataset}_{kind}.jsonl",
                      parent_manifest["datasets"][dataset][hash_key], False)]
            if revision:
                for page in revision["pages"]:
                    if page["dataset"] == dataset:
                        part = corrected / "pages" / dataset / f"{page['page_index']:03d}-{page['image_id']}"
                        files.append((part / f"{kind}.jsonl", page["sha256"][f"{kind}.jsonl"], True))
            record = project_files(files, output / f"{dataset}_{kind}.parquet", kind,
                                   replace_crops=revision is not None)
            manifest["datasets"][dataset][kind] = record
            print(f"{dataset} {kind}: {record['rows']} projected rows", flush=True)
    manifest["status"] = "complete"
    manifest["projection_script_sha256"] = sha256_file(Path(__file__))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def load_rows(root: Path, dataset: str, kind: str, *, matched_only=False, primary_only=False):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("analysis projection incomplete")
    info = manifest["datasets"][dataset][kind]
    path = root / info["path"]
    if sha256_file(path) != info["sha256"]:
        raise ValueError(f"analysis projection hash mismatch: {path}")
    filters = []
    if matched_only:
        filters.append(("matched", "=", True))
    if primary_only:
        filters.append(("experiment_arm", "=", "primary"))
    return pq.read_table(path, filters=filters or None).to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--corrected", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.parent.resolve(), args.corrected.resolve() if args.corrected else None,
            args.output.resolve())


if __name__ == "__main__":
    main()
