"""Isolated, hash-bound Array revision generation; never modifies the parent run."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from docsemharq.calibration import conditions
from docsemharq.calibration.ground_truth import build_gt_calibration_dataset
from docsemharq.codecs.roi import RoiConfig
from docsemharq.experiments.gt_inputs import gt_boxes_from_record, load_cached_regions, load_records
from docsemharq.experiments.manifests import select_records_from_manifest, sha256_file
from docsemharq.experiments.provenance import environment_snapshot, sha256_directory

RUN_ID = "array-r1-geometry-20261116-01"
PARENT_ID = "confirm-v2p3-20260716-01"
BUDGETS = [40960, 81920, 163840, 327680]
LOSSES = [0.0, 0.05, 0.1, 0.2]
SEEDS = [20260101, 20260108, 20260115, 20260122, 20260129]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if tmp.exists():
        raise FileExistsError(f"preserve unfinished temporary file: {tmp}")
    with tmp.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def write_rows(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def source_identity(snapshot: Path) -> str:
    manifest_path = snapshot / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest["files"].items():
        if sha256_file(snapshot / name) != expected:
            raise ValueError(f"source snapshot hash mismatch: {name}")
    imported = Path(conditions.__file__).resolve()
    if not imported.is_relative_to(snapshot.resolve()):
        raise ValueError(f"wrong imported source: {imported}")
    if sha256_file(Path(__file__)) != manifest["files"]["scripts/array_revision_generate.py"]:
        raise ValueError("revision driver differs from frozen source")
    return sha256_file(manifest_path)


def channel_record(packets, received, log: dict) -> dict:
    received_ids = {p.packet_id for p in received}
    streams = defaultdict(list)
    for packet in packets:
        streams[str(packet.region_ids[0] if packet.region_ids else 0)].append(packet.packet_id)
    return {
        **log,
        "streams": {
            name: {"packet_ids": ids, "survived": all(i in received_ids for i in ids)}
            for name, ids in streams.items()
        },
        "packet_payload_bytes": [len(p.payload) for p in packets],
        "packet_payload_sha256": [hashlib.sha256(p.payload).hexdigest() for p in packets],
    }


@contextmanager
def observe_reconstruction(output: list[dict]):
    """Observe existing functions without altering packets, images or RNG calls."""
    from docsemharq.baselines import full_page
    from docsemharq.pipeline import evaluate

    original_reconstruct = conditions.reconstruct_condition
    originals = [(module, module.simulate_channel) for module in (evaluate, full_page)]
    if originals[0][1] is not originals[1][1]:
        raise ValueError("channel implementations differ; observation hook needs review")
    channel_calls: list[dict] = []

    def wrapped_channel(*args, **kwargs):
        received, log = originals[0][1](*args, **kwargs)
        channel_calls.append(channel_record(args[0], received, log))
        return received, log

    def wrapped_reconstruct(*args, **kwargs):
        channel_calls.clear()
        image, log = original_reconstruct(*args, **kwargs)
        output.append({
            "image_id": kwargs["image_id"], "reconstruction_mode": kwargs["mode"],
            "codec": kwargs["codec"], "nominal_budget_bits": kwargs["b_max"],
            "loss_rate": kwargs["loss_rate"], "channel_seed": kwargs["seed"],
            "burst_profile": kwargs.get("burst_profile"),
            "reconstruction_size": list(image.size),
            "reconstruction_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "channel_calls": list(channel_calls), "decoder_log": log,
        })
        return image, log

    try:
        for module, _ in originals:
            module.simulate_channel = wrapped_channel
        conditions.reconstruct_condition = wrapped_reconstruct
        yield
    finally:
        for module, function in originals:
            module.simulate_channel = function
        conditions.reconstruct_condition = original_reconstruct


def check_lock(path: Path) -> dict:
    mismatches = {}
    checked = 0
    for line in path.read_text().splitlines():
        if "==" not in line or line.startswith("#"):
            continue
        name, expected = line.split("==", 1)
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        checked += 1
        if actual != expected:
            mismatches[name] = {"expected": expected, "actual": actual}
    if mismatches:
        raise ValueError(f"frozen dependency lock mismatch: {mismatches}")
    return {"packages_checked": checked, "mismatches": mismatches}


def load_inputs(project: Path, snapshot: Path):
    os.chdir(project)
    source_sha = source_identity(snapshot)
    parent = project / "results/calibration/runs" / PARENT_ID
    manifest = json.loads((parent / "run_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("parent run incomplete")
    config = manifest["configuration"]
    for name, entry in config["archived_provenance"].items():
        if sha256_file(parent / "provenance" / name) != entry["sha256"]:
            raise ValueError(f"parent provenance changed: {name}")
    if config["channel_seeds"] != SEEDS:
        raise ValueError("parent seed mismatch")
    cache = project / "data/cache/protocol-v2" / PARENT_ID
    if sha256_file(cache / "cache_manifest.json") != config["ocr_cache_manifest_sha256"]:
        raise ValueError("parent OCR cache manifest mismatch")
    cache_manifest = json.loads((cache / "cache_manifest.json").read_text())
    datasets = {}
    for dataset in ("sroie", "funsd"):
        page_path = parent / "page_manifests" / f"{dataset}.json"
        if sha256_file(page_path) != manifest["datasets"][dataset]["page_manifest_sha256"]:
            raise ValueError("page manifest mismatch")
        frozen = json.loads(page_path.read_text())
        source, records = load_records(dataset)
        if sha256_file(source) != frozen["source_manifest_sha256"]:
            raise ValueError(f"processed record bytes changed: {dataset}")
        selected = select_records_from_manifest(records, frozen)
        cache_file = cache / dataset / "regions.jsonl"
        if sha256_file(cache_file) != cache_manifest["datasets"][dataset]["regions_sha256"]:
            raise ValueError("cached proposal bytes changed")
        regions = load_cached_regions(
            dataset, cache, expected_page_ids=[p["image_id"] for p in selected],
            expected_model_revision=config["model_revision"],
            expected_code_git_sha=config["git_sha"],
        )
        detection_path = parent / f"gt_{dataset}_detection.jsonl"
        if sha256_file(detection_path) != manifest["datasets"][dataset]["detection_sha256"]:
            raise ValueError("parent detection output changed")
        old_bits = {}
        for line in detection_path.open():
            row = json.loads(line)
            if row["reconstruction_mode"] == "base_crops" and row["matching_iou_threshold"] == 0.5:
                key = (row["image_id"], row["nominal_budget_bits"], row["loss_rate"], row["trace_seed"])
                old_bits[key] = row["actual_total_bits"]
        datasets[dataset] = (selected, regions, old_bits)
    return parent, manifest, source_sha, datasets


def preflight(project: Path, snapshot: Path, output: Path) -> None:
    parent, manifest, source_sha, datasets = load_inputs(project, snapshot)
    config = manifest["configuration"]
    lock_check = check_lock(parent / "provenance/requirements-gpu-lock.txt")
    model_dirs = [Path(config[k]) for k in (
        "paddle_detection_model_dir", "paddle_recognition_model_dir"
    )]
    hashes = [sha256_directory(path) for path in model_dirs]
    revision = f"paddle-det:{hashes[0]};paddle-rec:{hashes[1]}"
    if revision != config["model_revision"]:
        raise ValueError("model weights/configuration changed")
    environment = environment_snapshot("paddle")
    if environment["pip_check"]["returncode"] or environment["gpu_runtime_probe"]["returncode"]:
        raise ValueError("GPU or dependency preflight failed")
    if not all(environment["pillow_codec_features"].values()):
        raise ValueError("missing codec feature")
    if output.exists():
        raise FileExistsError(f"preserve existing preflight: {output}")
    output.mkdir(parents=True)
    write_json(output / "preflight.json", {
        "status": "pass", "run_id": RUN_ID, "source_manifest_sha256": source_sha,
        "parent_manifest_sha256": sha256_file(parent / "run_manifest.json"),
        "model_revision": revision, "lock_check": lock_check, "environment": environment,
        "datasets": {d: {"pages": len(values[0]), "crop_conditions": len(values[2])}
                     for d, values in datasets.items()},
    })
    # Private canonical records permit later split/merge evaluation without publishing pixels.
    for dataset, (records, _regions, _bits) in datasets.items():
        from PIL import Image
        annotations = []
        for i, record in enumerate(records):
            with Image.open(record["image_path"]) as image:
                size = list(image.size)
            annotations.append({
                "dataset": dataset, "image_id": record["image_id"],
                "split": record["split"], "page_index": i, "native_size": size,
                "gt_boxes": gt_boxes_from_record(record), "source_record": record,
            })
        write_rows(output / f"{dataset}_annotations_private.jsonl", annotations)
    print("REVISION PREFLIGHT PASS", flush=True)


def generate(project: Path, snapshot: Path, output: Path, preflight_path: Path) -> None:
    from PIL import Image
    from docsemharq.ocr.paddle_ocr import build_engine
    from docsemharq.pipeline.evaluate import make_paddle_ocr_regions_fn

    parent, parent_manifest, source_sha, datasets = load_inputs(project, snapshot)
    config = parent_manifest["configuration"]
    pf = json.loads(preflight_path.read_text())
    if (pf["status"] != "pass" or pf["source_manifest_sha256"] != source_sha
            or pf["parent_manifest_sha256"] != sha256_file(parent / "run_manifest.json")):
        raise ValueError("preflight does not bind these inputs")
    check_lock(parent / "provenance/requirements-gpu-lock.txt")
    model_hashes = [sha256_directory(config[key]) for key in (
        "paddle_detection_model_dir", "paddle_recognition_model_dir")]
    if f"paddle-det:{model_hashes[0]};paddle-rec:{model_hashes[1]}" != pf["model_revision"]:
        raise ValueError("model changed since preflight")
    if output.resolve() == parent.resolve() or output.name != RUN_ID:
        raise ValueError("revision output must have the new run identity")
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "run_id": RUN_ID, "purpose": "post_review_geometry_correction",
        "parent_run_id": PARENT_ID,
        "parent_manifest_sha256": sha256_file(parent / "run_manifest.json"),
        "source_manifest_sha256": source_sha,
        "preflight_sha256": sha256_file(preflight_path),
        "budgets": BUDGETS, "losses": LOSSES, "seeds": SEEDS,
        "mode": "base_crops", "codec": "webp", "roi_config": config["roi_config"],
        "model_revision": config["model_revision"],
    }
    identity_path = output / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("resume identity changed")
    else:
        write_json(identity_path, identity)
    roi = dict(config["roi_config"])
    for key in ("base_quality_ladder", "base_resolution_ladder", "region_quality_ladder"):
        roi[key] = tuple(roi[key])
    cfg = RoiConfig(**roi)
    engine = build_engine(
        lang="en", device="gpu", text_detection_model_dir=config["paddle_detection_model_dir"],
        text_recognition_model_dir=config["paddle_recognition_model_dir"],
    )
    ocr = make_paddle_ocr_regions_fn(engine)
    completed = []
    for dataset, (records, regions, old_bits) in datasets.items():
        for index, record in enumerate(records):
            page = str(record["image_id"])
            part = output / "pages" / dataset / f"{index:03d}-{page}"
            done = part / "complete.json"
            if done.exists():
                entry = json.loads(done.read_text())
                for name, expected in entry["sha256"].items():
                    if sha256_file(part / name) != expected:
                        raise ValueError(f"completed page changed: {part/name}")
                completed.append(entry)
                print(f"verified completed {dataset} {index+1}/{len(records)}", flush=True)
                continue
            if part.exists() and any(part.iterdir()):
                raise FileExistsError(f"preserve unfinished page before retry: {part}")
            part.mkdir(parents=True, exist_ok=True)
            start = time.monotonic()
            with Image.open(record["image_path"]) as source:
                image = source.convert("RGB")
            item = {
                "dataset": dataset, "image_id": page, "split": record["split"],
                "image": image, "regions": regions[page],
            }
            telemetry: list[dict] = []
            with observe_reconstruction(telemetry):
                samples, detection = build_gt_calibration_dataset(
                    [item], ocr, {page: gt_boxes_from_record(record)}, budgets=BUDGETS,
                    loss_rates=LOSSES, cfg=cfg, channel_seeds=SEEDS,
                    reconstruction_modes=("base_crops",), codecs=("webp",),
                    code_git_sha=f"snapshot:{source_sha}", run_id=RUN_ID,
                    model_revision=config["model_revision"],
                    confidence_interface=config["confidence_interface"],
                    protocol_version="v2.3-2026-07-16+array-r1-geometry",
                    matching_iou_thresholds=(0.30, 0.50, 0.70), item_index_offset=index,
                )
            if len(telemetry) != 80 or len(detection) != 240:
                raise ValueError("incomplete page-condition matrix")
            for row in samples + detection:
                row["experiment_arm"] = "primary"
                row["source_snapshot_sha256"] = source_sha
                row["parent_generation_git_sha"] = config["git_sha"]
            for row in detection:
                key = (page, row["nominal_budget_bits"], row["loss_rate"], row["trace_seed"])
                if row["actual_total_bits"] != old_bits[key] or row["budget_infeasible"]:
                    raise ValueError(f"geometry correction changed encoding/accounting: {key}")
            for row in telemetry:
                row.update(dataset=dataset, split=record["split"], page_index=index,
                           run_id=RUN_ID, source_snapshot_sha256=source_sha)
            write_rows(part / "samples.jsonl", samples)
            write_rows(part / "detection.jsonl", detection)
            write_rows(part / "telemetry.jsonl", telemetry)
            entry = {
                "dataset": dataset, "image_id": page, "page_index": index,
                "split": record["split"], "prediction_rows": len(samples),
                "detection_rows": len(detection), "conditions": len(telemetry),
                "elapsed_seconds": time.monotonic() - start,
                "sha256": {name: sha256_file(part / name) for name in (
                    "samples.jsonl", "detection.jsonl", "telemetry.jsonl")},
            }
            write_json(done, entry)
            completed.append(entry)
            print(f"[{dataset}] corrected {index+1}/{len(records)} pages; "
                  f"rows={len(samples)} seconds={entry['elapsed_seconds']:.1f}", flush=True)
    if len(completed) != 166 or sum(e["conditions"] for e in completed) != 13280:
        raise ValueError("revision grid incomplete")
    final_path = output / "run_manifest.json"
    final = {"status": "complete", "identity": identity, "pages": completed}
    if final_path.exists() and json.loads(final_path.read_text()) != final:
        raise ValueError("completed run manifest changed")
    if not final_path.exists():
        write_json(final_path, final)
    print(f"GEOMETRY CORRECTION COMPLETE -> {final_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "generate"))
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", type=Path)
    args = parser.parse_args()
    project, snapshot, output = (p.resolve() for p in (
        args.project_root, args.snapshot_root, args.output
    ))
    if args.stage == "preflight":
        preflight(project, snapshot, output)
    else:
        if args.preflight is None:
            parser.error("generate requires --preflight")
        output.parent.mkdir(parents=True, exist_ok=True)
        with (output.parent / f".{RUN_ID}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            generate(project, snapshot, output, args.preflight.resolve())


if __name__ == "__main__":
    main()
