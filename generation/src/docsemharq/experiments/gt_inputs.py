"""Load dataset records, cached OCR regions and ground-truth annotation boxes."""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path
from typing import Any

from docsemharq.calibration.ground_truth import GtBox
from docsemharq.core import Region


def load_records(
    dataset: str, data_root: str | Path = "data"
) -> tuple[Path, list[dict[str, Any]]]:
    root = Path(data_root)
    manifest_path = root / "processed" / dataset / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing processed dataset manifest: {manifest_path}")
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"processed dataset manifest is empty: {manifest_path}")
    return manifest_path, records


def _load_region_file(
    cache_path: Path,
    *,
    dataset: str,
    expected_page_ids: list[str] | None,
    expected_model_revision: str | None,
    expected_code_git_sha: str | None,
    strict: bool,
) -> dict[str, list[Region]]:
    regions: dict[str, list[Region]] = collections.defaultdict(list)
    if expected_page_ids is not None:
        for image_id in expected_page_ids:
            regions[str(image_id)] = []
    if not cache_path.is_file():
        raise FileNotFoundError(f"missing immutable OCR cache: {cache_path}")
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("dataset", dataset)) != dataset:
            raise ValueError(f"cached row has the wrong dataset for {row['image_id']}")
        bbox_values = [int(value) for value in row["bbox_xyxy"]]
        if len(bbox_values) != 4:
            raise ValueError(f"invalid cached bbox for {row['image_id']}")
        bbox = (bbox_values[0], bbox_values[1], bbox_values[2], bbox_values[3])
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"cached bbox has non-positive area for {row['image_id']}")
        confidence = float(row.get("detector_confidence", 0.5))
        criticality = float(row.get("criticality", 0.5))
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError(f"invalid cached confidence for {row['image_id']}")
        if not math.isfinite(criticality) or not 0.0 <= criticality <= 1.0:
            raise ValueError(f"invalid cached criticality for {row['image_id']}")
        if strict and (
            row.get("synthetic_fixture") is not False
            or row.get("annotation_features_used") is not False
            or not row.get("model_revision")
            or not row.get("code_git_sha")
        ):
            raise ValueError(
                f"strict cache row lacks non-synthetic/no-annotation provenance for {row['image_id']}"
            )
        if (
            expected_model_revision is not None
            and row.get("model_revision") != expected_model_revision
        ):
            raise ValueError(f"cached model revision differs for {row['image_id']}")
        if (
            expected_code_git_sha is not None
            and row.get("code_git_sha") != expected_code_git_sha
        ):
            raise ValueError(f"cached code Git SHA differs for {row['image_id']}")
        if any(
            existing.region_id == int(row["region_id"])
            for existing in regions[str(row["image_id"])]
        ):
            raise ValueError(f"duplicate cached region ID for {row['image_id']}")
        regions[str(row["image_id"])].append(
            Region(
                image_id=str(row["image_id"]),
                region_id=int(row["region_id"]),
                bbox_xyxy=bbox,
                region_type=str(row.get("region_type", "text_line")),
                ocr_text=str(row.get("ocr_text", "")),
                detector_confidence=confidence,
                task_tags=tuple(row.get("task_tags", ())),
                criticality=criticality,
            )
        )
    unexpected = sorted(set(regions) - set(expected_page_ids or regions))
    if unexpected:
        raise ValueError(f"OCR cache contains unexpected pages for {dataset}: {unexpected[:5]}")
    return regions


def load_cached_regions(
    dataset: str,
    cache_root: str | Path,
    *,
    expected_page_ids: list[str] | None = None,
    expected_model_revision: str | None = None,
    expected_code_git_sha: str | None = None,
) -> dict[str, list[Region]]:
    return _load_region_file(
        Path(cache_root) / dataset / "regions.jsonl",
        dataset=dataset,
        expected_page_ids=expected_page_ids,
        expected_model_revision=expected_model_revision,
        expected_code_git_sha=expected_code_git_sha,
        strict=True,
    )


def load_records_and_regions(
    dataset: str,
    data_root: str | Path = "data",
    cache_root: str | Path | None = None,
    *,
    expected_page_ids: list[str] | None = None,
) -> tuple[Path, list[dict[str, Any]], dict[str, list[Region]]]:
    """Load processed records and verify the specified OCR cache."""
    source, records = load_records(dataset, data_root)
    if cache_root is None:
        # Compatibility with the legacy layout data/cache/ocr_<dataset>/regions.jsonl.
        legacy = Path(data_root) / "cache" / f"ocr_{dataset}" / "regions.jsonl"
        return source, records, _load_region_file(
            legacy,
            dataset=dataset,
            expected_page_ids=expected_page_ids,
            expected_model_revision=None,
            expected_code_git_sha=None,
            strict=False,
        )
    return source, records, load_cached_regions(
        dataset,
        cache_root,
        expected_page_ids=expected_page_ids,
    )


def gt_boxes_from_record(record: dict[str, Any]) -> list[GtBox]:
    dataset = str(record.get("dataset", ""))
    if dataset == "sroie":
        raw_boxes = record.get("gt_boxes", [])
    elif dataset == "funsd":
        raw_boxes = record.get("ground_truth", {}).get("entities", [])
    else:
        raise ValueError(f"unsupported calibration dataset: {dataset}")
    boxes: list[GtBox] = []
    for index, raw in enumerate(raw_boxes):
        bbox = raw.get("bbox_xyxy", raw.get("box"))
        text = str(raw.get("text", "")).strip()
        if not bbox or len(bbox) != 4 or not text:
            continue
        try:
            values = [int(round(float(value))) for value in bbox]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid GT box {index} for {record.get('image_id')}") from exc
        if len(values) != 4:
            raise ValueError(f"invalid GT box {index} for {record.get('image_id')}")
        box = (values[0], values[1], values[2], values[3])
        boxes.append((box, text))
    return boxes
