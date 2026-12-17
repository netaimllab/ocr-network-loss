"""Immutable page manifests for pilot and confirmatory experiment runs."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

MANIFEST_VERSION = "page-manifest-v2"


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for an input artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_seed(seed: int, dataset: str, split: str) -> int:
    payload = f"{seed}:{dataset}:{split}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _validate_records(records: Iterable[dict[str, Any]], dataset: str) -> list[dict[str, Any]]:
    selected = [dict(row) for row in records if str(row.get("dataset", dataset)) == dataset]
    ids = [str(row.get("image_id", "")) for row in selected]
    if any(not image_id for image_id in ids):
        raise ValueError("every source record must have a non-empty image_id")
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate image_id in source records for {dataset}")
    return selected


def _validate_page_hashes(pages: list[dict[str, Any]]) -> None:
    hashes = [str(page.get("image_sha256", "")) for page in pages]
    if any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value.lower()) for value in hashes):
        raise ValueError("frozen page manifest contains an invalid image SHA-256")
    if len(hashes) != len(set(hashes)):
        raise ValueError(
            "frozen page manifest contains duplicate image content; "
            "validation/test pages must be byte-disjoint"
        )


def _page_identities(pages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "image_id": str(page["image_id"]),
            "split": str(page["split"]),
            "image_sha256": str(page["image_sha256"]),
        }
        for page in pages
    ]


def _load_pilot_exclusion(
    exclusion_manifest_path: str | Path | None,
    *,
    dataset: str,
    source_sha256: str,
    required_splits: tuple[str, ...],
) -> tuple[str, list[dict[str, str]]]:
    if exclusion_manifest_path is None:
        raise ValueError("confirmatory manifests require a frozen pilot exclusion manifest")
    path = Path(exclusion_manifest_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": dataset,
        "purpose": "pilot",
        "source_manifest_sha256": source_sha256,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"pilot exclusion manifest mismatch for {key}: "
                f"expected {value!r}, found {manifest.get(key)!r}"
            )
    if tuple(manifest.get("splits", [])) != required_splits:
        raise ValueError("pilot exclusion manifest split mismatch")
    pages = _page_identities(manifest.get("pages", []))
    if not pages:
        raise ValueError("pilot exclusion manifest contains no pages")
    page_ids = [page["image_id"] for page in pages]
    if len(page_ids) != len(set(page_ids)):
        raise ValueError("pilot exclusion manifest contains duplicate page IDs")
    _validate_page_hashes(pages)
    return sha256_file(path), pages


def _validate_frozen_manifest(
    frozen: dict[str, Any],
    *,
    dataset: str,
    purpose: str,
    source_sha256: str,
    required_splits: tuple[str, ...],
    seed: int,
    max_pages_per_split: int | None,
    exclusion_manifest_sha256: str | None,
    excluded_pages: list[dict[str, str]],
    expected_excluded_pages_per_split: int | None,
) -> None:
    expected = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": dataset,
        "purpose": purpose,
        "source_manifest_sha256": source_sha256,
        "seed": seed,
        "max_pages_per_split": max_pages_per_split,
    }
    if purpose == "confirmatory":
        expected.update(
            {
                "exclusion_manifest_sha256": exclusion_manifest_sha256,
                "excluded_pages": excluded_pages,
                "expected_excluded_pages_per_split": expected_excluded_pages_per_split,
            }
        )
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise ValueError(
                f"frozen page manifest mismatch for {key}: "
                f"expected {value!r}, found {frozen.get(key)!r}"
            )
    frozen_splits = tuple(frozen.get("splits", []))
    if frozen_splits != required_splits:
        raise ValueError(
            f"frozen page manifest split mismatch: expected {required_splits}, "
            f"found {frozen_splits}"
        )
    page_ids = [str(row.get("image_id", "")) for row in frozen.get("pages", [])]
    if not page_ids or len(page_ids) != len(set(page_ids)):
        raise ValueError("frozen page manifest is empty or contains duplicate page IDs")
    _validate_page_hashes(list(frozen.get("pages", [])))
    frozen_page_ids = {str(row["image_id"]) for row in frozen.get("pages", [])}
    frozen_page_hashes = {str(row["image_sha256"]) for row in frozen.get("pages", [])}
    excluded_page_ids = {row["image_id"] for row in excluded_pages}
    excluded_page_hashes = {row["image_sha256"] for row in excluded_pages}
    if frozen_page_ids & excluded_page_ids or frozen_page_hashes & excluded_page_hashes:
        raise ValueError("frozen confirmatory pages overlap the pilot exclusion manifest")
    invalid_page_splits = sorted(
        {
            str(row.get("split", ""))
            for row in frozen.get("pages", [])
            if str(row.get("split", "")) not in required_splits
        }
    )
    if invalid_page_splits:
        raise ValueError(f"frozen page manifest contains unexpected splits: {invalid_page_splits}")


def freeze_page_manifest(
    records: Iterable[dict[str, Any]],
    source_manifest_path: str | Path,
    output_path: str | Path,
    *,
    dataset: str,
    purpose: str,
    splits: tuple[str, ...] = ("val", "test"),
    seed: int = 20260101,
    max_pages_per_split: int | None = None,
    exclusion_manifest_path: str | Path | None = None,
    expected_excluded_pages_per_split: int | None = None,
) -> dict[str, Any]:
    """Create or validate an immutable page-selection manifest.

    Confirmatory manifests contain every eligible non-pilot page and require the
    frozen pilot manifest as an exclusion input. A page cap is allowed only for
    ``purpose='pilot'``. Existing manifests are validated and replayed; this
    function never silently changes their membership.
    """
    if purpose not in {"pilot", "confirmatory"}:
        raise ValueError("purpose must be 'pilot' or 'confirmatory'")
    if purpose == "confirmatory" and max_pages_per_split is not None:
        raise ValueError("confirmatory manifests cannot use a page cap")
    if purpose == "pilot" and exclusion_manifest_path is not None:
        raise ValueError("pilot manifests cannot use an exclusion manifest")
    if purpose == "pilot" and expected_excluded_pages_per_split is not None:
        raise ValueError("pilot manifests cannot require excluded pages")
    if expected_excluded_pages_per_split is not None and expected_excluded_pages_per_split <= 0:
        raise ValueError("expected excluded pages per split must be positive")
    if max_pages_per_split is not None and max_pages_per_split <= 0:
        raise ValueError("max_pages_per_split must be positive")
    if not splits:
        raise ValueError("at least one split is required")

    source_path = Path(source_manifest_path)
    output = Path(output_path)
    source_sha256 = sha256_file(source_path)
    if purpose == "confirmatory":
        exclusion_sha256, excluded_pages = _load_pilot_exclusion(
            exclusion_manifest_path,
            dataset=dataset,
            source_sha256=source_sha256,
            required_splits=splits,
        )
    else:
        exclusion_sha256, excluded_pages = None, []
    if expected_excluded_pages_per_split is not None:
        counts = Counter(page["split"] for page in excluded_pages)
        expected_counts = {
            split: expected_excluded_pages_per_split for split in splits
        }
        if counts != expected_counts:
            raise ValueError(
                "pilot exclusion manifest does not contain the required pages per split"
            )
    if output.exists():
        frozen = json.loads(output.read_text(encoding="utf-8"))
        _validate_frozen_manifest(
            frozen,
            dataset=dataset,
            purpose=purpose,
            source_sha256=source_sha256,
            required_splits=splits,
            seed=seed,
            max_pages_per_split=max_pages_per_split,
            exclusion_manifest_sha256=exclusion_sha256,
            excluded_pages=excluded_pages,
            expected_excluded_pages_per_split=expected_excluded_pages_per_split,
        )
        return frozen

    source_records = _validate_records(records, dataset)
    records_by_id = {str(row["image_id"]): row for row in source_records}
    for excluded in excluded_pages:
        image_id = excluded["image_id"]
        if image_id not in records_by_id:
            raise ValueError(f"pilot exclusion page {image_id!r} is absent from source records")
        source_record = records_by_id[image_id]
        if str(source_record.get("split")) != excluded["split"]:
            raise ValueError(f"pilot exclusion split changed for page {image_id}")
        source_image = Path(str(source_record.get("image_path") or ""))
        if not source_image.is_file() or sha256_file(source_image) != excluded["image_sha256"]:
            raise ValueError(f"pilot exclusion image changed for page {image_id}")
    excluded_ids = {page["image_id"] for page in excluded_pages}
    excluded_hashes = {page["image_sha256"] for page in excluded_pages}
    pages: list[dict[str, Any]] = []
    for split in splits:
        candidates = [row for row in source_records if str(row.get("split")) == split]
        candidates.sort(key=lambda row: str(row["image_id"]))
        random.Random(_split_seed(seed, dataset, split)).shuffle(candidates)
        if max_pages_per_split is not None:
            candidates = candidates[:max_pages_per_split]
        for row in candidates:
            image_path = Path(str(row.get("image_path") or ""))
            if not image_path.is_file():
                raise FileNotFoundError(f"missing image for {row['image_id']}: {image_path}")
            image_sha256 = sha256_file(image_path)
            if str(row["image_id"]) in excluded_ids or image_sha256 in excluded_hashes:
                continue
            pages.append(
                {
                    "image_id": str(row["image_id"]),
                    "split": split,
                    "image_path": str(image_path),
                    "image_sha256": image_sha256,
                }
            )
        if not any(page["split"] == split for page in pages):
            raise ValueError(f"no eligible non-pilot {dataset} pages for split {split!r}")

    _validate_page_hashes(pages)

    frozen = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": dataset,
        "purpose": purpose,
        "seed": seed,
        "splits": list(splits),
        "max_pages_per_split": max_pages_per_split,
        "source_manifest_path": str(source_path),
        "source_manifest_sha256": source_sha256,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pages": pages,
        **(
            {
                "exclusion_manifest_sha256": exclusion_sha256,
                "excluded_pages": excluded_pages,
                "expected_excluded_pages_per_split": expected_excluded_pages_per_split,
            }
            if purpose == "confirmatory"
            else {}
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(frozen, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    return frozen


def select_records_from_manifest(
    records: Iterable[dict[str, Any]], frozen: dict[str, Any]
) -> list[dict[str, Any]]:
    """Replay frozen manifest order and validate split/path/hash identity."""
    by_id = {str(row["image_id"]): dict(row) for row in records}
    selected: list[dict[str, Any]] = []
    for page in frozen.get("pages", []):
        image_id = str(page["image_id"])
        if image_id not in by_id:
            raise ValueError(f"frozen page {image_id!r} is absent from source records")
        row = by_id[image_id]
        if str(row.get("split")) != str(page["split"]):
            raise ValueError(f"split changed for frozen page {image_id}")
        image_path = Path(str(row.get("image_path") or ""))
        if image_path.resolve() != Path(str(page.get("image_path") or "")).resolve():
            raise ValueError(f"image path changed for frozen page {image_id}")
        if sha256_file(image_path) != str(page["image_sha256"]):
            raise ValueError(f"image content changed for frozen page {image_id}")
        selected.append(row)
    return selected
