from __future__ import annotations

from statistics import mean

from docsemharq.core import Region
from docsemharq.regions.criticality import TYPE_PRIORITY


def area(bbox: tuple[int, int, int, int]) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def intersection(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return area((x1, y1, x2, y2))


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return 0.0 if union <= 0 else inter / union


def union_bbox(boxes) -> tuple[int, int, int, int]:
    boxes = list(boxes)
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def highest_priority_type(regions: list[Region]) -> str:
    return max(regions, key=lambda r: TYPE_PRIORITY.get(r.region_type, 0.0)).region_type


def merge_overlapping_regions(
    regions: list[Region],
    iou_threshold: float = 0.2,
    max_merged_area_ratio: float = 0.15,
    page_area: int | None = None,
) -> list[Region]:
    if not regions:
        return []
    if page_area is None:
        page_area = max(1, area(union_bbox(r.bbox_xyxy for r in regions)))
    else:
        page_area = max(1, int(page_area))

    ordered = sorted(regions, key=lambda r: (-r.criticality, r.region_id))
    out: list[Region] = []
    consumed: set[int] = set()
    for i, region in enumerate(ordered):
        if i in consumed:
            continue
        cluster = [region]
        for j, other in enumerate(ordered[i + 1 :], start=i + 1):
            if j in consumed:
                continue
            if iou(region.bbox_xyxy, other.bbox_xyxy) >= iou_threshold:
                cluster.append(other)
                consumed.add(j)
        merged_bbox = union_bbox(r.bbox_xyxy for r in cluster)
        if area(merged_bbox) / page_area > max_merged_area_ratio:
            out.extend(cluster)
            continue
        out.append(
            Region(
                image_id=region.image_id,
                region_id=min(r.region_id for r in cluster),
                bbox_xyxy=merged_bbox,
                region_type=highest_priority_type(cluster),
                ocr_text=" ".join((r.ocr_text or "") for r in cluster).strip(),
                detector_confidence=mean(r.detector_confidence for r in cluster),
                task_tags=tuple(sorted({tag for r in cluster for tag in r.task_tags})),
                criticality=max(r.criticality for r in cluster),
            )
        )
    return sorted(out, key=lambda r: r.region_id)
