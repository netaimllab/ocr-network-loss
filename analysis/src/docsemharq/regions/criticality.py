from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from docsemharq.core import Region


TYPE_PRIORITY = {
    "key_field": 1.00,
    "total": 1.00,
    "date": 1.00,
    "company": 1.00,
    "address": 1.00,
    "docvqa_relevant": 1.00,
    "table_cell": 0.85,
    "table_line": 0.85,
    "dense_text": 0.75,
    "text_line": 0.75,
    "signature": 0.70,
    "stamp": 0.70,
    "logo": 0.35,
    "background": 0.05,
}


@dataclass(frozen=True)
class CriticalityWeights:
    w_text: float = 0.25
    w_conf: float = 0.20
    w_type: float = 0.30
    w_task: float = 0.15
    w_area: float = 0.05
    w_pos: float = 0.05


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def tokenize_lowercase_strip(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in normalized)
    tokens = re.split(r"\s+", normalized.strip())
    return {tok for tok in tokens if tok and len(tok) > 1 and tok not in ENGLISH_STOP_WORDS}


def text_density(region: Region) -> float:
    chars = len(region.ocr_text or "")
    area = max(1, region.area)
    return clip01(chars / max(20.0, area / 300.0))


def area_penalty(region: Region, page_area: int | None = None) -> float:
    if page_area is None or page_area <= 0:
        return 1.0
    return 1.0 - clip01(region.area / page_area)


def position_prior(region: Region, page_height: int | None = None) -> float:
    if page_height is None or page_height <= 0:
        return 0.5
    y_center = (region.bbox_xyxy[1] + region.bbox_xyxy[3]) / 2.0
    # Slightly prefer the lower half for receipts/forms where totals often appear there.
    return clip01(0.4 + 0.4 * (y_center / page_height))


def task_priority(region: Region, task_context: dict | None = None) -> float:
    tags = set(region.task_tags)
    if tags & {"kie_total", "kie_date", "kie_company", "kie_address", "docvqa"}:
        return 1.0
    if "ocr" in tags:
        return 0.7
    return 0.3


def docvqa_question_overlap(region: Region, question_text: str) -> float:
    q_tokens = tokenize_lowercase_strip(question_text)
    r_tokens = tokenize_lowercase_strip(region.ocr_text or "")
    return len(q_tokens.intersection(r_tokens)) / max(len(q_tokens), 1)


def compute_region_criticality(
    region: Region,
    task_context: dict | None = None,
    weights: CriticalityWeights = CriticalityWeights(),
) -> float:
    task_context = task_context or {}
    page_area = task_context.get("page_area")
    page_height = task_context.get("page_height")
    if task_context.get("task") == "docvqa" and task_context.get("question_text"):
        overlap = docvqa_question_overlap(region, task_context["question_text"])
        type_prior = TYPE_PRIORITY.get(region.region_type, 0.5)
        return clip01(0.6 * overlap + 0.4 * type_prior + 0.1)

    score = (
        weights.w_text * text_density(region)
        + weights.w_conf * clip01(region.detector_confidence)
        + weights.w_type * TYPE_PRIORITY.get(region.region_type, 0.5)
        + weights.w_task * task_priority(region, task_context)
        + weights.w_area * area_penalty(region, page_area)
        + weights.w_pos * position_prior(region, page_height)
    )
    return clip01(score)


def compute_criticality(regions: list[Region], task_context: dict | None = None) -> list[Region]:
    return [r.with_criticality(compute_region_criticality(r, task_context)) for r in regions]
