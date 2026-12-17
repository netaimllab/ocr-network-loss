"""Build annotation-based recognition samples and detection counts.

Scope A uses one-to-one prediction/annotation matches. Recognition correctness
is defined by normalized edit distance to the annotation text. Scope B also
counts missed annotations and unmatched predictions. Confidence is the score
emitted by OCR on the reconstructed image.

The parsers accept annotation text or dictionaries without loading images."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from docsemharq.codecs.image_codec import rescale_bbox
from docsemharq.protocol import CURRENT_PROTOCOL_VERSION
from docsemharq.regions.merge import iou
from docsemharq.tasks.ocr_metrics import normalized_edit_similarity

_WS = re.compile(r"\s+")


def normalize_text(s: str | None) -> str:
    """Normalize text with NFKC, case folding and whitespace collapse."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", str(s or "")).casefold()).strip()


GtBox = tuple[tuple[int, int, int, int], str]  # (bbox_xyxy, gt_text)
OcrRegionsFn = Callable[[Any], list[dict[str, Any]]]


@dataclass(frozen=True)
class GtMatchResult:
    """Store prediction rows and separate Scope B detection counts."""

    prediction_rows: list[dict[str, Any]]
    detection: dict[str, Any]


def _quad_to_bbox(coords: list[int]) -> tuple[int, int, int, int]:
    xs, ys = coords[0::2], coords[1::2]
    return (min(xs), min(ys), max(xs), max(ys))


def parse_sroie_boxes(content: str) -> list[GtBox]:
    """Parse a SROIE `box/*.txt` file: `x1,y1,...,x4,y4,TEXT` per line.

    The transcription may contain commas, so the first 8 comma tokens are the quad
    coordinates and everything after is the (comma-preserving) text.
    """
    out: list[GtBox] = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 9:
            continue
        try:
            coords = [int(round(float(p))) for p in parts[:8]]
        except ValueError:
            continue
        text = ",".join(parts[8:]).strip()
        if text:
            out.append((_quad_to_bbox(coords), text))
    return out


def parse_funsd_boxes(annotation: dict, level: str = "form") -> list[GtBox]:
    """Read FUNSD boxes and text from an annotation dictionary.

    Use level='form' for entity annotations or level='word' for word annotations.
    An entity can contain several words or lines."""
    out: list[GtBox] = []
    for entry in annotation.get("form", []):
        if level == "word":
            for w in entry.get("words", []):
                t = str(w.get("text") or "").strip()
                if t and w.get("box"):
                    b = w["box"]
                    out.append(((int(b[0]), int(b[1]), int(b[2]), int(b[3])), t))
        else:
            t = str(entry.get("text") or "").strip()
            if t and entry.get("box"):
                b = entry["box"]
                out.append(((int(b[0]), int(b[1]), int(b[2]), int(b[3])), t))
    return out


def region_correct_vs_gt(gt_text: str | None, recon_text: str, ned_threshold: float = 0.10) -> bool:
    """Test whether normalized edit distance to nonempty reference text meets the threshold."""
    gt = normalize_text(gt_text)
    if not gt:
        return False
    return normalized_edit_similarity(gt, normalize_text(recon_text)) >= (1.0 - ned_threshold)


def match_recon_to_gt(
    gt_boxes: list[GtBox],
    recon_regions: list[dict[str, Any]],
    scale: float = 1.0,
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Compatibility wrapper returning prediction rows from one-to-one matching."""
    return match_recon_to_gt_detailed(
        gt_boxes, recon_regions, scale=scale, iou_threshold=iou_threshold
    ).prediction_rows


def match_recon_to_gt_detailed(
    gt_boxes: list[GtBox],
    recon_regions: list[dict[str, Any]],
    scale: float = 1.0,
    iou_threshold: float = 0.5,
) -> GtMatchResult:
    """Match predictions to annotations by maximum total intersection over union.

    Ground-truth boxes use original-image coordinates. Predictions use transmission
    coordinates; scale maps the ground-truth boxes to that coordinate system.
    Edges below iou_threshold cannot be matched. Dummy nodes allow either side
    to remain unmatched, and each box can be matched at most once.
    Return matched recognition rows and separate detection counts."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")
    if scale <= 0.0:
        raise ValueError("scale must be positive")

    try:
        scaled: list[GtBox] = [(rescale_bbox(b, scale), t) for b, t in gt_boxes]
    except ValueError as exc:
        raise ValueError(f"invalid ground-truth box or scale: {exc}") from exc

    pred_boxes: list[tuple[int, int, int, int]] = []
    for rr in recon_regions:
        values = [int(value) for value in rr["bbox_xyxy"]]
        if len(values) != 4:
            raise ValueError("every prediction bbox_xyxy must contain four coordinates")
        pred_box = (values[0], values[1], values[2], values[3])
        if pred_box[2] <= pred_box[0] or pred_box[3] <= pred_box[1]:
            raise ValueError(f"prediction box has non-positive area: {pred_box}")
        score = float(rr.get("score", 0.0))
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"prediction confidence must be finite and in [0, 1]: {score}")
        pred_boxes.append(pred_box)
    n_pred, n_gt = len(pred_boxes), len(scaled)
    overlaps = np.zeros((n_pred, n_gt), dtype=float)
    for pred_idx, pred_box in enumerate(pred_boxes):
        for gt_idx, (gt_box, _text) in enumerate(scaled):
            overlaps[pred_idx, gt_idx] = iou(pred_box, gt_box)

    assigned: dict[int, int] = {}
    if n_pred and n_gt:
        # Real valid edges have negative cost; dummy assignments cost zero. The
        # augmented square problem therefore selects the globally best set of valid
        # one-to-one edges without forcing low-IoU matches.
        size = n_pred + n_gt
        cost = np.zeros((size, size), dtype=float)
        cost[:n_pred, :n_gt] = 1.0
        valid = overlaps >= iou_threshold
        cost[:n_pred, :n_gt][valid] = -overlaps[valid]
        rows, cols = linear_sum_assignment(cost)
        assigned = {
            int(pred_idx): int(gt_idx)
            for pred_idx, gt_idx in zip(rows, cols, strict=True)
            if pred_idx < n_pred and gt_idx < n_gt and valid[pred_idx, gt_idx]
        }

    samples: list[dict[str, Any]] = []
    for j, rr in enumerate(recon_regions):
        pred_id = rr.get("prediction_id", rr.get("region_id", j + 1))
        assigned_gt_idx: int | None = assigned.get(j)
        matched = assigned_gt_idx is not None
        best_iou = float(overlaps[j].max()) if n_gt else 0.0
        match_iou = float(overlaps[j, assigned_gt_idx]) if assigned_gt_idx is not None else 0.0
        matched_gt_box, best_text = (
            scaled[assigned_gt_idx] if assigned_gt_idx is not None else (None, None)
        )
        recon_text = str(rr.get("text", ""))
        samples.append(
            {
                "region_id": pred_id,
                "prediction_id": pred_id,
                "pred_bbox_xyxy": list(pred_boxes[j]),
                "raw_conf": float(rr.get("score", 0.0)),
                "best_iou": best_iou,
                "match_iou": match_iou,
                "matched": matched,
                "gt_id": (assigned_gt_idx + 1) if assigned_gt_idx is not None else None,
                "gt_bbox_xyxy": list(matched_gt_box) if matched_gt_box is not None else None,
                "gt_text": best_text if matched else "",
                "recon_text": recon_text,
                "correct": int(region_correct_vs_gt(best_text, recon_text)) if matched else 0,
            }
        )

    matched_gt_ids = {gt_idx + 1 for gt_idx in assigned.values()}
    missed_gt_ids = [idx for idx in range(1, n_gt + 1) if idx not in matched_gt_ids]
    unmatched_prediction_ids = [
        samples[pred_idx]["prediction_id"] for pred_idx in range(n_pred) if pred_idx not in assigned
    ]
    n_matched = len(assigned)
    precision = (n_matched / n_pred) if n_pred else None
    recall = (n_matched / n_gt) if n_gt else None
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if precision is not None and recall is not None and precision + recall > 0.0
        else 0.0
    )
    detection = {
        "n_gt": n_gt,
        "n_predictions": n_pred,
        "n_matched": n_matched,
        "n_missed_gt": n_gt - n_matched,
        "n_unmatched_predictions": n_pred - n_matched,
        "detection_precision": precision,
        "detection_recall": recall,
        "detection_f1": f1,
        "matched_gt_ids": sorted(matched_gt_ids),
        "missed_gt_ids": missed_gt_ids,
        "unmatched_prediction_ids": unmatched_prediction_ids,
        "iou_threshold": iou_threshold,
    }
    return GtMatchResult(prediction_rows=samples, detection=detection)


def build_gt_recognition_samples(
    items: list[dict[str, Any]],
    recognize_fn: Callable[[Any], tuple[str, float]],
    gt_per_page: dict[str, list[GtBox]],
    *,
    budgets: list[int],
    loss_rates: list[float],
    cfg: Any = None,
    harq_rounds: int = 0,
    seed: int = 20260101,
    max_boxes_per_page: int | None = None,
    backbone: str = "",
    code_git_sha: str = "",
) -> list[dict[str, Any]]:
    """Compatibility wrapper for one base-plus-crops trace."""
    return build_gt_recognition_dataset(
        items,
        recognize_fn,
        gt_per_page,
        budgets=budgets,
        loss_rates=loss_rates,
        cfg=cfg,
        harq_rounds=harq_rounds,
        channel_seeds=[seed],
        reconstruction_modes=("base_crops",),
        codecs=("webp",),
        max_boxes_per_page=max_boxes_per_page,
        backbone=backbone,
        code_git_sha=code_git_sha,
    )


def build_gt_recognition_dataset(
    items: list[dict[str, Any]],
    recognize_fn: Callable[[Any], tuple[str, float]],
    gt_per_page: dict[str, list[GtBox]],
    *,
    budgets: list[int],
    loss_rates: list[float],
    cfg: Any = None,
    harq_rounds: int = 0,
    channel_seeds: list[int] | None = None,
    reconstruction_modes: tuple[str, ...] = ("clean", "full_page", "tiled"),
    codecs: tuple[str, ...] = ("webp",),
    channel_model: str = "bernoulli_packet_loss",
    burst_profiles: tuple[str, ...] = (),
    max_boxes_per_page: int | None = None,
    backbone: str = "",
    code_git_sha: str = "",
    run_id: str = "unverified",
    model_revision: str = "unverified",
    confidence_interface: str = "unverified",
    protocol_version: str = CURRENT_PROTOCOL_VERSION,
) -> list[dict[str, Any]]:
    """Recognize the same ground-truth crops under the recorded condition grid.

    Both recognizers use the same boxes and validation/test splits. This evaluates
    recognition scores on supplied crops, not full-page detection."""
    from docsemharq.codecs.image_codec import crop_region, rescale_bbox
    from docsemharq.codecs.roi import RoiConfig
    from docsemharq.calibration.conditions import condition_grid, reconstruct_condition

    samples: list[dict[str, Any]] = []
    trace_seeds = list(channel_seeds or [20260101])
    effective_cfg = cfg or RoiConfig()
    conditions = condition_grid(
        reconstruction_modes=reconstruction_modes,
        codecs=codecs,
        budgets=budgets,
        loss_rates=loss_rates,
        trace_seeds=trace_seeds,
        channel_model=channel_model,
        burst_profiles=burst_profiles,
    )
    for idx, item in enumerate(items):
        image_id = str(item.get("image_id", idx))
        gt_boxes = gt_per_page.get(image_id, [])
        if max_boxes_per_page is not None:
            gt_boxes = gt_boxes[:max_boxes_per_page]
        for condition in conditions:
            row_seed = (
                condition.trace_seed if condition.trace_seed is not None else trace_seeds[0]
            ) + idx * 17
            reconstruction, log = reconstruct_condition(
                item["image"],
                item["regions"],
                mode=condition.mode,
                codec=condition.codec,
                b_max=int(condition.budget_bits or 0),
                loss_rate=float(condition.loss_rate or 0.0),
                seed=row_seed,
                cfg=effective_cfg,
                image_id=image_id,
                harq_rounds=harq_rounds,
                burst_profile=condition.burst_profile,
            )
            scale = float(log.get("transmission_scale", 1.0))
            for gt_index, (gt_box, gt_text) in enumerate(gt_boxes, start=1):
                box = rescale_bbox(gt_box, scale)
                text, confidence = recognize_fn(crop_region(reconstruction, box))
                confidence = float(confidence)
                if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                    raise ValueError(
                        f"recognition confidence must be finite and in [0, 1]: {confidence}"
                    )
                samples.append(
                    {
                        "dataset": str(item.get("dataset", "unknown")),
                        "image_id": image_id,
                        "split": str(item.get("split", "unknown")),
                        "region_id": gt_index,
                        "prediction_id": gt_index,
                        "gt_id": gt_index,
                        "gt_bbox_xyxy": list(gt_box),
                        "crop_bbox_xyxy": list(box),
                        "matched": True,
                        "match_iou": 1.0,
                        "raw_conf": confidence,
                        "correct": int(region_correct_vs_gt(gt_text, text)),
                        "gt_text": gt_text,
                        "recon_text": text,
                        "reconstruction_mode": condition.mode,
                        "codec": str(log.get("codec", condition.codec)),
                        "codec_implementation": str(log.get("codec_implementation", "Pillow")),
                        "b_max": condition.budget_bits,
                        "nominal_budget_bits": condition.budget_bits,
                        "loss_rate": condition.loss_rate,
                        "channel_model": condition.channel_model,
                        "burst_profile": condition.burst_profile,
                        "channel_seed": None if condition.mode == "clean" else row_seed,
                        "trace_seed": condition.trace_seed,
                        "trace_index": condition.trace_index,
                        "actual_initial_bits": int(log.get("initial_bits", 0)),
                        "actual_payload_bits": int(log.get("initial_payload_bits", 0)),
                        "actual_header_bits": int(log.get("initial_header_bits", 0)),
                        "actual_metadata_bits": int(log.get("initial_metadata_bits", 0)),
                        "actual_fec_overhead_bits": int(log.get("initial_fec_overhead_bits", 0)),
                        "actual_retransmit_bits": int(log.get("retransmit_bits", 0)),
                        "actual_feedback_bits": int(log.get("feedback_bits", 0)),
                        "actual_total_bits": int(log.get("total_bits", 0)),
                        "budget_infeasible": bool(log.get("budget_infeasible", False)),
                        "backbone": backbone,
                        "confidence_interface": confidence_interface,
                        "model_revision": model_revision,
                        "protocol_version": protocol_version,
                        "run_id": run_id,
                        "code_git_sha": code_git_sha,
                    }
                )
    return samples


def build_gt_calibration_samples(
    items: list[dict[str, Any]],
    ocr_regions_fn: OcrRegionsFn,
    gt_per_page: dict[str, list[GtBox]],
    *,
    budgets: list[int],
    loss_rates: list[float],
    cfg: Any = None,
    harq_rounds: int = 0,
    seed: int = 20260101,
    code_git_sha: str = "",
) -> list[dict[str, Any]]:
    """Compatibility wrapper returning only Scope A prediction rows.

    Use :func:`build_gt_calibration_dataset` to also return Scope B detection rows.
    """
    samples, _detection = build_gt_calibration_dataset(
        items,
        ocr_regions_fn,
        gt_per_page,
        budgets=budgets,
        loss_rates=loss_rates,
        cfg=cfg,
        harq_rounds=harq_rounds,
        channel_seeds=[seed],
        code_git_sha=code_git_sha,
    )
    return samples


def build_gt_calibration_dataset(
    items: list[dict[str, Any]],
    ocr_regions_fn: OcrRegionsFn,
    gt_per_page: dict[str, list[GtBox]],
    *,
    budgets: list[int],
    loss_rates: list[float],
    cfg: Any = None,
    harq_rounds: int = 0,
    channel_seeds: list[int] | None = None,
    reconstruction_modes: tuple[str, ...] = ("base_crops",),
    codecs: tuple[str, ...] = ("webp",),
    channel_model: str = "bernoulli_packet_loss",
    burst_profiles: tuple[str, ...] = (),
    code_git_sha: str = "",
    run_id: str = "unverified",
    model_revision: str = "unverified",
    confidence_interface: str = "paddle_recognition_score",
    protocol_version: str = CURRENT_PROTOCOL_VERSION,
    matching_iou_thresholds: tuple[float, ...] = (0.5,),
    item_index_offset: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Scope A prediction rows and Scope B page-condition detection rows.

    ``items``: [{"image": PIL, "regions": [Region] (transmission units), "image_id"}].
    ``gt_per_page``: image_id -> [(bbox_original, gt_text)]. Every row records page,
    canonical split, condition, trace, matching identity, bit accounting, model
    revision, run ID, and code SHA.
    """
    samples: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    trace_seeds = list(channel_seeds or [20260101])
    if not trace_seeds:
        raise ValueError("channel_seeds must contain at least one seed")
    if not matching_iou_thresholds:
        raise ValueError("matching_iou_thresholds must not be empty")
    if len(set(matching_iou_thresholds)) != len(matching_iou_thresholds):
        raise ValueError("matching_iou_thresholds must be unique")
    if any(not 0.0 <= threshold <= 1.0 for threshold in matching_iou_thresholds):
        raise ValueError("matching_iou_thresholds must be in [0, 1]")
    if item_index_offset < 0:
        raise ValueError("item_index_offset must be nonnegative")
    from docsemharq.calibration.conditions import condition_grid, reconstruct_condition
    from docsemharq.codecs.roi import RoiConfig

    effective_cfg = cfg or RoiConfig()
    conditions = condition_grid(
        reconstruction_modes=reconstruction_modes,
        codecs=codecs,
        budgets=budgets,
        loss_rates=loss_rates,
        trace_seeds=trace_seeds,
        channel_model=channel_model,
        burst_profiles=burst_profiles,
    )

    for idx, item in enumerate(items):
        item_index = item_index_offset + idx
        image_id = str(item.get("image_id", idx))
        split = str(item.get("split", "unknown"))
        gt_boxes = gt_per_page.get(image_id, [])
        for condition in conditions:
            row_seed = (
                condition.trace_seed if condition.trace_seed is not None else trace_seeds[0]
            ) + item_index * 17
            recon, log = reconstruct_condition(
                item["image"],
                item["regions"],
                mode=condition.mode,
                codec=condition.codec,
                b_max=int(condition.budget_bits or 0),
                loss_rate=float(condition.loss_rate or 0.0),
                cfg=effective_cfg,
                harq_rounds=harq_rounds,
                seed=row_seed,
                image_id=image_id,
                burst_profile=condition.burst_profile,
            )
            scale = float(log.get("transmission_scale", 1.0))
            recon_regions = ocr_regions_fn(recon)
            codec = str(log.get("codec", condition.codec))
            provenance = {
                "dataset": str(item.get("dataset", "unknown")),
                "image_id": image_id,
                "split": split,
                "reconstruction_mode": condition.mode,
                "codec": codec,
                "codec_implementation": str(log.get("codec_implementation", "Pillow")),
                "b_max": condition.budget_bits,
                "nominal_budget_bits": condition.budget_bits,
                "loss_rate": condition.loss_rate,
                "channel_model": condition.channel_model,
                "burst_profile": condition.burst_profile,
                "channel_seed": None if condition.mode == "clean" else row_seed,
                "trace_seed": condition.trace_seed,
                "trace_index": condition.trace_index,
                "actual_initial_bits": int(log.get("initial_bits", 0)),
                "actual_payload_bits": int(log.get("initial_payload_bits", 0)),
                "actual_header_bits": int(log.get("initial_header_bits", 0)),
                "actual_metadata_bits": int(log.get("initial_metadata_bits", 0)),
                "actual_fec_overhead_bits": int(log.get("initial_fec_overhead_bits", 0)),
                "actual_retransmit_bits": int(log.get("retransmit_bits", 0)),
                "actual_feedback_bits": int(log.get("feedback_bits", 0)),
                "actual_total_bits": int(log.get("total_bits", 0)),
                "budget_infeasible": bool(log.get("budget_infeasible", False)),
                "model_revision": model_revision,
                "confidence_interface": confidence_interface,
                "code_git_sha": code_git_sha,
                "protocol_version": protocol_version,
                "run_id": run_id,
            }
            for threshold in matching_iou_thresholds:
                result = match_recon_to_gt_detailed(
                    gt_boxes,
                    recon_regions,
                    scale=scale,
                    iou_threshold=float(threshold),
                )
                threshold_provenance = {
                    **provenance,
                    "matching_iou_threshold": float(threshold),
                }
                for sample in result.prediction_rows:
                    sample.update(threshold_provenance)
                    samples.append(sample)
                detection = dict(result.detection)
                detection.update(threshold_provenance)
                detection_rows.append(detection)
    return samples, detection_rows
