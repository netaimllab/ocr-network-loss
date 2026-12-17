"""PaddleOCR adapters and result parsers.

Engine creation and inference require PaddleOCR. Parsing functions operate on
ordinary dictionaries and can be tested without PaddlePaddle.

The evaluated PaddleOCR 3.x result format exposes rec_texts, rec_scores,
rec_polys and rec_boxes. Results can be nested under the 'res' key.
The CPU adapter disables oneDNN to avoid the PIR/oneDNN error observed in the
evaluated environment."""

from __future__ import annotations

import math
from typing import Any

from docsemharq.regions.merge import iou
from docsemharq.tasks.ocr_metrics import normalize_text


def poly_to_bbox(poly: list[list[float]]) -> tuple[int, int, int, int]:
    """Axis-aligned [x1, y1, x2, y2] enclosing a 4-point (or N-point) polygon."""
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return (int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys))))


def ocr_inner_dict(result_json: dict[str, Any]) -> dict[str, Any]:
    """PaddleOCR wraps the payload under 'res' in some versions; normalize that."""
    return result_json.get("res", result_json)


def regions_from_ocr(inner: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a PaddleOCR result dict into region dicts (bbox/text/score).

    Prefers axis-aligned ``rec_boxes`` when present; otherwise derives the bbox
    from ``rec_polys`` / ``dt_polys``.
    """
    texts = list(inner.get("rec_texts") or [])
    scores = list(inner.get("rec_scores") or [])
    boxes = list(inner.get("rec_boxes") or [])
    polys = list(inner.get("rec_polys") or inner.get("dt_polys") or [])
    if len(scores) != len(texts):
        raise ValueError(
            "PaddleOCR output has different rec_texts and rec_scores lengths: "
            f"{len(texts)} != {len(scores)}"
        )
    regions: list[dict[str, Any]] = []
    for i, text in enumerate(texts):
        if i < len(boxes) and boxes[i] is not None and len(boxes[i]) == 4:
            bx = [int(round(float(v))) for v in boxes[i]]
            bbox = (bx[0], bx[1], bx[2], bx[3])
        elif i < len(polys) and polys[i] is not None:
            bbox = poly_to_bbox(polys[i])
        else:
            raise ValueError(f"PaddleOCR text index {i} has no recognition box or polygon")
        score = float(scores[i])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"PaddleOCR recognition score must be finite and in [0, 1]: {score}")
        regions.append(
            {
                "bbox_xyxy": [bbox[0], bbox[1], bbox[2], bbox[3]],
                "text": str(text),
                "score": score,
                "region_type": "text_line",
                "task_tags": ["ocr"],
            }
        )
    return regions


def tag_sroie_regions(
    regions: list[dict[str, Any]],
    gt_fields: dict[str, Any] | None,
    min_ratio: float = 80.0,
) -> None:
    """Tag the best-matching region for each SROIE key field (in place).

    Matches normalized field VALUE against region text via rapidfuzz
    partial_ratio; the best region above ``min_ratio`` gets the field type.
    """
    if not gt_fields:
        return
    try:
        from rapidfuzz import fuzz

        def ratio(a: str, b: str) -> float:
            return float(fuzz.partial_ratio(a, b))
    except Exception:  # pragma: no cover - rapidfuzz is a core dep, fallback only
        def ratio(a: str, b: str) -> float:
            return 100.0 if a and a in b else 0.0

    for field in ("total", "date", "company", "address"):
        value = gt_fields.get(field)
        if not value:
            continue
        target = normalize_text(str(value), lowercase=True)
        best, best_score = None, 0.0
        for r in regions:
            score = ratio(target, normalize_text(r["text"], lowercase=True))
            if score > best_score:
                best_score, best = score, r
        if best is not None and best_score >= min_ratio:
            best["region_type"] = field
            tag = f"kie_{field}"
            if tag not in best["task_tags"]:
                best["task_tags"].append(tag)


def tag_funsd_regions(
    regions: list[dict[str, Any]],
    entities: list[dict[str, Any]] | None,
    min_iou: float = 0.3,
) -> None:
    """Tag regions by the best-overlapping FUNSD entity label (in place).

    question/answer entities -> region_type 'key_field'; all matched regions
    get a 'funsd_<label>' task tag.
    """
    if not entities:
        return
    for r in regions:
        best_iou, best_ent = 0.0, None
        rb = tuple(r["bbox_xyxy"])
        for e in entities:
            eb = e.get("bbox_xyxy")
            if not eb or len(eb) != 4:
                continue
            ov = iou(rb, tuple(eb))
            if ov > best_iou:
                best_iou, best_ent = ov, e
        if best_ent is not None and best_iou >= min_iou:
            label = str(best_ent.get("label", "other"))
            tag = f"funsd_{label}"
            if tag not in r["task_tags"]:
                r["task_tags"].append(tag)
            if label in ("question", "answer"):
                r["region_type"] = "key_field"


def regions_to_lines(regions: list[dict[str, Any]], y_tol_factor: float = 0.6) -> list[str]:
    """Group OCR boxes into text lines using their vertical centers.

    Use y_tol_factor times the median box height as the row tolerance.
    Sort each row from left to right and join its text."""
    items = [
        (r["bbox_xyxy"], str(r.get("text") or r.get("ocr_text") or ""))
        for r in regions
        if (r.get("text") or r.get("ocr_text"))
    ]
    if not items:
        return []
    items.sort(key=lambda it: (it[0][1] + it[0][3]) / 2.0)
    heights = sorted((b[3] - b[1]) for b, _ in items)
    median_h = heights[len(heights) // 2] or 10
    tol = max(6.0, y_tol_factor * median_h)

    rows: list[list[tuple[list[int], str]]] = []
    current: list[tuple[list[int], str]] = [items[0]]
    current_y = (items[0][0][1] + items[0][0][3]) / 2.0
    for bbox, text in items[1:]:
        y_center = (bbox[1] + bbox[3]) / 2.0
        if abs(y_center - current_y) <= tol:
            current.append((bbox, text))
            current_y = sum((b[1] + b[3]) / 2.0 for b, _ in current) / len(current)
        else:
            rows.append(current)
            current = [(bbox, text)]
            current_y = y_center
    rows.append(current)

    lines: list[str] = []
    for row in rows:
        row.sort(key=lambda it: it[0][0])  # left-to-right
        lines.append(" ".join(t for _, t in row).strip())
    return lines


def build_engine(
    lang: str = "en",
    device: str = "cpu",
    enable_mkldnn: bool = False,
    *,
    text_detection_model_dir: str | None = None,
    text_recognition_model_dir: str | None = None,
):
    """Create a PaddleOCR engine, importing Paddle only when needed.

    On CPU, disable oneDNN through the environment flag and constructor setting
    to avoid the PIR/oneDNN error observed in the evaluated environment."""
    import os

    if not enable_mkldnn:
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
    from paddleocr import PaddleOCR

    model_paths = {
        "text_detection_model_dir": text_detection_model_dir,
        "text_recognition_model_dir": text_recognition_model_dir,
    }
    if (text_detection_model_dir is None) != (text_recognition_model_dir is None):
        raise ValueError("explicit PaddleOCR runs require both detection and recognition model dirs")
    return PaddleOCR(
        lang=lang,
        device=device,
        enable_mkldnn=enable_mkldnn,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        **{name: value for name, value in model_paths.items() if value is not None},
    )


def build_recognition_engine(
    *,
    model_dir: str,
    device: str = "cpu",
    enable_mkldnn: bool = False,
):
    """Construct PaddleOCR's recognition-only module for oracle text crops."""
    import os

    if not model_dir:
        raise ValueError("an explicit recognition model directory is required")
    if not enable_mkldnn:
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
    from paddleocr import TextRecognition

    return TextRecognition(
        model_dir=model_dir,
        device=device,
        enable_mkldnn=enable_mkldnn,
    )


def run_ocr(engine, image_path: str) -> dict[str, Any]:
    """Run inference on one image; return the normalized inner result dict."""
    results = engine.predict(image_path)
    if not results:
        return {}
    first = results[0]
    payload = first.json if hasattr(first, "json") else dict(first)
    return ocr_inner_dict(payload)


def parse_text_recognition_result(result_json: dict[str, Any]) -> tuple[str, float]:
    """Parse one PaddleOCR TextRecognition result into text and `rec_score`."""
    inner = ocr_inner_dict(result_json)
    if "rec_text" not in inner or "rec_score" not in inner:
        raise ValueError("Paddle TextRecognition output lacks rec_text or rec_score")
    score = float(inner["rec_score"])
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"Paddle recognition score must be finite and in [0, 1]: {score}")
    return str(inner["rec_text"]).strip(), score


def run_text_recognition(engine, image_path: str) -> tuple[str, float]:
    """Run the recognition-only module on one oracle crop."""
    results = engine.predict(input=image_path, batch_size=1)
    if not results:
        return "", 0.0
    first = results[0]
    payload = first.json if hasattr(first, "json") else dict(first)
    return parse_text_recognition_result(payload)
