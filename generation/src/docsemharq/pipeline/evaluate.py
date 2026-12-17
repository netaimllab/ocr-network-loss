"""Reconstruct base-plus-crops images without retransmission."""

from __future__ import annotations
import os
import tempfile
from typing import Any, Callable
from docsemharq.codecs.decode import reconstruct_page
from docsemharq.codecs.roi import RoiConfig, initial_allocation
from docsemharq.core import ChannelState, Region
from docsemharq.transport.channel import simulate_channel

OcrLinesFn = Callable[[Any], list[str]]
OcrRegionsFn = Callable[[Any], list[dict[str, Any]]]


def make_paddle_ocr_regions_fn(ocr_engine) -> Callable[[Any], list[dict[str, Any]]]:
    """Build a per-region OCR function: PIL image -> list of {bbox_xyxy, text, score}.

    Used by calibration to read the reconstruction's per-region OCR confidence.
    """
    from docsemharq.ocr.paddle_ocr import regions_from_ocr, run_ocr

    def ocr_regions(pil_image: Any) -> list[dict[str, Any]]:
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            pil_image.save(path)
            inner = run_ocr(ocr_engine, path)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        return regions_from_ocr(inner)

    return ocr_regions


def make_paddle_recognize_fn(recognition_engine) -> Callable[[Any], tuple[str, float]]:
    """Build a recognition-only Paddle function for oracle GT text crops."""
    from docsemharq.ocr.paddle_ocr import run_text_recognition

    def recognize(crop: Any) -> tuple[str, float]:
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            crop.save(path)
            result = run_text_recognition(recognition_engine, path)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        return result

    return recognize


def transmit_and_reconstruct(
    image: Any,
    regions: list[Region],
    *,
    b_max: int,
    loss_rate: float,
    fec_rate: float = 0.6667,
    seed: int = 20260101,
    t_max_ms: float = 1000000000.0,
    throughput_bps: float = 2000000.0,
    burst_state: str | None = None,
    snr_db: float | None = None,
    cfg: RoiConfig | None = None,
    image_id: str = "page",
    harq_rounds: int = 0,
    harq_budget_bits: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Reconstruct one page without retransmission."""
    if harq_rounds != 0:
        raise ValueError("This distribution supports zero retransmission rounds only")
    cfg = cfg or RoiConfig(fec_rate=fec_rate)
    channel = ChannelState(
        loss_rate=loss_rate,
        throughput_bps=throughput_bps,
        burst_state=burst_state,
        snr_db=snr_db,
    )
    packets, alloc_log = initial_allocation(
        regions,
        image_id=image_id,
        b_max=b_max,
        t_max_ms=t_max_ms,
        channel_state=channel,
        cfg=cfg,
        image=image,
    )
    received, channel_log = simulate_channel(packets, channel, seed=seed)
    received_ids = {p.packet_id for p in received}
    retransmit_bits = feedback_bits = harq_rounds_used = 0
    by_id = {p.packet_id: p for p in packets}
    recon, recon_log = reconstruct_page(
        [by_id[pid] for pid in received_ids], alloc_log["transmit_meta"]
    )
    log = {
        "b_max": b_max,
        "loss_rate": loss_rate,
        "fec_rate": fec_rate,
        "initial_bits": alloc_log["total_bits"],
        "initial_payload_bits": alloc_log.get("payload_bits", 0),
        "initial_header_bits": alloc_log.get("header_bits", 0),
        "initial_metadata_bits": alloc_log.get("metadata_bits", 0),
        "initial_fec_overhead_bits": alloc_log.get("fec_overhead_bits", 0),
        "retransmit_bits": retransmit_bits,
        "feedback_bits": feedback_bits,
        "total_bits": alloc_log["total_bits"] + retransmit_bits + feedback_bits,
        "num_packets": alloc_log["num_packets"],
        "num_lost": channel_log["num_lost"],
        "harq_rounds": harq_rounds,
        "harq_rounds_used": harq_rounds_used,
        "base_recovered": recon_log["base_recovered"],
        "regions_recovered": recon_log["regions_recovered"],
        "regions_lost": recon_log["regions_lost"],
        "recovered_ids": recon_log["recovered_ids"],
        "lost_ids": recon_log["lost_ids"],
        "encoder": alloc_log.get("encoder"),
        "transmission_scale": alloc_log.get("transmission_scale", 1.0),
    }
    return (recon, log)


REGION_POLICIES = (
    "none",
    "whole_page",
    "random",
    "criticality",
    "criticality_costnorm",
)
