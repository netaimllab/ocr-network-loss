from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from docsemharq.core import ChannelState, Packet, Region
from docsemharq.transport.accounting import ack_bits, packet_bit_breakdown
from docsemharq.transport.packetize import packetize_region_payload


@dataclass(frozen=True)
class RoiConfig:
    base_fraction: float = 0.45
    base_long_side: int = 512
    feedback_reserve_bits: int = 1024
    min_criticality: float = 0.10
    packet_payload_bytes: int = 1024
    fec_rate: float = 0.6667
    base_quality_index: int = 20
    region_quality_index: int = 70
    encode_time_ms: float = 0.0
    decode_time_ms: float = 0.0
    task_inference_time_ms: float = 0.0
    # Image-codec settings; used only when an image is supplied.
    transmission_long_side: int = 1024
    crop_padding_px: int = 8
    base_codec: str = "webp"
    region_codec: str = "webp"
    base_quality_ladder: tuple[int, ...] = (20, 15, 10, 5)
    base_resolution_ladder: tuple[float, ...] = (
        1.0,
        0.75,
        0.50,
        0.35,
        0.25,
        0.18,
        0.12,
        0.08,
        0.05,
        0.03,
    )
    region_quality_ladder: tuple[int, ...] = field(
        default_factory=lambda: (70, 50, 30, 20, 10)
    )
    # If criticality_aware is False, process regions by ID and skip the
    # minimum-criticality filter.
    criticality_aware: bool = True


def _payload_for_bits(bits: int) -> bytes:
    return b"0" * max(0, bits // 8)


def _total_bits(packets: list[Packet]) -> int:
    return sum(p.total_bits for p in packets)


def _tx_time_ms(packets: list[Packet], channel_state: ChannelState) -> float:
    bits = sum(p.total_bits for p in packets)
    return (bits / channel_state.throughput_bps) * 1000.0


# ----------------------------------------------------------------------------
# Use a deterministic byte-count model when no image is supplied.
# ----------------------------------------------------------------------------
def _fit_payload_to_transmitted_budget(
    *,
    image_id: str,
    region: Region,
    target_payload_bits: int,
    max_transmitted_bits: int,
    packet_payload_bytes: int,
    group: str,
    codec: str,
    quality_index: int,
    fec_rate: float,
    first_packet_id: int,
) -> list[Packet]:
    """Packetize the largest dummy payload whose post-FEC size fits the budget."""
    if max_transmitted_bits < 0:
        return []
    low, high = 0, max(0, target_payload_bits)
    best: list[Packet] = []
    while low <= high:
        mid = ((low + high) // 16) * 8
        candidate = packetize_region_payload(
            image_id=image_id,
            region=region,
            payload=_payload_for_bits(mid),
            packet_payload_bytes=packet_payload_bytes,
            group=group,
            codec=codec,
            quality_index=quality_index,
            fec_rate=fec_rate,
            first_packet_id=first_packet_id,
        )
        if _total_bits(candidate) <= max_transmitted_bits:
            best = candidate
            low = mid + 8
        else:
            high = mid - 8
    return best


def _region_payload_bits(region: Region, quality_index: int) -> int:
    # Deterministic proxy used only when no image is supplied.
    quality_scale = max(0.1, quality_index / 100.0)
    return max(128, round(region.area * quality_scale))


# ----------------------------------------------------------------------------
# Real path (image supplied): actual WebP/JPEG/JPEG2000 encoding of crops.
# ----------------------------------------------------------------------------
def _encode_packets(
    image_id: str,
    region: Region,
    crop: Any,
    codec: str,
    quality: int,
    fec_rate: float,
    packet_payload_bytes: int,
    group: str,
    first_packet_id: int,
) -> list[Packet]:
    from docsemharq.codecs.image_codec import encode_image

    payload = encode_image(crop, codec=codec, quality=quality)
    return packetize_region_payload(
        image_id=image_id,
        region=region,
        payload=payload,
        packet_payload_bytes=packet_payload_bytes,
        group=group,
        codec=codec,
        quality_index=int(quality),
        fec_rate=fec_rate,
        first_packet_id=first_packet_id,
    )


def _fit_real_to_budget(
    image_id: str,
    region: Region,
    crop: Any,
    codec: str,
    quality_ladder: tuple[int, ...],
    fec_rate: float,
    packet_payload_bytes: int,
    group: str,
    max_transmitted_bits: int,
    first_packet_id: int,
) -> list[Packet]:
    """Return packets at the highest ladder quality whose size fits the budget."""
    for quality in sorted(quality_ladder, reverse=True):
        packets = _encode_packets(
            image_id, region, crop, codec, quality, fec_rate, packet_payload_bytes, group, first_packet_id
        )
        if _total_bits(packets) <= max_transmitted_bits:
            return packets
    return []


def _fit_real_base_to_budget(
    image_id: str,
    base_region: Region,
    base_img: Any,
    cfg: RoiConfig,
    max_transmitted_bits: int,
) -> tuple[list[Packet], Any, float]:
    """Fit the mandatory base with a frozen resolution-then-quality ladder."""
    from docsemharq.codecs.image_codec import resize_to_long_side

    longest = max(base_img.size)
    last_image = base_img
    last_scale = 1.0
    for resolution_scale in cfg.base_resolution_ladder:
        scaled, applied_scale = resize_to_long_side(
            base_img,
            max(1, round(longest * min(1.0, resolution_scale))),
        )
        packets = _fit_real_to_budget(
            image_id,
            base_region,
            scaled,
            cfg.base_codec,
            cfg.base_quality_ladder,
            cfg.fec_rate,
            cfg.packet_payload_bytes,
            "base_page",
            max_transmitted_bits,
            0,
        )
        if packets:
            return packets, scaled, float(applied_scale)
        last_image = scaled
        last_scale = float(applied_scale)
    return [], last_image, last_scale


def enforce_latency_budget(
    packets: list[Packet],
    t_max_ms: float,
    channel_state: ChannelState,
    cfg: RoiConfig,
) -> tuple[list[Packet], bool]:
    base_packets = [p for p in packets if p.group == "base_page"]
    enhancement = [p for p in packets if p.group != "base_page"]
    infeasible = False
    while (
        _tx_time_ms(base_packets + enhancement, channel_state)
        + cfg.encode_time_ms
        + cfg.decode_time_ms
        + cfg.task_inference_time_ms
        > t_max_ms
        and enhancement
    ):
        min_criticality = min(p.criticality for p in enhancement)
        for idx in range(len(enhancement) - 1, -1, -1):
            if enhancement[idx].criticality == min_criticality:
                enhancement.pop(idx)
                break
    if (
        _tx_time_ms(base_packets, channel_state)
        + cfg.encode_time_ms
        + cfg.decode_time_ms
        + cfg.task_inference_time_ms
        > t_max_ms
    ):
        infeasible = True
    return base_packets + enhancement, infeasible


def _finalize(
    packets: list[Packet],
    b_max: int,
    t_max_ms: float,
    channel_state: ChannelState,
    cfg: RoiConfig,
    budget_infeasible: bool,
) -> tuple[list[Packet], dict]:
    packets, latency_infeasible = enforce_latency_budget(packets, t_max_ms, channel_state, cfg)
    bits = packet_bit_breakdown(packets)
    total_bits = bits["total_bits"]
    log = {
        "payload_bits": bits["payload_bits"],
        "header_bits": bits["header_bits"],
        "metadata_bits": bits["metadata_bits"],
        "fec_overhead_bits": bits["fec_overhead_bits"],
        "total_information_bits": bits["information_bits"],
        "total_bits": total_bits,
        "b_max": b_max,
        "budget_infeasible": budget_infeasible or total_bits > b_max,
        "latency_infeasible": latency_infeasible,
        "num_packets": len(packets),
        "encoder": "unknown",  # overridden by the calling allocator
    }
    return packets, log


def _allocate_proxy(
    regions: list[Region],
    image_id: str,
    b_max: int,
    t_max_ms: float,
    channel_state: ChannelState,
    cfg: RoiConfig,
) -> tuple[list[Packet], dict]:
    base_budget_bits = int(cfg.base_fraction * b_max)
    base_region = Region(image_id, 0, (0, 0, 1, 1), "base", None, 1.0, criticality=1.0)
    packets = _fit_payload_to_transmitted_budget(
        image_id=image_id,
        region=base_region,
        target_payload_bits=base_budget_bits,
        max_transmitted_bits=base_budget_bits,
        packet_payload_bytes=cfg.packet_payload_bytes,
        group="base_page",
        codec="webp",
        quality_index=cfg.base_quality_index,
        fec_rate=cfg.fec_rate,
        first_packet_id=0,
    )
    budget_infeasible = not packets
    if budget_infeasible:
        packets = packetize_region_payload(
            image_id=image_id,
            region=base_region,
            payload=b"",
            packet_payload_bytes=cfg.packet_payload_bytes,
            group="base_page",
            codec="webp",
            quality_index=cfg.base_quality_index,
            fec_rate=cfg.fec_rate,
            first_packet_id=0,
        )
    reserved = _total_bits(packets) + ack_bits(0) + cfg.feedback_reserve_bits
    remaining = max(0, b_max - reserved)
    next_packet_id = len(packets)
    for region in sorted(regions, key=lambda r: (-r.criticality, r.region_id)):
        if region.criticality < cfg.min_criticality:
            break
        payload_bits = _region_payload_bits(region, cfg.region_quality_index)
        candidate = _fit_payload_to_transmitted_budget(
            image_id=image_id,
            region=region,
            target_payload_bits=payload_bits,
            max_transmitted_bits=remaining,
            packet_payload_bytes=cfg.packet_payload_bytes,
            group="region_high" if region.criticality >= 0.7 else "region_mid",
            codec="webp",
            quality_index=cfg.region_quality_index,
            fec_rate=cfg.fec_rate,
            first_packet_id=next_packet_id,
        )
        cost = _total_bits(candidate)
        if not candidate or sum(p.payload_bits for p in candidate) == 0:
            continue
        if cost > remaining:
            continue
        packets.extend(candidate)
        next_packet_id += len(candidate)
        remaining -= cost
    packets, log = _finalize(packets, b_max, t_max_ms, channel_state, cfg, budget_infeasible)
    log["encoder"] = "proxy"
    return packets, log


def _allocate_real(
    regions: list[Region],
    image: Any,
    image_id: str,
    b_max: int,
    t_max_ms: float,
    channel_state: ChannelState,
    cfg: RoiConfig,
) -> tuple[list[Packet], dict]:
    from docsemharq.codecs.image_codec import crop_region_bounds, rescale_bbox, resize_to_long_side

    img_t, scale = resize_to_long_side(image, cfg.transmission_long_side)
    base_region = Region(image_id, 0, (0, 0, 1, 1), "base", None, 1.0, criticality=1.0)
    base_img, _ = resize_to_long_side(img_t, cfg.base_long_side)
    base_budget_bits = int(cfg.base_fraction * b_max)
    packets, base_img, base_resolution_scale = _fit_real_base_to_budget(
        image_id,
        base_region,
        base_img,
        cfg,
        base_budget_bits,
    )
    budget_infeasible = not packets
    if budget_infeasible:
        # Base layer is always sent; force the lowest ladder quality.
        packets = _encode_packets(
            image_id, base_region, base_img, cfg.base_codec, min(cfg.base_quality_ladder),
            cfg.fec_rate, cfg.packet_payload_bytes, "base_page", 0,
        )
    reserved = _total_bits(packets) + ack_bits(0) + cfg.feedback_reserve_bits
    remaining = max(0, b_max - reserved)
    next_packet_id = len(packets)
    region_bbox: dict[int, list[int]] = {}
    region_group: dict[int, str] = {}
    if cfg.criticality_aware:
        ordered = sorted(regions, key=lambda r: (-r.criticality, r.region_id))
    else:
        # Uniform baseline: document/region-id order, criticality ignored.
        ordered = sorted(regions, key=lambda r: r.region_id)
    for region in ordered:
        if cfg.criticality_aware and region.criticality < cfg.min_criticality:
            break
        bbox_t = rescale_bbox(region.bbox_xyxy, scale)
        # Encode and place the same padded rectangle without changing its aspect ratio.
        crop_bbox = crop_region_bounds(img_t, bbox_t, pad=cfg.crop_padding_px)
        crop = img_t.crop(crop_bbox)
        group = "region_high" if region.criticality >= 0.7 else "region_mid"
        candidate = _fit_real_to_budget(
            image_id, region, crop, cfg.region_codec, cfg.region_quality_ladder,
            cfg.fec_rate, cfg.packet_payload_bytes, group, remaining, next_packet_id,
        )
        if not candidate:
            continue
        cost = _total_bits(candidate)
        if cost > remaining:
            continue
        packets.extend(candidate)
        next_packet_id += len(candidate)
        remaining -= cost
        region_bbox[region.region_id] = list(crop_bbox)
        region_group[region.region_id] = group

    packets, log = _finalize(packets, b_max, t_max_ms, channel_state, cfg, budget_infeasible)
    log["encoder"] = "real"
    log["transmission_scale"] = scale
    log["base_resolution_scale"] = base_resolution_scale

    # Record reconstruction metadata for packets remaining after the latency limit.
    final_counts: dict[int, int] = {}
    for p in packets:
        rid = p.region_ids[0] if p.region_ids else 0
        final_counts[rid] = final_counts.get(rid, 0) + 1
    regions_meta = {
        str(rid): {
            "bbox_xyxy": region_bbox[rid],
            "codec": cfg.region_codec,
            "num_packets": count,
            "group": region_group.get(rid, "region_high"),
        }
        for rid, count in final_counts.items()
        if rid != 0 and rid in region_bbox
    }
    log["transmit_meta"] = {
        "transmission_size": list(img_t.size),
        "base_size": list(base_img.size),
        "base_codec": cfg.base_codec,
        "base_num_packets": final_counts.get(0, 0),
        "regions": regions_meta,
    }
    return packets, log


def initial_allocation(
    regions: list[Region],
    image_id: str,
    b_max: int,
    t_max_ms: float,
    channel_state: ChannelState,
    cfg: RoiConfig = RoiConfig(),
    image: Any | None = None,
) -> tuple[list[Packet], dict]:
    """Allocate base-image and region packets within bit and latency budgets.

    When image is supplied, encode actual image content. Otherwise use the
    deterministic byte-count model."""
    if image is not None:
        return _allocate_real(regions, image, image_id, b_max, t_max_ms, channel_state, cfg)
    return _allocate_proxy(regions, image_id, b_max, t_max_ms, channel_state, cfg)
