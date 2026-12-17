"""Reconstruct full-page or tiled images without retransmission."""

from __future__ import annotations
from typing import Any, Callable
from docsemharq.codecs.image_codec import encode_image, resize_to_long_side
from docsemharq.codecs.roi import RoiConfig
from docsemharq.core import ChannelState, Region
from docsemharq.transport.accounting import packet_bit_breakdown
from docsemharq.transport.channel import simulate_channel
from docsemharq.transport.packetize import packetize_region_payload

OcrLinesFn = Callable[[Any], list[str]]
_GRAY = (127, 127, 127)


def _fit_fullpage(
    image_t: Any,
    image_id: str,
    codec: str,
    b_max: int,
    cfg: RoiConfig,
    quality_ladder: tuple[int, ...],
    res_ladder: tuple[float, ...] = (1.0, 0.75, 0.5, 0.35, 0.25, 0.18, 0.12),
):
    """Fit the whole page within b_max by reducing resolution and quality.

    A page's lowest-quality WebP/JPEG may remain above a tight budget, so the
    frozen condition reduces both quality and resolution. Returns packets, quality,
    total bits, resolution scale, and encoded size.
    """
    page_region = Region(image_id, 0, (0, 0, 1, 1), "page", None, 1.0, criticality=1.0)
    w, h = image_t.size
    chosen = None
    for res_scale in res_ladder:
        im = (
            image_t
            if res_scale >= 1.0
            else image_t.resize(
                (max(1, int(w * res_scale)), max(1, int(h * res_scale)))
            )
        )
        for q in sorted(quality_ladder, reverse=True):
            payload = encode_image(im, codec=codec, quality=q)
            pkts = packetize_region_payload(
                image_id=image_id,
                region=page_region,
                payload=payload,
                packet_payload_bytes=cfg.packet_payload_bytes,
                group="base_page",
                codec=codec,
                quality_index=int(q),
                fec_rate=cfg.fec_rate,
                first_packet_id=0,
            )
            total = sum((p.total_bits for p in pkts))
            cand = (pkts, q, total, res_scale, im.size)
            if total <= b_max:
                return cand
            chosen = cand
    return chosen if chosen is not None else ([], 0, 0, 1.0, (w, h))


def fullpage_reconstruct(
    image: Any,
    *,
    codec: str,
    b_max: int,
    loss_rate: float,
    seed: int = 20260101,
    cfg: RoiConfig | None = None,
    harq_rounds: int = 0,
    throughput_bps: float = 2000000.0,
    burst_state: str | None = None,
    image_id: str = "page",
    quality_ladder: tuple[int, ...] = (90, 70, 50, 30, 20, 10, 5),
) -> tuple[Any, dict[str, Any]]:
    """Reconstruct one page without retransmission."""
    if harq_rounds != 0:
        raise ValueError("This distribution supports zero retransmission rounds only")
    from PIL import Image

    cfg = cfg or RoiConfig(fec_rate=0.6667)
    channel = ChannelState(
        loss_rate=loss_rate, throughput_bps=throughput_bps, burst_state=burst_state
    )
    img_t, _scale = resize_to_long_side(image, cfg.transmission_long_side)
    packets, quality, init_bits, res_scale, _enc = _fit_fullpage(
        img_t, image_id, codec, b_max, cfg, quality_ladder
    )
    received, channel_log = simulate_channel(packets, channel, seed=seed)
    received_ids = {p.packet_id for p in received}
    retransmit_bits = rounds_used = 0
    page_decoded = bool(packets) and all((p.packet_id in received_ids for p in packets))
    if page_decoded:
        import io

        blob = b"".join((p.payload for p in sorted(packets, key=lambda p: p.packet_id)))
        try:
            recon = Image.open(io.BytesIO(blob)).convert("RGB")
            if recon.size != img_t.size:
                recon = recon.resize(img_t.size, Image.Resampling.BILINEAR)
        except Exception:
            recon = Image.new("RGB", img_t.size, _GRAY)
            page_decoded = False
    else:
        recon = Image.new("RGB", img_t.size, _GRAY)
    bits = packet_bit_breakdown(packets)
    info = {
        "codec": codec,
        "codec_implementation": "Pillow",
        "quality": quality,
        "res_scale": res_scale,
        "initial_bits": init_bits,
        "initial_payload_bits": bits["payload_bits"],
        "initial_header_bits": bits["header_bits"],
        "initial_metadata_bits": bits["metadata_bits"],
        "initial_fec_overhead_bits": bits["fec_overhead_bits"],
        "retransmit_bits": retransmit_bits,
        "total_bits": init_bits + retransmit_bits,
        "harq_rounds_used": rounds_used,
        "page_decoded": page_decoded,
        "num_lost": channel_log["num_lost"],
        "burst_profile": burst_state,
        "transmission_scale": _scale,
        "budget_infeasible": init_bits > b_max,
    }
    return (recon, info)


def _fit_tile_packets(
    image_t: Any,
    *,
    image_id: str,
    region: Region,
    codec: str,
    budget_bits: int,
    cfg: RoiConfig,
    quality_ladder: tuple[int, ...],
    first_packet_id: int,
    res_ladder: tuple[float, ...] = (1.0, 0.75, 0.5, 0.35, 0.25, 0.18, 0.12),
) -> tuple[list[Any], int, float]:
    """Fit one independently decodable tile using exact post-packetization bits."""
    if budget_bits <= 0:
        return ([], 0, 0.0)
    width, height = image_t.size
    for res_scale in res_ladder:
        encoded_image = (
            image_t
            if res_scale >= 1.0
            else image_t.resize(
                (max(1, int(width * res_scale)), max(1, int(height * res_scale)))
            )
        )
        for quality in sorted(quality_ladder, reverse=True):
            payload = encode_image(encoded_image, codec=codec, quality=quality)
            packets = packetize_region_payload(
                image_id=image_id,
                region=region,
                payload=payload,
                packet_payload_bytes=cfg.packet_payload_bytes,
                group="region_mid",
                codec=codec,
                quality_index=int(quality),
                fec_rate=cfg.fec_rate,
                first_packet_id=first_packet_id,
            )
            if sum((packet.total_bits for packet in packets)) <= budget_bits:
                return (packets, quality, res_scale)
    return ([], 0, 0.0)


def tiled_reconstruct(
    image: Any,
    *,
    codec: str,
    b_max: int,
    loss_rate: float,
    n_rows: int = 4,
    n_cols: int = 4,
    harq_rounds: int = 0,
    seed: int = 20260101,
    cfg: RoiConfig | None = None,
    throughput_bps: float = 2000000.0,
    burst_state: str | None = None,
    image_id: str = "page",
    quality_ladder: tuple[int, ...] = (90, 70, 50, 30, 20, 10, 5),
    regions: list[Region] | None = None,
    criticality_weighted: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Reconstruct one page without retransmission."""
    if harq_rounds != 0:
        raise ValueError("This distribution supports zero retransmission rounds only")
    from PIL import Image
    from docsemharq.codecs.image_codec import rescale_bbox

    if n_rows <= 0 or n_cols <= 0:
        raise ValueError("n_rows and n_cols must be positive")
    cfg = cfg or RoiConfig(fec_rate=0.6667)
    channel = ChannelState(
        loss_rate=loss_rate, throughput_bps=throughput_bps, burst_state=burst_state
    )
    img_t, scale = resize_to_long_side(image, cfg.transmission_long_side)
    width, height = img_t.size
    n_tiles = n_rows * n_cols
    boxes = [
        (
            col * width // n_cols,
            row * height // n_rows,
            (col + 1) * width // n_cols,
            (row + 1) * height // n_rows,
        )
        for row in range(n_rows)
        for col in range(n_cols)
    ]

    def overlap_area(a: tuple[int, ...], b: tuple[int, ...]) -> int:
        overlap_x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        overlap_y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return overlap_x * overlap_y

    if criticality_weighted and regions:
        region_boxes = [
            (rescale_bbox(region.bbox_xyxy, scale), float(region.criticality))
            for region in regions
        ]
        tile_criticality: list[float] = []
        for box in boxes:
            best = 0.05
            for region_box, criticality in region_boxes:
                if overlap_area(box, region_box) > 0:
                    best = max(best, criticality)
            tile_criticality.append(best)
        total_criticality = sum(tile_criticality) or 1.0
        budgets = [int(b_max * value / total_criticality) for value in tile_criticality]
    else:
        budgets = [b_max // n_tiles] * n_tiles
    by_id: dict[int, Any] = {}
    tiles: list[tuple[tuple[int, int, int, int], list[int]]] = []
    tile_qualities: list[int] = []
    tile_resolution_scales: list[float] = []
    initial_bits = 0
    packet_id = 0
    for tile_idx, box in enumerate(boxes):
        tile_region = Region(
            image_id, tile_idx + 1, box, "tile", None, 1.0, criticality=1.0
        )
        remaining = max(0, b_max - initial_bits)
        tile_budget = min(budgets[tile_idx], remaining)
        packets, quality, resolution_scale = _fit_tile_packets(
            img_t.crop(box),
            image_id=image_id,
            region=tile_region,
            codec=codec,
            budget_bits=tile_budget,
            cfg=cfg,
            quality_ladder=quality_ladder,
            first_packet_id=packet_id,
        )
        packet_id += len(packets)
        initial_bits += sum((packet.total_bits for packet in packets))
        for packet in packets:
            by_id[packet.packet_id] = packet
        tiles.append((box, [packet.packet_id for packet in packets]))
        tile_qualities.append(quality)
        tile_resolution_scales.append(resolution_scale)
    all_packets = list(by_id.values())
    received, channel_log = simulate_channel(all_packets, channel, seed=seed)
    received_ids = {packet.packet_id for packet in received}
    retransmit_bits = 0
    rounds_used = 0
    import io

    canvas = Image.new("RGB", (width, height), _GRAY)
    tiles_recovered = 0
    for box, packet_ids in tiles:
        if packet_ids and all((packet_id in received_ids for packet_id in packet_ids)):
            blob = b"".join(
                (by_id[packet_id].payload for packet_id in sorted(packet_ids))
            )
            try:
                tile = Image.open(io.BytesIO(blob)).convert("RGB")
                expected_size = (box[2] - box[0], box[3] - box[1])
                if tile.size != expected_size:
                    tile = tile.resize(expected_size, Image.Resampling.BILINEAR)
                canvas.paste(tile, (box[0], box[1]))
                tiles_recovered += 1
            except Exception:
                pass
    bits = packet_bit_breakdown(all_packets)
    info = {
        "codec": codec,
        "codec_implementation": "Pillow",
        "n_tiles": n_tiles,
        "tiles_encoded": sum((bool(packet_ids) for _box, packet_ids in tiles)),
        "tiles_recovered": tiles_recovered,
        "tile_qualities": tile_qualities,
        "tile_resolution_scales": tile_resolution_scales,
        "initial_bits": initial_bits,
        "initial_payload_bits": bits["payload_bits"],
        "initial_header_bits": bits["header_bits"],
        "initial_metadata_bits": bits["metadata_bits"],
        "initial_fec_overhead_bits": bits["fec_overhead_bits"],
        "retransmit_bits": retransmit_bits,
        "total_bits": initial_bits + retransmit_bits,
        "harq_rounds_used": rounds_used,
        "num_lost": channel_log["num_lost"],
        "burst_profile": burst_state,
        "transmission_scale": scale,
        "budget_infeasible": initial_bits > b_max,
    }
    return (canvas, info)
