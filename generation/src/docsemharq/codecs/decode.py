"""Receiver-side reconstruction for the packetized base-plus-crops condition.

Reassembles received packets into a reconstructed transmission-resolution image:
the base page provides global context; recovered region crops are pasted over
it at their transmission-coordinate boxes. A region is decodable only if all of
its packets arrived, so partial loss drops that region back to base quality.

``transmit_meta`` is the metadata side channel emitted by the real allocator:
transmission/base sizes,
base packet count, and per-region bbox/codec/packet-count.
"""

from __future__ import annotations

import io
from typing import Any

from docsemharq.core import Packet

_PLACEHOLDER_GRAY = (127, 127, 127)


def decode_payload_bytes(payload: bytes) -> Any:
    """Decode compressed bytes to an RGB PIL image."""
    from PIL import Image

    return Image.open(io.BytesIO(payload)).convert("RGB")


def _concat_region_payload(packets_for_region: list[Packet]) -> bytes:
    ordered = sorted(packets_for_region, key=lambda p: p.packet_id)
    return b"".join(p.payload for p in ordered)


def _group_by_region(packets: list[Packet]) -> dict[int, list[Packet]]:
    by_rid: dict[int, list[Packet]] = {}
    for p in packets:
        rid = p.region_ids[0] if p.region_ids else 0
        by_rid.setdefault(rid, []).append(p)
    return by_rid


def reconstruct_page(received_packets: list[Packet], transmit_meta: dict) -> tuple[Any, dict]:
    """Reconstruct the page from received packets + transmit metadata.

    Returns (reconstructed RGB PIL image at transmission resolution, log).
    """
    from PIL import Image

    width, height = transmit_meta.get("transmission_size", [0, 0])
    width = max(1, int(width))
    height = max(1, int(height))
    by_rid = _group_by_region(received_packets)

    base_pkts = by_rid.get(0, [])
    base_expected = int(transmit_meta.get("base_num_packets", 0))
    base_recovered = False
    canvas = Image.new("RGB", (width, height), _PLACEHOLDER_GRAY)
    if base_pkts and base_expected and len(base_pkts) == base_expected:
        try:
            base_img = decode_payload_bytes(_concat_region_payload(base_pkts))
            canvas = base_img.resize((width, height), Image.Resampling.BILINEAR)
            base_recovered = True
        except Exception:
            base_recovered = False

    recovered: list[int] = []
    lost: list[int] = []
    for rid_str, meta in transmit_meta.get("regions", {}).items():
        rid = int(rid_str)
        pkts = by_rid.get(rid, [])
        if pkts and len(pkts) == int(meta["num_packets"]):
            try:
                crop = decode_payload_bytes(_concat_region_payload(pkts))
                x1, y1, x2, y2 = (int(v) for v in meta["bbox_xyxy"])
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(x1 + 1, min(x2, width))
                y2 = max(y1 + 1, min(y2, height))
                canvas.paste(crop.resize((x2 - x1, y2 - y1), Image.Resampling.BILINEAR), (x1, y1))
                recovered.append(rid)
            except Exception:
                lost.append(rid)
        else:
            lost.append(rid)

    log = {
        "base_recovered": base_recovered,
        "regions_total": len(transmit_meta.get("regions", {})),
        "regions_recovered": len(recovered),
        "regions_lost": len(lost),
        "recovered_ids": sorted(recovered),
        "lost_ids": sorted(lost),
    }
    return canvas, log
