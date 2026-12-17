from __future__ import annotations

import math
from typing import Any, Iterable

HEADER_BYTES_PER_PACKET = 20
BOOKKEEPING_BYTES_PER_PACKET = 4
EMPTY_ACK_BYTES = 9
ACK_REGION_BYTES = 1.5

MODULATION_ORDERS = {
    "bpsk": 2,
    "qpsk": 4,
    "16qam": 16,
    "64qam": 64,
}


def modulation_order(modulation: str | int) -> int:
    if isinstance(modulation, int):
        if modulation <= 1:
            raise ValueError("modulation order must be > 1")
        return modulation
    key = modulation.lower().replace("-", "")
    if key not in MODULATION_ORDERS:
        raise ValueError(f"unknown modulation: {modulation}")
    return MODULATION_ORDERS[key]


def channel_uses(total_bits: int, coding_rate: float, modulation: str | int = "qpsk") -> int:
    if total_bits < 0:
        raise ValueError("total_bits must be non-negative")
    if not 0 < coding_rate <= 1:
        raise ValueError("coding_rate must be in (0, 1]")
    order = modulation_order(modulation)
    return math.ceil(total_bits / (coding_rate * math.log2(order)))


def fec_bits(source_and_metadata_bits: int, coding_rate: float) -> int:
    if source_and_metadata_bits < 0:
        raise ValueError("source_and_metadata_bits must be non-negative")
    if not 0 < coding_rate <= 1:
        raise ValueError("coding_rate must be in (0, 1]")
    return round(source_and_metadata_bits * (1.0 / coding_rate - 1.0))


def total_bits_after_fec(source_and_metadata_bits: int, coding_rate: float) -> int:
    return round(source_and_metadata_bits / coding_rate)


def metadata_bits(num_packets_in_region: int, bookkeeping_bytes: int = BOOKKEEPING_BYTES_PER_PACKET) -> int:
    if num_packets_in_region < 0:
        raise ValueError("num_packets_in_region must be non-negative")
    return 8 * (HEADER_BYTES_PER_PACKET * num_packets_in_region + bookkeeping_bytes)


def ack_bits(num_requested_regions: int) -> int:
    if num_requested_regions < 0:
        raise ValueError("num_requested_regions must be non-negative")
    return round(8 * (EMPTY_ACK_BYTES + ACK_REGION_BYTES * num_requested_regions))


def bpp_equivalent(total_bits: int, width: int, height: int) -> float:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return total_bits / (width * height)


def packet_bit_breakdown(packets: Iterable[Any]) -> dict[str, int]:
    """Auditable payload/header/metadata/FEC accounting for a packet collection."""
    packet_list = list(packets)
    payload = sum(int(packet.payload_bits) for packet in packet_list)
    header = sum(int(packet.header_bytes) * 8 for packet in packet_list)
    metadata_total = sum(int(packet.metadata_bits) for packet in packet_list)
    nonheader_metadata = max(0, metadata_total - header)
    information = payload + metadata_total
    total = sum(int(packet.total_bits) for packet in packet_list)
    return {
        "payload_bits": payload,
        "header_bits": header,
        "metadata_bits": nonheader_metadata,
        "information_bits": information,
        "fec_overhead_bits": total - information,
        "total_bits": total,
    }


def energy_proxy(
    total_information_bits: int,
    num_channel_uses: int,
    total_packets_sent: int,
    e_per_info_bit: float = 1.0,
    e_per_channel_use: float = 0.3,
    e_per_packet: float = 50.0,
) -> float:
    return (
        e_per_info_bit * total_information_bits
        + e_per_channel_use * num_channel_uses
        + e_per_packet * total_packets_sent
    )
