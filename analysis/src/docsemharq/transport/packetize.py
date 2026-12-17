from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
from math import ceil
from struct import pack, unpack

from docsemharq.core import Packet, Region
from docsemharq.transport.accounting import HEADER_BYTES_PER_PACKET, metadata_bits

GROUP_IDS = {"base_page": 0, "region_high": 1, "region_mid": 2, "metadata": 3}
CODEC_IDS = {"jpeg": 0, "jp2": 1, "webp": 2, "avif": 3, "learned": 4, "raw": 15}
GROUP_NAMES = {v: k for k, v in GROUP_IDS.items()}
CODEC_NAMES = {v: k for k, v in CODEC_IDS.items()}


@dataclass(frozen=True)
class PacketHeader:
    packet_id: int
    image_id_hash: int
    group: int
    region_id: int
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    codec: int
    quality_index: int
    harq_round: int
    last_in_region: bool
    payload_len_bytes: int
    crc32: int

    def to_bytes(self) -> bytes:
        bounds = {
            "packet_id": 0xFFFF,
            "image_id_hash": 0xFFFF,
            "group": 0xF,
            "region_id": 0xFFF,
            "bbox_x": 0xFFF,
            "bbox_y": 0xFFF,
            "bbox_w": 0xFFF,
            "bbox_h": 0xFFF,
            "codec": 0xF,
            "quality_index": 0x7F,
            "harq_round": 0x7,
            "payload_len_bytes": 0xFFFF,
            "crc32": 0xFFFFFFFF,
        }
        for name, upper in bounds.items():
            if not 0 <= getattr(self, name) <= upper:
                raise ValueError(f"{name} must fit in {upper.bit_length()} bits")
        group_region = ((self.group & 0xF) << 12) | (self.region_id & 0xFFF)
        bbox_bits = (
            ((self.bbox_x & 0xFFF) << 36)
            | ((self.bbox_y & 0xFFF) << 24)
            | ((self.bbox_w & 0xFFF) << 12)
            | (self.bbox_h & 0xFFF)
        )
        flags = (
            ((self.codec & 0xF) << 12)
            | ((self.quality_index & 0x7F) << 5)
            | ((self.harq_round & 0x7) << 2)
            | ((1 if self.last_in_region else 0) << 1)
        )
        return (
            pack(">HHH", self.packet_id, self.image_id_hash, group_region)
            + bbox_bits.to_bytes(6, "big")
            + pack(">HHI", flags, self.payload_len_bytes, self.crc32)
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "PacketHeader":
        if len(data) != HEADER_BYTES_PER_PACKET:
            raise ValueError(f"PacketHeader requires {HEADER_BYTES_PER_PACKET} bytes")
        packet_id, image_id_hash, group_region = unpack(">HHH", data[:6])
        bbox_bits = int.from_bytes(data[6:12], "big")
        flags, payload_len_bytes, crc32 = unpack(">HHI", data[12:20])
        return cls(
            packet_id=packet_id,
            image_id_hash=image_id_hash,
            group=(group_region >> 12) & 0xF,
            region_id=group_region & 0xFFF,
            bbox_x=(bbox_bits >> 36) & 0xFFF,
            bbox_y=(bbox_bits >> 24) & 0xFFF,
            bbox_w=(bbox_bits >> 12) & 0xFFF,
            bbox_h=bbox_bits & 0xFFF,
            codec=(flags >> 12) & 0xF,
            quality_index=(flags >> 5) & 0x7F,
            harq_round=(flags >> 2) & 0x7,
            last_in_region=bool((flags >> 1) & 0x1),
            payload_len_bytes=payload_len_bytes,
            crc32=crc32,
        )


def image_hash(image_id: str) -> int:
    return int.from_bytes(blake2b(image_id.encode("utf-8"), digest_size=2).digest(), "big")


def packetize_region_payload(
    image_id: str,
    region: Region,
    payload: bytes,
    packet_payload_bytes: int = 1024,
    group: str = "region_high",
    codec: str = "webp",
    quality_index: int = 0,
    fec_rate: float = 1.0,
    first_packet_id: int = 0,
) -> list[Packet]:
    if packet_payload_bytes <= 0:
        raise ValueError("packet_payload_bytes must be positive")
    chunks = [
        payload[i : i + packet_payload_bytes] for i in range(0, len(payload), packet_payload_bytes)
    ] or [b""]
    md_bits = metadata_bits(len(chunks))
    per_packet_md_bits = ceil(md_bits / len(chunks))
    packets: list[Packet] = []
    for idx, chunk in enumerate(chunks):
        packets.append(
            Packet(
                packet_id=first_packet_id + idx,
                image_id=image_id,
                region_ids=(region.region_id,),
                group=group,
                codec=codec,
                quality_index=quality_index,
                payload=chunk,
                header_bytes=HEADER_BYTES_PER_PACKET,
                metadata_bits=per_packet_md_bits,
                fec_rate=fec_rate,
                criticality=region.criticality,
            )
        )
    return packets
