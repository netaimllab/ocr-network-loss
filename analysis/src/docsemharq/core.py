from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Region:
    image_id: str
    region_id: int
    bbox_xyxy: tuple[int, int, int, int]
    region_type: str
    ocr_text: str | None
    detector_confidence: float
    task_tags: tuple[str, ...] = ()
    criticality: float = 0.0

    # Runtime fields with defaults for callers that do not supply them.
    calibrated_uncertainty: float = 0.0
    calibrated_confidence: float = 1.0
    expected_gain: float = 0.0
    expected_retransmit_bits: int = 0
    metadata_bits: int = 0
    fec_rate: float = 1.0
    num_packets: int = 1
    expected_companions_in_round: int = 1
    tx_time_ms: float = 0.0
    decode_time_ms: float = 0.0

    @property
    def width(self) -> int:
        return max(0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area(self) -> int:
        return self.width * self.height

    def with_criticality(self, criticality: float) -> "Region":
        return replace(self, criticality=max(0.0, min(1.0, float(criticality))))


@dataclass(frozen=True)
class Packet:
    packet_id: int
    image_id: str
    region_ids: tuple[int, ...]
    group: str
    codec: str
    quality_index: int
    payload: bytes
    header_bytes: int = 20
    metadata_bits: int = 0
    fec_rate: float = 1.0
    criticality: float = 0.0

    @property
    def payload_bits(self) -> int:
        return len(self.payload) * 8

    @property
    def total_information_bits(self) -> int:
        return self.payload_bits + self.metadata_bits

    @property
    def total_bits(self) -> int:
        if self.fec_rate <= 0:
            raise ValueError("fec_rate must be positive")
        return round(self.total_information_bits / self.fec_rate)


@dataclass(frozen=True)
class ChannelState:
    loss_rate: float
    burst_state: str | None = None
    rtt_ms: float = 50.0
    throughput_bps: float = 2.0e6
    snr_db: float | None = None


@dataclass(frozen=True)
class ReceiverState:
    image_id: str
    decoded_regions: tuple[int, ...]
    missing_packets: tuple[int, ...]
    predictions: dict
    calibrated_confidence: dict[int, float]
    remaining_bits: int
    remaining_latency_ms: float
    harq_round: int

