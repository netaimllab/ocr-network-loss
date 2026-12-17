from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from random import Random

import yaml  # type: ignore[import-untyped]

from docsemharq.core import ChannelState, Packet


@dataclass(frozen=True)
class GilbertElliottConfig:
    p_gb: float
    p_bg: float
    p_loss_good: float
    p_loss_bad: float


BURST_CONFIGS = {
    "short_burst": GilbertElliottConfig(0.02, 0.50, 0.005, 0.50),
    "medium_burst": GilbertElliottConfig(0.01, 0.20, 0.005, 0.70),
    "severe_burst": GilbertElliottConfig(0.005, 0.10, 0.010, 0.90),
}


def load_snr_to_per(
    path: str | Path = "configs/channels/snr_to_per.yaml",
) -> dict[str, list[dict[str, float]]]:
    source = Path(path)
    if not source.exists():
        return {}
    data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    out: dict[str, list[dict[str, float]]] = {}
    for profile, rows in data.items():
        if not isinstance(rows, list):
            continue
        parsed: list[dict[str, float]] = []
        for row in rows:
            if isinstance(row, dict) and "snr_db" in row:
                parsed.append({str(k): float(v) for k, v in row.items()})
        out[str(profile)] = sorted(parsed, key=lambda item: item["snr_db"])
    return out


def interpolate_per(
    table: dict[str, list[dict[str, float]]],
    snr_db: float,
    profile: str = "qpsk_ldpc_r12",
    per_key: str = "per_coded",
) -> float | None:
    rows = table.get(profile)
    if not rows:
        return None
    if snr_db <= rows[0]["snr_db"]:
        return rows[0].get(per_key)
    if snr_db >= rows[-1]["snr_db"]:
        return rows[-1].get(per_key)
    for left, right in zip(rows, rows[1:], strict=False):
        if left["snr_db"] <= snr_db <= right["snr_db"]:
            y0 = left.get(per_key)
            y1 = right.get(per_key)
            if y0 is None or y1 is None:
                return None
            alpha = (snr_db - left["snr_db"]) / (right["snr_db"] - left["snr_db"])
            return y0 + alpha * (y1 - y0)
    return None


def resolve_loss_rate(
    state: ChannelState,
    snr_to_per_path: str | Path = "configs/channels/snr_to_per.yaml",
    profile: str = "qpsk_ldpc_r12",
    per_key: str = "per_coded",
) -> float:
    if state.snr_db is None:
        return state.loss_rate
    resolved = interpolate_per(load_snr_to_per(snr_to_per_path), state.snr_db, profile, per_key)
    return state.loss_rate if resolved is None else max(0.0, min(1.0, resolved))


def bernoulli_losses(num_packets: int, loss_rate: float, seed: int) -> list[bool]:
    if not 0 <= loss_rate <= 1:
        raise ValueError("loss_rate must be in [0, 1]")
    rng = Random(seed)
    return [rng.random() < loss_rate for _ in range(num_packets)]


def gilbert_elliott_losses(
    num_packets: int,
    config: GilbertElliottConfig,
    seed: int,
    initial_state: str = "good",
) -> tuple[list[bool], list[str]]:
    rng = Random(seed)
    state = initial_state
    losses: list[bool] = []
    states: list[str] = []
    for _ in range(num_packets):
        if state == "good" and rng.random() < config.p_gb:
            state = "bad"
        elif state == "bad" and rng.random() < config.p_bg:
            state = "good"
        states.append(state)
        p_loss = config.p_loss_good if state == "good" else config.p_loss_bad
        losses.append(rng.random() < p_loss)
    return losses, states


def simulate_channel(
    packets: list[Packet],
    state: ChannelState,
    seed: int,
    snr_to_per_path: str | Path = "configs/channels/snr_to_per.yaml",
) -> tuple[list[Packet], dict]:
    states: list[str | None]
    if state.burst_state:
        if state.burst_state not in BURST_CONFIGS:
            raise ValueError(f"unknown burst_state: {state.burst_state}")
        losses, ge_states = gilbert_elliott_losses(
            len(packets), BURST_CONFIGS[state.burst_state], seed=seed
        )
        states = []
        states.extend(ge_states)
    else:
        loss_rate = resolve_loss_rate(state, snr_to_per_path)
        losses = bernoulli_losses(len(packets), loss_rate, seed=seed)
        states = [None] * len(packets)

    received = [packet for packet, lost in zip(packets, losses, strict=True) if not lost]
    log = {
        "seed": seed,
        "num_sent": len(packets),
        "num_lost": sum(losses),
        "loss_rate": resolve_loss_rate(state, snr_to_per_path) if not state.burst_state else None,
        "snr_db": state.snr_db,
        "lost_packet_ids": [p.packet_id for p, lost in zip(packets, losses, strict=True) if lost],
        "states": states,
    }
    return received, log
