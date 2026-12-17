"""Reconstruction modes and condition grids used by the study."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from docsemharq.baselines.full_page import fullpage_reconstruct, tiled_reconstruct
from docsemharq.codecs.roi import RoiConfig
from docsemharq.core import Region
from docsemharq.pipeline.evaluate import transmit_and_reconstruct

RECONSTRUCTION_MODES = ("clean", "full_page", "tiled", "base_crops")


@dataclass(frozen=True)
class CalibrationCondition:
    mode: str
    codec: str
    budget_bits: int | None
    loss_rate: float | None
    trace_index: int | None
    trace_seed: int | None
    channel_model: str
    burst_profile: str | None = None


def condition_grid(
    *,
    reconstruction_modes: tuple[str, ...],
    codecs: tuple[str, ...],
    budgets: list[int],
    loss_rates: list[float],
    trace_seeds: list[int],
    channel_model: str = "bernoulli_packet_loss",
    burst_profiles: tuple[str, ...] = (),
) -> list[CalibrationCondition]:
    """Expand a protocol grid without duplicating the clean anchor."""
    invalid_modes = sorted(set(reconstruction_modes) - set(RECONSTRUCTION_MODES))
    if invalid_modes:
        raise ValueError(f"unsupported reconstruction modes: {invalid_modes}")
    if not reconstruction_modes:
        raise ValueError("reconstruction_modes must not be empty")
    if any(mode != "clean" for mode in reconstruction_modes) and not codecs:
        raise ValueError("at least one codec is required for compressed conditions")
    if any(mode != "clean" for mode in reconstruction_modes) and not trace_seeds:
        raise ValueError("at least one trace seed is required for compressed conditions")

    if channel_model not in {"bernoulli_packet_loss", "gilbert_elliott"}:
        raise ValueError(f"unsupported channel_model: {channel_model}")
    if channel_model == "gilbert_elliott" and not burst_profiles:
        raise ValueError("Gilbert-Elliott conditions require burst profiles")
    conditions: list[CalibrationCondition] = []
    if "clean" in reconstruction_modes:
        conditions.append(
            CalibrationCondition("clean", "none", None, None, None, None, "none")
        )
    for mode in reconstruction_modes:
        if mode == "clean":
            continue
        for codec in codecs:
            for budget in budgets:
                if channel_model == "bernoulli_packet_loss":
                    channel_conditions: list[tuple[float | None, str | None]] = [
                        (loss_rate, None) for loss_rate in loss_rates
                    ]
                else:
                    channel_conditions = [(None, profile) for profile in burst_profiles]
                for loss_rate, burst_profile in channel_conditions:
                    for trace_index, trace_seed in enumerate(trace_seeds):
                        conditions.append(
                            CalibrationCondition(
                                mode,
                                codec,
                                budget,
                                loss_rate,
                                trace_index,
                                int(trace_seed),
                                channel_model,
                                burst_profile,
                            )
                        )
    return conditions


def reconstruct_condition(
    image: Any,
    regions: list[Region],
    *,
    mode: str,
    codec: str,
    b_max: int,
    loss_rate: float,
    seed: int,
    cfg: RoiConfig,
    image_id: str,
    harq_rounds: int = 0,
    burst_profile: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Reconstruct one frozen condition with a common accounting schema."""
    if mode not in RECONSTRUCTION_MODES:
        raise ValueError(f"unknown reconstruction mode {mode!r}")
    if mode == "clean":
        clean = image.convert("RGB") if hasattr(image, "convert") else image
        return clean, {
            "reconstruction_mode": "clean",
            "codec": "none",
            "codec_implementation": "none",
            "transmission_scale": 1.0,
            "initial_bits": 0,
            "initial_payload_bits": 0,
            "initial_header_bits": 0,
            "initial_metadata_bits": 0,
            "initial_fec_overhead_bits": 0,
            "retransmit_bits": 0,
            "feedback_bits": 0,
            "total_bits": 0,
            "budget_infeasible": False,
            "num_lost": 0,
        }

    codec_cfg = replace(cfg, base_codec=codec, region_codec=codec)
    if mode == "base_crops":
        reconstruction, info = transmit_and_reconstruct(
            image,
            regions,
            b_max=b_max,
            loss_rate=loss_rate,
            cfg=codec_cfg,
            harq_rounds=harq_rounds,
            seed=seed,
            image_id=image_id,
            burst_state=burst_profile,
        )
        info.update(
            {
                "reconstruction_mode": mode,
                "codec": codec,
                "codec_implementation": "Pillow",
                "budget_infeasible": bool(info.get("initial_bits", 0) > b_max),
            }
        )
        return reconstruction, info
    if mode == "full_page":
        reconstruction, info = fullpage_reconstruct(
            image,
            codec=codec,
            b_max=b_max,
            loss_rate=loss_rate,
            seed=seed,
            cfg=codec_cfg,
            harq_rounds=harq_rounds,
            image_id=image_id,
            burst_state=burst_profile,
        )
    else:
        reconstruction, info = tiled_reconstruct(
            image,
            codec=codec,
            b_max=b_max,
            loss_rate=loss_rate,
            seed=seed,
            cfg=codec_cfg,
            harq_rounds=harq_rounds,
            image_id=image_id,
            n_rows=4,
            n_cols=4,
            burst_state=burst_profile,
        )
    info["reconstruction_mode"] = mode
    info.setdefault("feedback_bits", 0)
    return reconstruction, info
