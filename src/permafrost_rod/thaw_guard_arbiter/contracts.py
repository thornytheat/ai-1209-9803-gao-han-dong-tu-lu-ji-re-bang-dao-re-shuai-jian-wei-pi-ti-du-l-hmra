"""Data contracts for thaw-bulb section outlier attenuation and quarantine arbitration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SectionHealthSignal:
    """Summary health telemetry for one embankment section in the current evaluation window."""

    section_id: str
    calibration_epoch: int
    raw_anomaly_logit: float
    residual_loss: float
    active_count: int
    thaw_bulb_index: float
    mean_temp_c: float


@dataclass(frozen=True, slots=True)
class ArbiterPolicy:
    """Thresholds for stale-epoch fencing, thaw-bulb quarantine, and softmax temperature."""

    expected_epoch: int
    attenuate_thaw_index: float = 0.45
    quarantine_thaw_index: float = 1.15
    quarantine_loss_ratio: float = 4.5
    attenuation_floor: float = 0.15
    temperature: float = 1.0
    max_warm_temp_c: float = 0.25


@dataclass(frozen=True, slots=True)
class SectionDecision:
    """Arbitration verdict for a single embankment section."""

    section_id: str
    status: str
    weight: float
    attenuation_factor: float
    reason: str


@dataclass(frozen=True, slots=True)
class ArbiterVerdict:
    """Aggregated section weighting verdict with quarantine and stale-epoch audit lists."""

    expected_epoch: int
    decisions: tuple[SectionDecision, ...]
    section_weights: dict[str, float]
    quarantined_sections: tuple[str, ...]
    attenuated_sections: tuple[str, ...]
    rejected_stale_sections: tuple[str, ...]
    weight_sum: float
