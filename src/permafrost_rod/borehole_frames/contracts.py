"""Data contracts for borehole thermistor string frame ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VALID_STRATA: tuple[str, ...] = (
    "active_layer",
    "transition_zone",
    "permafrost_core",
)


class FrameValidationError(ValueError):
    """Raised when incoming thermistor frame metadata or payload is malformed."""


@dataclass(frozen=True, slots=True)
class ThermistorReading:
    """Single thermistor sensor observation along a permafrost borehole string."""

    section_id: str
    borehole_id: str
    rod_id: str
    depth_m: float
    stratum_band: str
    timestamp_s: float
    temp_c: float
    flux_w_m2: float
    probe_active: bool = True
    is_padding: bool = False
    nominal_conductance: float = 0.9
    sample_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "borehole_id": self.borehole_id,
            "rod_id": self.rod_id,
            "depth_m": self.depth_m,
            "stratum_band": self.stratum_band,
            "timestamp_s": self.timestamp_s,
            "temp_c": self.temp_c,
            "flux_w_m2": self.flux_w_m2,
            "probe_active": self.probe_active,
            "is_padding": self.is_padding,
            "nominal_conductance": self.nominal_conductance,
            "sample_weight": self.sample_weight,
        }


@dataclass(frozen=True, slots=True)
class CutoffPolicy:
    """Causal freeze-season timestamp boundary and physical probe bounds."""

    cutoff_ts: float
    min_valid_temp_c: float = -70.0
    max_valid_temp_c: float = 45.0
    sentinel_temp_c: float = -999.0
    max_abs_flux_w_m2: float = 500.0
    allow_high_offset_temp: bool = False


@dataclass(frozen=True, slots=True)
class CleanFrameBundle:
    """Causally filtered, mask-isolated, and canonically sorted thermistor bundle."""

    window_id: str
    cutoff_ts: float
    records: tuple[ThermistorReading, ...]
    raw_count: int
    rejected_future_count: int
    masked_probe_count: int
    masked_padding_count: int
    canonical_digest: str
    section_ids: tuple[str, ...]
    stratum_counts: dict[str, int]
