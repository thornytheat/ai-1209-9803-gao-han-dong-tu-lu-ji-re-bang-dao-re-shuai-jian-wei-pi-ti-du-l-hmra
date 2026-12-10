"""Data contracts for active-layer and permafrost-core moment normalization."""

from __future__ import annotations

from dataclasses import dataclass

from permafrost_rod.borehole_frames.contracts import ThermistorReading


@dataclass(frozen=True, slots=True)
class BandNormConfig:
    """Numerical safeguards for shifted centered moment estimation and cold-snap scaling."""

    variance_floor: float = 1e-12
    cold_snap_ref_c: float = -18.0
    cold_snap_width_c: float = 6.0
    cold_confidence_floor: float = 0.25
    target_flux_slope: float = 16.0


@dataclass(frozen=True, slots=True)
class BandMomentState:
    """Shift-anchored centered moment accumulator for one permafrost stratum band."""

    stratum_band: str
    count: int
    anchor_temp: float
    mean_offset_temp: float
    m2_temp: float
    anchor_flux: float
    mean_offset_flux: float
    m2_flux: float
    zero_var_temp_guarded: bool
    zero_var_flux_guarded: bool
    empty_guarded: bool

    @property
    def mean_temp(self) -> float:
        return 0.0 if self.count == 0 else self.anchor_temp + self.mean_offset_temp

    @property
    def var_temp(self) -> float:
        return 0.0 if self.count == 0 else max(0.0, self.m2_temp / self.count)

    @property
    def std_temp(self) -> float:
        return 0.0 if self.zero_var_temp_guarded or self.count == 0 else self.var_temp ** 0.5

    @property
    def mean_flux(self) -> float:
        return 0.0 if self.count == 0 else self.anchor_flux + self.mean_offset_flux

    @property
    def var_flux(self) -> float:
        return 0.0 if self.count == 0 else max(0.0, self.m2_flux / self.count)

    @property
    def std_flux(self) -> float:
        return 0.0 if self.zero_var_flux_guarded or self.count == 0 else self.var_flux ** 0.5


@dataclass(frozen=True, slots=True)
class NormalizedPoint:
    """Standardized thermistor observation ready for conductance gradient evaluation."""

    reading: ThermistorReading
    z_temp: float
    z_flux: float
    cold_snap_scale: float
    thermal_feature: float
    target_conductance_signal: float
    effective_weight: float


@dataclass(frozen=True, slots=True)
class BandNormReport:
    """Output bundle containing per-stratum moments and normalized thermistor points."""

    moments: dict[str, BandMomentState]
    points: tuple[NormalizedPoint, ...]
    active_count: int
    guarded_strata: tuple[str, ...]
