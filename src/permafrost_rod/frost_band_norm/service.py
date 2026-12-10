"""Shifted centered moment alignment, zero-variance guards, and cold-snap confidence scaling."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from permafrost_rod.borehole_frames.contracts import VALID_STRATA, ThermistorReading

from .contracts import (
    BandMomentState,
    BandNormConfig,
    BandNormReport,
    NormalizedPoint,
)


def _pair_sum_values(values: Sequence[float]) -> float:
    """Accumulate floating-point terms with an explicit residual error term."""
    primary = 0.0
    residual = 0.0
    for term in values:
        total = primary + term
        if abs(primary) >= abs(term):
            residual += (primary - total) + term
        else:
            residual += (term - total) + primary
        primary = total
    return primary + residual


def stable_logistic(x: float) -> float:
    """Overflow- and underflow-safe logistic transform mapping (-inf, +inf) -> (0, 1)."""
    if not math.isfinite(x):
        return 1.0 if x > 0.0 else 0.0
    if x >= 0.0:
        z = math.exp(-min(x, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -700.0))
    return z / (1.0 + z)


def stable_cold_snap_confidence(temp_c: float, config: BandNormConfig) -> float:
    """Compute bounded sensor confidence scale under extreme cold-snap drops."""
    width = max(config.cold_snap_width_c, 1e-6)
    margin = (temp_c - config.cold_snap_ref_c) / width
    sig = stable_logistic(margin)
    floor = min(max(config.cold_confidence_floor, 0.05), 1.0)
    return floor + (1.0 - floor) * sig


def _empty_moment(stratum_band: str) -> BandMomentState:
    return BandMomentState(
        stratum_band=stratum_band,
        count=0,
        anchor_temp=0.0,
        mean_offset_temp=0.0,
        m2_temp=0.0,
        anchor_flux=0.0,
        mean_offset_flux=0.0,
        m2_flux=0.0,
        zero_var_temp_guarded=True,
        zero_var_flux_guarded=True,
        empty_guarded=True,
    )


def _single_block_moment(
    stratum_band: str,
    temps: Sequence[float],
    fluxes: Sequence[float],
    variance_floor: float,
) -> BandMomentState:
    n = len(temps)
    if n == 0:
        return _empty_moment(stratum_band)

    anchor_t = min(temps)
    anchor_f = min(fluxes)
    shifted_t = [t - anchor_t for t in temps]
    shifted_f = [f - anchor_f for f in fluxes]

    mean_off_t = _pair_sum_values(shifted_t) / n
    mean_off_f = _pair_sum_values(shifted_f) / n

    sq_t = [(dt - mean_off_t) * (dt - mean_off_t) for dt in shifted_t]
    sq_f = [(df - mean_off_f) * (df - mean_off_f) for df in shifted_f]
    m2_t = max(0.0, _pair_sum_values(sq_t))
    m2_f = max(0.0, _pair_sum_values(sq_f))

    var_t = m2_t / n
    var_f = m2_f / n
    return BandMomentState(
        stratum_band=stratum_band,
        count=n,
        anchor_temp=anchor_t,
        mean_offset_temp=mean_off_t,
        m2_temp=m2_t,
        anchor_flux=anchor_f,
        mean_offset_flux=mean_off_f,
        m2_flux=m2_f,
        zero_var_temp_guarded=var_t <= variance_floor,
        zero_var_flux_guarded=var_f <= variance_floor,
        empty_guarded=False,
    )


def compute_stratum_moments(
    records: Iterable[ThermistorReading],
    config: BandNormConfig | None = None,
) -> dict[str, BandMomentState]:
    """Compute shift-anchored centered moments per permafrost stratum band."""
    cfg = config or BandNormConfig()
    temps_by_band: dict[str, list[float]] = {band: [] for band in VALID_STRATA}
    fluxes_by_band: dict[str, list[float]] = {band: [] for band in VALID_STRATA}

    for rec in records:
        if rec.is_padding or not rec.probe_active or rec.sample_weight <= 0.0:
            continue
        if rec.stratum_band not in temps_by_band:
            continue
        temps_by_band[rec.stratum_band].append(rec.temp_c)
        fluxes_by_band[rec.stratum_band].append(rec.flux_w_m2)

    return {
        band: _single_block_moment(
            band,
            temps_by_band[band],
            fluxes_by_band[band],
            cfg.variance_floor,
        )
        for band in VALID_STRATA
    }


def _merge_one_axis(
    n_a: int,
    anchor_a: float,
    mean_off_a: float,
    m2_a: float,
    n_b: int,
    anchor_b: float,
    mean_off_b: float,
    m2_b: float,
) -> tuple[float, float, float]:
    """Shift both partitions to min(anchor_a, anchor_b) and combine centered second moments."""
    new_anchor = anchor_a if anchor_a <= anchor_b else anchor_b
    mean_a = mean_off_a + (anchor_a - new_anchor)
    mean_b = mean_off_b + (anchor_b - new_anchor)
    total_n = n_a + n_b
    delta = mean_b - mean_a
    new_mean_off = mean_a + delta * (n_b / total_n)
    cross_term = (delta * delta) * ((n_a * n_b) / total_n)
    new_m2 = max(0.0, m2_a + m2_b + cross_term)
    return new_anchor, new_mean_off, new_m2


def merge_band_moments(
    left: BandMomentState,
    right: BandMomentState,
    variance_floor: float = 1e-12,
) -> BandMomentState:
    """Associatively combine two shift-anchored BandMomentState partitions."""
    if left.stratum_band != right.stratum_band:
        raise ValueError(f"Cannot merge different strata: {left.stratum_band} vs {right.stratum_band}")
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    n_total = left.count + right.count
    anchor_t, mean_off_t, m2_t = _merge_one_axis(
        left.count,
        left.anchor_temp,
        left.mean_offset_temp,
        left.m2_temp,
        right.count,
        right.anchor_temp,
        right.mean_offset_temp,
        right.m2_temp,
    )
    anchor_f, mean_off_f, m2_f = _merge_one_axis(
        left.count,
        left.anchor_flux,
        left.mean_offset_flux,
        left.m2_flux,
        right.count,
        right.anchor_flux,
        right.mean_offset_flux,
        right.m2_flux,
    )
    return BandMomentState(
        stratum_band=left.stratum_band,
        count=n_total,
        anchor_temp=anchor_t,
        mean_offset_temp=mean_off_t,
        m2_temp=m2_t,
        anchor_flux=anchor_f,
        mean_offset_flux=mean_off_f,
        m2_flux=m2_f,
        zero_var_temp_guarded=(m2_t / n_total) <= variance_floor,
        zero_var_flux_guarded=(m2_f / n_total) <= variance_floor,
        empty_guarded=False,
    )


def merge_stratum_tables(
    tables: Sequence[Mapping[str, BandMomentState]],
    variance_floor: float = 1e-12,
) -> dict[str, BandMomentState]:
    """Merge an arbitrary list of micro-batch or shard stratum moment tables."""
    merged = {band: _empty_moment(band) for band in VALID_STRATA}
    for table in tables:
        for band in VALID_STRATA:
            if band in table:
                merged[band] = merge_band_moments(merged[band], table[band], variance_floor)
    return merged


class FrostBandNormalizer:
    """Produces batch-invariant standardized thermal features across permafrost strata."""

    def __init__(self, config: BandNormConfig | None = None) -> None:
        self._config = config or BandNormConfig()

    @property
    def config(self) -> BandNormConfig:
        return self._config

    def normalize_with_moments(
        self,
        records: Sequence[ThermistorReading],
        moments: Mapping[str, BandMomentState],
    ) -> BandNormReport:
        """Transform active readings using precomputed or merged stratum moments."""
        points: list[NormalizedPoint] = []
        for rec in records:
            if rec.is_padding or not rec.probe_active or rec.sample_weight <= 0.0:
                continue
            state = moments.get(rec.stratum_band)
            if state is None or state.count == 0:
                continue
            if state.zero_var_temp_guarded or state.std_temp <= 0.0:
                z_temp = 0.0
            else:
                z_temp = ((rec.temp_c - state.anchor_temp) - state.mean_offset_temp) / state.std_temp
            if state.zero_var_flux_guarded or state.std_flux <= 0.0:
                z_flux = 0.0
            else:
                z_flux = ((rec.flux_w_m2 - state.anchor_flux) - state.mean_offset_flux) / state.std_flux

            cold_scale = stable_cold_snap_confidence(rec.temp_c, self._config)
            depth_factor = 1.0 / (1.0 + 0.12 * rec.depth_m)
            thermal_feature = (0.65 * z_flux - 0.35 * z_temp) * depth_factor + 1.0
            target_signal = rec.nominal_conductance * (
                1.0 + 0.08 * (rec.flux_w_m2 / max(self._config.target_flux_slope, 1e-6)) - 0.02 * z_temp
            )
            eff_weight = rec.sample_weight * cold_scale
            points.append(
                NormalizedPoint(
                    reading=rec,
                    z_temp=z_temp,
                    z_flux=z_flux,
                    cold_snap_scale=cold_scale,
                    thermal_feature=thermal_feature,
                    target_conductance_signal=target_signal,
                    effective_weight=eff_weight,
                )
            )

        guarded = tuple(
            band
            for band in VALID_STRATA
            if band in moments
            and (
                moments[band].empty_guarded
                or moments[band].zero_var_temp_guarded
                or moments[band].zero_var_flux_guarded
            )
        )
        return BandNormReport(
            moments=dict(moments),
            points=tuple(points),
            active_count=len(points),
            guarded_strata=guarded,
        )

    def fit_transform(self, records: Sequence[ThermistorReading]) -> BandNormReport:
        """Compute stratum moments and normalize all active readings in one pass."""
        moments = compute_stratum_moments(records, self._config)
        return self.normalize_with_moments(records, moments)
