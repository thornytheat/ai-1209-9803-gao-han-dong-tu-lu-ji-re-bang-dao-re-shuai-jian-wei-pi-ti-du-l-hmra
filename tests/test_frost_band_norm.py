"""Tests for shifted stratum centered moments, guards, and extreme cold-snap scaling."""

from __future__ import annotations

import math
import unittest

from permafrost_rod.borehole_frames.contracts import ThermistorReading
from permafrost_rod.frost_band_norm.contracts import BandNormConfig
from permafrost_rod.frost_band_norm.service import (
    FrostBandNormalizer,
    compute_stratum_moments,
    merge_band_moments,
    merge_stratum_tables,
    stable_cold_snap_confidence,
    stable_logistic,
)


def _obs(stratum: str, temp_c: float, flux: float, idx: int = 0) -> ThermistorReading:
    return ThermistorReading(
        section_id="K12-NORTH",
        borehole_id=f"BH-{idx:02d}",
        rod_id=f"ROD-{idx:02d}",
        depth_m=2.0,
        stratum_band=stratum,
        timestamp_s=1000.0 + idx,
        temp_c=temp_c,
        flux_w_m2=flux,
    )


class TestFrostBandNorm(unittest.TestCase):
    def test_shifted_moments_resist_high_offset_catastrophic_cancellation(self) -> None:
        offset = 1e9
        records = [
            _obs("active_layer", offset + 1.0, 20.0 + 0.2, 1),
            _obs("active_layer", offset + 2.0, 20.0 + 0.4, 2),
            _obs("active_layer", offset + 3.0, 20.0 + 0.6, 3),
            _obs("active_layer", offset + 4.0, 20.0 + 0.8, 4),
        ]
        moments = compute_stratum_moments(records)
        st = moments["active_layer"]
        expected_var = 1.25
        self.assertAlmostEqual(st.var_temp, expected_var, places=12)
        self.assertAlmostEqual(st.mean_temp, offset + 2.5, places=6)
        self.assertFalse(st.zero_var_temp_guarded)

    def test_parallel_merge_matches_full_batch_under_high_offset(self) -> None:
        offset = 1e8
        records = [
            _obs("transition_zone", offset + 0.15 * i, 10.0 + 0.5 * i, i)
            for i in range(1, 13)
        ]
        full = compute_stratum_moments(records)["transition_zone"]
        single_tables = [compute_stratum_moments([r]) for r in records]
        merged_single = merge_stratum_tables(single_tables)["transition_zone"]
        chunk_tables = [
            compute_stratum_moments(records[i : i + 4]) for i in range(0, len(records), 4)
        ]
        merged_chunks = merge_stratum_tables(chunk_tables)["transition_zone"]

        self.assertAlmostEqual(merged_single.mean_temp, full.mean_temp, places=9)
        self.assertAlmostEqual(merged_single.var_temp, full.var_temp, places=11)
        self.assertAlmostEqual(merged_chunks.var_temp, full.var_temp, places=11)
        self.assertAlmostEqual(merged_chunks.var_flux, full.var_flux, places=11)

    def test_zero_variance_and_empty_stratum_guards_emit_finite_zeros(self) -> None:
        records = [
            _obs("active_layer", -4.0, 15.0, 1),
            _obs("active_layer", -4.0, 15.0, 2),
            _obs("active_layer", -4.0, 15.0, 3),
        ]
        normalizer = FrostBandNormalizer()
        report = normalizer.fit_transform(records)
        self.assertTrue(report.moments["active_layer"].zero_var_temp_guarded)
        self.assertTrue(report.moments["active_layer"].zero_var_flux_guarded)
        self.assertTrue(report.moments["permafrost_core"].empty_guarded)
        self.assertEqual(report.moments["permafrost_core"].count, 0)
        for pt in report.points:
            self.assertEqual(pt.z_temp, 0.0)
            self.assertEqual(pt.z_flux, 0.0)
            self.assertTrue(math.isfinite(pt.thermal_feature))

    def test_extreme_cold_snap_scaling_avoids_overflow_and_underflow(self) -> None:
        cfg = BandNormConfig(cold_snap_ref_c=-18.0, cold_snap_width_c=6.0, cold_confidence_floor=0.25)
        for extreme_temp in (-1e6, -5000.0, -60.0, -18.0, 0.0, 5000.0, 1e6):
            scale = stable_cold_snap_confidence(extreme_temp, cfg)
            self.assertTrue(math.isfinite(scale))
            self.assertGreaterEqual(scale, 0.25 - 1e-12)
            self.assertLessEqual(scale, 1.0 + 1e-12)
        self.assertAlmostEqual(stable_logistic(1e5), 1.0, places=12)
        self.assertAlmostEqual(stable_logistic(-1e5), 0.0, places=12)

    def test_padded_or_inactive_records_are_excluded_from_moments(self) -> None:
        base = [_obs("permafrost_core", -7.0, 9.0, 1), _obs("permafrost_core", -8.0, 11.0, 2)]
        extra = [
            ThermistorReading(
                section_id="K12-NORTH",
                borehole_id="BH-PAD",
                rod_id="ROD-PAD",
                depth_m=0.0,
                stratum_band="permafrost_core",
                timestamp_s=1005.0,
                temp_c=50.0,
                flux_w_m2=200.0,
                probe_active=False,
                is_padding=True,
                sample_weight=0.0,
            )
        ]
        m_clean = compute_stratum_moments(base)["permafrost_core"]
        m_mixed = compute_stratum_moments(base + extra)["permafrost_core"]
        self.assertEqual(m_clean.count, m_mixed.count)
        self.assertAlmostEqual(m_clean.mean_temp, m_mixed.mean_temp, places=12)
        self.assertAlmostEqual(m_clean.var_temp, m_mixed.var_temp, places=12)

    def test_merge_band_moments_rejects_mismatched_strata(self) -> None:
        m_a = compute_stratum_moments([_obs("active_layer", -3.0, 14.0, 1)])["active_layer"]
        m_b = compute_stratum_moments([_obs("permafrost_core", -8.0, 9.0, 2)])["permafrost_core"]
        with self.assertRaises(ValueError):
            merge_band_moments(m_a, m_b)
