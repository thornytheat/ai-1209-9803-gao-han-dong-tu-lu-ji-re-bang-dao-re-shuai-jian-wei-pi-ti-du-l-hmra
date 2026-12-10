"""Tests for thaw-bulb outlier attenuation, quarantine gating, and extreme-logit normalization."""

from __future__ import annotations

import math
import unittest

from permafrost_rod.embankment_fold.contracts import SectionDelta
from permafrost_rod.embankment_fold.service import EmbankmentFolder
from permafrost_rod.thaw_guard_arbiter.contracts import (
    ArbiterPolicy,
    SectionHealthSignal,
)
from permafrost_rod.thaw_guard_arbiter.service import (
    ThawGuardArbiter,
    build_health_signals,
    safe_normalized_weights,
)


def _signal(
    section_id: str,
    epoch: int = 3,
    logit: float = -0.2,
    loss: float = 0.05,
    thaw_idx: float = 0.12,
    temp_c: float = -4.2,
    active_count: int = 10,
) -> SectionHealthSignal:
    return SectionHealthSignal(
        section_id=section_id,
        calibration_epoch=epoch,
        raw_anomaly_logit=logit,
        residual_loss=loss,
        active_count=active_count,
        thaw_bulb_index=thaw_idx,
        mean_temp_c=temp_c,
    )


class TestThawGuardArbiter(unittest.TestCase):
    def test_extreme_logits_normalize_without_overflow_or_underflow(self) -> None:
        high_weights = safe_normalized_weights([10000.0, 10001.0, 9999.0], temperature=1.0)
        low_weights = safe_normalized_weights([-10000.0, -9999.0, -10001.0], temperature=1.0)
        for weights in (high_weights, low_weights):
            self.assertEqual(len(weights), 3)
            self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights))
            self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertAlmostEqual(high_weights[1], low_weights[1], places=12)

    def test_severe_thaw_bulb_outlier_section_is_quarantined(self) -> None:
        arbiter = ThawGuardArbiter()
        signals = [
            _signal("K48-CREST", loss=0.04, thaw_idx=0.10, temp_c=-5.0),
            _signal("K48-SLOPE", loss=0.05, thaw_idx=0.14, temp_c=-4.1),
            _signal("K48-THAW", loss=4.20, thaw_idx=1.95, temp_c=1.6),
        ]
        verdict = arbiter.evaluate(signals, ArbiterPolicy(expected_epoch=3))
        self.assertIn("K48-THAW", verdict.quarantined_sections)
        self.assertEqual(verdict.section_weights["K48-THAW"], 0.0)
        self.assertAlmostEqual(verdict.weight_sum, 1.0, places=12)
        self.assertGreater(verdict.section_weights["K48-CREST"], 0.0)

    def test_moderate_thaw_bulb_section_is_attenuated_not_quarantined(self) -> None:
        arbiter = ThawGuardArbiter()
        signals = [
            _signal("K48-A", logit=-0.1, loss=0.04, thaw_idx=0.10, temp_c=-4.8),
            _signal("K48-B", logit=-0.1, loss=0.09, thaw_idx=0.80, temp_c=-1.1),
        ]
        verdict = arbiter.evaluate(signals, ArbiterPolicy(expected_epoch=3))
        self.assertIn("K48-B", verdict.attenuated_sections)
        self.assertNotIn("K48-B", verdict.quarantined_sections)
        self.assertLess(verdict.section_weights["K48-B"], verdict.section_weights["K48-A"])
        self.assertAlmostEqual(verdict.weight_sum, 1.0, places=12)

    def test_stale_calibration_epoch_signals_are_rejected(self) -> None:
        arbiter = ThawGuardArbiter()
        signals = [
            _signal("K48-FRESH", epoch=5, thaw_idx=0.12),
            _signal("K48-STALE", epoch=4, thaw_idx=0.10),
        ]
        verdict = arbiter.evaluate(signals, ArbiterPolicy(expected_epoch=5))
        self.assertEqual(verdict.rejected_stale_sections, ("K48-STALE",))
        self.assertEqual(verdict.section_weights["K48-STALE"], 0.0)
        self.assertAlmostEqual(verdict.section_weights["K48-FRESH"], 1.0, places=12)

    def test_verdict_is_order_invariant_to_input_signal_permutation(self) -> None:
        arbiter = ThawGuardArbiter()
        signals = [
            _signal("K12-A", logit=-0.2, loss=0.03, thaw_idx=0.15),
            _signal("K12-B", logit=-0.5, loss=0.07, thaw_idx=0.55),
            _signal("K12-C", logit=-0.1, loss=0.02, thaw_idx=0.10),
        ]
        v1 = arbiter.evaluate(signals, ArbiterPolicy(expected_epoch=3))
        v2 = arbiter.evaluate(list(reversed(signals)), ArbiterPolicy(expected_epoch=3))
        self.assertEqual(v1.decisions, v2.decisions)
        self.assertEqual(v1.section_weights, v2.section_weights)

    def test_build_health_signals_from_folded_sections(self) -> None:
        folder = EmbankmentFolder()
        deltas = [
            SectionDelta("K12-A", "BH-01", "ROD-01", 15000, "w1", 0.1, 0.05, 0.03, 1.0, -5.0),
            SectionDelta("K12-B", "BH-02", "ROD-02", 15000, "w1", 0.9, 0.30, 1.20, 1.0, 0.8),
        ]
        folds = folder.fold_deltas(deltas)
        signals = build_health_signals(folds, calibration_epoch=2)
        self.assertEqual([s.section_id for s in signals], ["K12-A", "K12-B"])
        self.assertGreater(signals[1].thaw_bulb_index, signals[0].thaw_bulb_index)
