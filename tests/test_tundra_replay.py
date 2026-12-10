"""Tests for multi-mode batch invariance parity suite, fault replay, and linear-memory probe."""

from __future__ import annotations

import unittest

from permafrost_rod.tundra_replay.service import (
    TundraReplayVerifier,
    generate_synthetic_array,
)


class TestTundraReplay(unittest.TestCase):
    def test_six_mode_parity_suite_matches_within_tolerance(self) -> None:
        verifier = TundraReplayVerifier()
        dataset = generate_synthetic_array(36, seed=9803, include_thaw_outlier=True)
        report = verifier.run_parity_suite(dataset, tolerance=1e-11)
        self.assertTrue(report.all_invariant)
        self.assertEqual(len(report.modes), 6)
        self.assertLessEqual(report.max_conductance_diff, 1e-11)
        self.assertLessEqual(report.max_bias_diff, 1e-11)
        self.assertLessEqual(report.max_loss_diff, 1e-11)
        self.assertLessEqual(report.max_weight_diff, 1e-11)

    def test_fault_replay_verifies_cross_module_epoch_fencing_and_retraction(self) -> None:
        verifier = TundraReplayVerifier()
        dataset = generate_synthetic_array(30, seed=42)
        report = verifier.run_fault_replay(dataset)
        self.assertTrue(report.all_fault_guards_passed)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.stale_scheduler_rejected)
        self.assertTrue(report.stale_arbiter_rejected)
        self.assertTrue(report.stale_ledger_rejected)
        self.assertLessEqual(report.retraction_cancellation_error, 1e-12)
        self.assertTrue(report.rollback_restored_params_match)
        self.assertGreater(report.rollback_fenced_epoch, report.retraction_fenced_epoch)

    def test_linear_memory_probe_stays_bounded(self) -> None:
        verifier = TundraReplayVerifier()
        mem = verifier.probe_linear_memory(scales=(60, 180, 360))
        self.assertEqual(len(mem.points), 3)
        self.assertTrue(mem.linear_bounded)
        self.assertGreater(mem.points[-1].peak_kb, 0.0)

    def test_synthetic_array_generator_is_deterministic(self) -> None:
        a = generate_synthetic_array(24, seed=101, include_thaw_outlier=True)
        b = generate_synthetic_array(24, seed=101, include_thaw_outlier=True)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 27)

    def test_parity_suite_isolates_thaw_outlier_across_all_modes(self) -> None:
        verifier = TundraReplayVerifier()
        dataset = generate_synthetic_array(27, seed=77, include_thaw_outlier=True)
        report = verifier.run_parity_suite(dataset)
        self.assertTrue(report.all_invariant)
        for mode in report.modes:
            self.assertEqual(mode.section_weights.get("K12-THAW-OUTLIER"), 0.0)

    def test_parity_suite_preserves_canonical_digest_under_padding_and_shuffling(self) -> None:
        verifier = TundraReplayVerifier()
        dataset = generate_synthetic_array(18, seed=55)
        report = verifier.run_parity_suite(dataset)
        digests = {m.canonical_digest for m in report.modes}
        self.assertEqual(len(digests), 1)
