"""Tests for micro-batch conductance gradient accumulation, L2 clipping, and epoch fencing."""

from __future__ import annotations

import math
import unittest

from permafrost_rod.cond_grad_sched.contracts import (
    CalibrationEpochMismatchError,
    ConductanceParams,
    ScheduleConfig,
)
from permafrost_rod.cond_grad_sched.service import (
    ConductanceGradientScheduler,
    clip_gradient_l2,
    seasonal_learning_rate,
)
from permafrost_rod.embankment_fold.contracts import SectionDelta
from permafrost_rod.embankment_fold.service import EmbankmentFolder


def _make_deltas(count: int) -> list[SectionDelta]:
    return [
        SectionDelta(
            section_id="K12-NORTH" if i % 2 == 0 else "K12-SOUTH",
            borehole_id=f"BH-{i:02d}",
            rod_id=f"ROD-{i:02d}",
            depth_key=15000 + i * 100,
            window_id="win-sched",
            grad_conductance=0.4 + 0.07 * i,
            grad_bias=-0.15 + 0.03 * i,
            loss_contrib=0.12 + 0.02 * i,
            weight_contrib=0.8 + 0.05 * (i % 3),
            temp_c=-4.0 - 0.1 * i,
        )
        for i in range(count)
    ]


class TestCondGradSched(unittest.TestCase):
    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        folder = EmbankmentFolder()
        scheduler = ConductanceGradientScheduler(ScheduleConfig(max_grad_norm=0.8))
        params = ConductanceParams(conductance_coeff=0.92, bias_offset=-0.02, calibration_epoch=2)
        deltas = _make_deltas(12)

        full_table = folder.fold_deltas(deltas)
        acc_full = scheduler.accumulate_table(
            scheduler.begin_window(2),
            full_table,
            batch_epoch=2,
        )
        out_full = scheduler.commit_step(params, acc_full, season_day=45)

        acc_micro = scheduler.begin_window(2)
        for idx in range(0, len(deltas), 1):
            t_single = folder.fold_deltas(deltas[idx : idx + 1])
            acc_micro = scheduler.accumulate_table(acc_micro, t_single, batch_epoch=2)
        out_micro = scheduler.commit_step(params, acc_micro, season_day=45)

        self.assertAlmostEqual(
            out_micro.updated_params.conductance_coeff,
            out_full.updated_params.conductance_coeff,
            places=13,
        )
        self.assertAlmostEqual(
            out_micro.updated_params.bias_offset,
            out_full.updated_params.bias_offset,
            places=13,
        )
        self.assertEqual(out_micro.was_clipped, out_full.was_clipped)

    def test_l2_clipping_bounds_large_and_extreme_gradients(self) -> None:
        gc, gb, raw_norm, clipped_norm, clipped = clip_gradient_l2(30.0, 40.0, max_norm=2.5)
        self.assertTrue(clipped)
        self.assertAlmostEqual(raw_norm, 50.0, places=9)
        self.assertAlmostEqual(clipped_norm, 2.5, places=9)
        self.assertAlmostEqual(math.hypot(gc, gb), 2.5, places=9)

        gc_ext, gb_ext, _, _, clipped_ext = clip_gradient_l2(1e200, 1e200, max_norm=1.0)
        self.assertTrue(clipped_ext)
        self.assertTrue(math.isfinite(gc_ext) and math.isfinite(gb_ext))
        self.assertAlmostEqual(math.hypot(gc_ext, gb_ext), 1.0, places=9)

    def test_seasonal_learning_rate_decays_monotonically_within_bounds(self) -> None:
        cfg = ScheduleConfig(base_lr=0.05, min_lr=0.005)
        lr_early = seasonal_learning_rate(season_day=5, step_index=0, config=cfg)
        lr_mid = seasonal_learning_rate(season_day=60, step_index=5, config=cfg)
        lr_late = seasonal_learning_rate(season_day=180, step_index=20, config=cfg)
        self.assertGreater(lr_early, lr_mid)
        self.assertGreaterEqual(lr_mid, lr_late)
        self.assertGreaterEqual(lr_late, cfg.min_lr)
        self.assertLessEqual(lr_early, cfg.base_lr)

    def test_calibration_epoch_fence_blocks_stale_micro_batch(self) -> None:
        folder = EmbankmentFolder()
        scheduler = ConductanceGradientScheduler()
        state = scheduler.begin_window(calibration_epoch=5)
        table = folder.fold_deltas(_make_deltas(2))
        with self.assertRaises(CalibrationEpochMismatchError):
            scheduler.accumulate_table(state, table, batch_epoch=4)

    def test_commit_rejects_mismatched_accumulator_epoch(self) -> None:
        scheduler = ConductanceGradientScheduler()
        params = ConductanceParams(calibration_epoch=3)
        stale_acc = scheduler.begin_window(calibration_epoch=2)
        with self.assertRaises(CalibrationEpochMismatchError):
            scheduler.commit_step(params, stale_acc, season_day=20)

    def test_zero_active_samples_preserves_params_safely(self) -> None:
        scheduler = ConductanceGradientScheduler()
        params = ConductanceParams(conductance_coeff=0.87, bias_offset=0.03, calibration_epoch=1)
        empty_acc = scheduler.begin_window(1)
        out = scheduler.commit_step(params, empty_acc, season_day=25)
        self.assertEqual(out.updated_params.conductance_coeff, params.conductance_coeff)
        self.assertEqual(out.updated_params.bias_offset, params.bias_offset)
        self.assertEqual(out.updated_params.calibration_epoch, 2)
