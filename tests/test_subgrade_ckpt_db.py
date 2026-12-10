"""Tests for SQLite WAL checkpoint ledger, BEGIN IMMEDIATE concurrency, retraction, and rollback."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from permafrost_rod.cond_grad_sched.contracts import ConductanceParams
from permafrost_rod.embankment_fold.contracts import CompensatedPair, SectionFoldState
from permafrost_rod.subgrade_ckpt_db.contracts import (
    IdempotencyConflictError,
    OptimisticConcurrencyError,
    WindowNotFoundError,
)
from permafrost_rod.subgrade_ckpt_db.service import SubgradeCheckpointStore


def _fold(section_id: str = "ALL", gc: float = 0.2, gb: float = 0.05, count: int = 8) -> SectionFoldState:
    return SectionFoldState(
        section_id=section_id,
        grad_c=CompensatedPair(gc, 1e-12),
        grad_b=CompensatedPair(gb, -1e-12),
        loss_sum=CompensatedPair(0.15, 0.0),
        weight_sum=CompensatedPair(float(count), 0.0),
        temp_sum=CompensatedPair(-32.0, 0.0),
        active_count=count,
        canonical_digest="fold-digest-001",
        entry_count=count,
    )


class TestSubgradeCkptDb(unittest.TestCase):
    def test_wal_mode_enabled_on_file_backed_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "subgrade.sqlite3"
            store = SubgradeCheckpointStore(db_path)
            try:
                conn = sqlite3.connect(str(db_path))
                try:
                    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                    self.assertEqual(str(mode).lower(), "wal")
                finally:
                    conn.close()
            finally:
                store.close()

    def test_idempotent_window_commit_and_digest_conflict_detection(self) -> None:
        store = SubgradeCheckpointStore(":memory:")
        try:
            updated = ConductanceParams(conductance_coeff=0.88, bias_offset=-0.01, calibration_epoch=2, step_index=1, season_day=40)
            c1 = store.commit_window("win-01", expected_epoch=1, updated_params=updated, payload_digest="dig-aaa", aggregate_fold=_fold())
            self.assertFalse(c1.idempotent_replay)
            self.assertEqual(c1.calibration.calibration_epoch, 2)

            c_replay = store.commit_window("win-01", expected_epoch=1, updated_params=updated, payload_digest="dig-aaa", aggregate_fold=_fold())
            self.assertTrue(c_replay.idempotent_replay)
            self.assertEqual(c_replay.calibration.calibration_epoch, 2)

            with self.assertRaises(IdempotencyConflictError):
                store.commit_window("win-01", expected_epoch=2, updated_params=updated, payload_digest="dig-DIFFERENT", aggregate_fold=_fold())
        finally:
            store.close()

    def test_optimistic_concurrency_rejects_stale_expected_epoch(self) -> None:
        store = SubgradeCheckpointStore(":memory:")
        try:
            p2 = ConductanceParams(conductance_coeff=0.87, bias_offset=0.01, calibration_epoch=2, step_index=1, season_day=41)
            store.commit_window("win-a", expected_epoch=1, updated_params=p2, payload_digest="dig-a", aggregate_fold=_fold())
            with self.assertRaises(OptimisticConcurrencyError):
                store.commit_window("win-b", expected_epoch=1, updated_params=p2, payload_digest="dig-b", aggregate_fold=_fold())
        finally:
            store.close()

    def test_late_borehole_retraction_restores_prior_params_and_bumps_fence(self) -> None:
        store = SubgradeCheckpointStore(":memory:")
        try:
            p2 = ConductanceParams(conductance_coeff=0.86, bias_offset=-0.02, calibration_epoch=2, step_index=1, season_day=42)
            p3 = ConductanceParams(conductance_coeff=0.81, bias_offset=-0.05, calibration_epoch=3, step_index=2, season_day=43)
            store.commit_window("win-1", expected_epoch=1, updated_params=p2, payload_digest="d1", aggregate_fold=_fold())
            store.commit_window("win-2", expected_epoch=2, updated_params=p3, payload_digest="d2", aggregate_fold=_fold())

            res = store.retract_window("win-2", reason="late_broken_thermistor")
            self.assertEqual(res.new_calibration.calibration_epoch, 4)
            self.assertAlmostEqual(res.new_calibration.conductance_coeff, 0.86, places=12)
            self.assertEqual(len(store.list_retracted_windows()), 1)
            with self.assertRaises(OptimisticConcurrencyError):
                store.retract_window("win-2", reason="duplicate")
        finally:
            store.close()

    def test_rollback_to_epoch_fences_stale_downstream_workers(self) -> None:
        store = SubgradeCheckpointStore(":memory:")
        try:
            genesis = store.get_active_calibration()
            p2 = ConductanceParams(conductance_coeff=0.85, bias_offset=-0.03, calibration_epoch=2, step_index=1, season_day=44)
            p3 = ConductanceParams(conductance_coeff=0.79, bias_offset=-0.06, calibration_epoch=3, step_index=2, season_day=45)
            store.commit_window("win-1", expected_epoch=1, updated_params=p2, payload_digest="d1", aggregate_fold=_fold())
            store.commit_window("win-2", expected_epoch=2, updated_params=p3, payload_digest="d2", aggregate_fold=_fold())

            rb = store.rollback_to_epoch(1, reason="seasonal_recalibration")
            self.assertEqual(rb.new_calibration.calibration_epoch, 4)
            self.assertAlmostEqual(rb.new_calibration.conductance_coeff, genesis.conductance_coeff, places=12)
            self.assertEqual(rb.rolled_back_windows, ("win-1", "win-2"))

            # Stale epoch=3 commit must now be rejected after rollback bumped fence to 4.
            with self.assertRaises(OptimisticConcurrencyError):
                store.commit_window("win-stale", expected_epoch=3, updated_params=p3, payload_digest="d3", aggregate_fold=_fold())
        finally:
            store.close()

    def test_missing_window_or_epoch_raises_not_found(self) -> None:
        store = SubgradeCheckpointStore(":memory:")
        try:
            with self.assertRaises(WindowNotFoundError):
                store.retract_window("win-missing")
            with self.assertRaises(WindowNotFoundError):
                store.rollback_to_epoch(999)
            summary = store.summarize_status()
            self.assertEqual(summary["active_epoch"], 1)
            self.assertEqual(summary["committed_windows"], 0)
        finally:
            store.close()
