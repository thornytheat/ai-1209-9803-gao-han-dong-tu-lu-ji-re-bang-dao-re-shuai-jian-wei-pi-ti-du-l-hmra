"""SQLite WAL checkpoint ledger with BEGIN IMMEDIATE optimistic concurrency and epoch rollback."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from permafrost_rod.cond_grad_sched.contracts import ConductanceParams
from permafrost_rod.embankment_fold.contracts import CompensatedPair, SectionFoldState

from .contracts import (
    CalibrationRecord,
    CommitResult,
    IdempotencyConflictError,
    OptimisticConcurrencyError,
    RetractionResult,
    RollbackResult,
    SnapshotRecord,
    WindowNotFoundError,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS frost_calibrations ("
    "calibration_epoch INTEGER PRIMARY KEY, conductance_coeff REAL NOT NULL, "
    "bias_offset REAL NOT NULL, step_index INTEGER NOT NULL, season_day INTEGER NOT NULL, "
    "canonical_digest TEXT NOT NULL, status TEXT NOT NULL, created_ts REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS rod_snapshots ("
    "window_id TEXT PRIMARY KEY, calibration_epoch INTEGER NOT NULL, prior_epoch INTEGER NOT NULL, "
    "section_id TEXT NOT NULL, grad_c_primary REAL NOT NULL, grad_c_residual REAL NOT NULL, "
    "grad_b_primary REAL NOT NULL, grad_b_residual REAL NOT NULL, loss_primary REAL NOT NULL, "
    "loss_residual REAL NOT NULL, active_count INTEGER NOT NULL, payload_digest TEXT NOT NULL, "
    "status TEXT NOT NULL, committed_ts REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS retracted_windows ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, window_id TEXT UNIQUE NOT NULL, "
    "retracted_at_epoch INTEGER NOT NULL, new_epoch INTEGER NOT NULL, "
    "reason TEXT NOT NULL, retracted_ts REAL NOT NULL);"
)

_INS_CAL = (
    "INSERT INTO frost_calibrations (calibration_epoch, conductance_coeff, bias_offset, "
    "step_index, season_day, canonical_digest, status, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)

_INS_SNAP = (
    "INSERT INTO rod_snapshots (window_id, calibration_epoch, prior_epoch, section_id, "
    "grad_c_primary, grad_c_residual, grad_b_primary, grad_b_residual, loss_primary, "
    "loss_residual, active_count, payload_digest, status, committed_ts) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'committed', ?)"
)


class SubgradeCheckpointStore:
    """Transactional SQLite WAL store isolating stale accumulators across retractions and rollbacks."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_params: ConductanceParams | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        for pragma in (
            "PRAGMA journal_mode=WAL;",
            "PRAGMA synchronous=NORMAL;",
            "PRAGMA busy_timeout=5000;",
            "PRAGMA foreign_keys=ON;",
        ):
            self._conn.execute(pragma)
        self._conn.executescript(_SCHEMA_SQL)
        self._ensure_genesis_calibration(initial_params or ConductanceParams())

    def _ensure_genesis_calibration(self, params: ConductanceParams) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM frost_calibrations").fetchone()["cnt"]
                if cnt == 0:
                    self._conn.execute(
                        _INS_CAL,
                        (
                            params.calibration_epoch,
                            params.conductance_coeff,
                            params.bias_offset,
                            params.step_index,
                            params.season_day,
                            "genesis",
                            "active",
                            time.time(),
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_cal(self, row: sqlite3.Row) -> CalibrationRecord:
        return CalibrationRecord(
            int(row["calibration_epoch"]),
            float(row["conductance_coeff"]),
            float(row["bias_offset"]),
            int(row["step_index"]),
            int(row["season_day"]),
            str(row["canonical_digest"]),
            str(row["status"]),
            float(row["created_ts"]),
        )

    def _row_to_snap(self, row: sqlite3.Row) -> SnapshotRecord:
        return SnapshotRecord(
            str(row["window_id"]),
            int(row["calibration_epoch"]),
            int(row["prior_epoch"]),
            str(row["section_id"]),
            CompensatedPair(float(row["grad_c_primary"]), float(row["grad_c_residual"])),
            CompensatedPair(float(row["grad_b_primary"]), float(row["grad_b_residual"])),
            CompensatedPair(float(row["loss_primary"]), float(row["loss_residual"])),
            int(row["active_count"]),
            str(row["payload_digest"]),
            str(row["status"]),
            float(row["committed_ts"]),
        )

    def _fetch_active_locked(self) -> CalibrationRecord:
        row = self._conn.execute(
            "SELECT * FROM frost_calibrations WHERE status = 'active' ORDER BY calibration_epoch DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise WindowNotFoundError("No active calibration record in ledger")
        return self._row_to_cal(row)

    def get_active_calibration(self) -> CalibrationRecord:
        with self._lock:
            return self._fetch_active_locked()

    def get_calibration(self, epoch: int) -> CalibrationRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM frost_calibrations WHERE calibration_epoch = ?", (epoch,)
            ).fetchone()
            if row is None:
                raise WindowNotFoundError(f"Calibration epoch {epoch} not found")
            return self._row_to_cal(row)

    def list_retracted_windows(self) -> tuple[dict[str, object], ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT window_id, retracted_at_epoch, new_epoch, reason, retracted_ts "
                "FROM retracted_windows ORDER BY retraction_id ASC"
            ).fetchall()
            return tuple(dict(r) for r in rows)

    def list_snapshots(self) -> tuple[SnapshotRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM rod_snapshots ORDER BY committed_ts ASC, window_id ASC"
            ).fetchall()
            return tuple(self._row_to_snap(r) for r in rows)

    def commit_window(
        self,
        window_id: str,
        expected_epoch: int,
        updated_params: ConductanceParams,
        payload_digest: str,
        aggregate_fold: SectionFoldState,
    ) -> CommitResult:
        """Atomically commit a window update with BEGIN IMMEDIATE and idempotency checks."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM rod_snapshots WHERE window_id = ?", (window_id,)
                ).fetchone()
                if existing is not None:
                    snap = self._row_to_snap(existing)
                    if snap.payload_digest != payload_digest:
                        raise IdempotencyConflictError(
                            f"window_id '{window_id}' already committed with different digest"
                        )
                    cal = self._row_to_cal(
                        self._conn.execute(
                            "SELECT * FROM frost_calibrations WHERE calibration_epoch = ?",
                            (snap.calibration_epoch,),
                        ).fetchone()
                    )
                    self._conn.execute("COMMIT")
                    return CommitResult(window_id, cal, True, snap)

                active = self._fetch_active_locked()
                if expected_epoch != active.calibration_epoch:
                    raise OptimisticConcurrencyError(
                        f"expected_epoch={expected_epoch} conflicts with active_epoch={active.calibration_epoch}"
                    )
                new_epoch = active.calibration_epoch + 1
                self._conn.execute(
                    "UPDATE frost_calibrations SET status = 'superseded' WHERE calibration_epoch = ?",
                    (active.calibration_epoch,),
                )
                self._conn.execute(
                    _INS_CAL,
                    (
                        new_epoch,
                        updated_params.conductance_coeff,
                        updated_params.bias_offset,
                        updated_params.step_index,
                        updated_params.season_day,
                        payload_digest,
                        "active",
                        now,
                    ),
                )
                self._conn.execute(
                    _INS_SNAP,
                    (
                        window_id,
                        new_epoch,
                        active.calibration_epoch,
                        aggregate_fold.section_id,
                        aggregate_fold.grad_c.primary,
                        aggregate_fold.grad_c.residual,
                        aggregate_fold.grad_b.primary,
                        aggregate_fold.grad_b.residual,
                        aggregate_fold.loss_sum.primary,
                        aggregate_fold.loss_sum.residual,
                        aggregate_fold.active_count,
                        payload_digest,
                        now,
                    ),
                )
                cal = self._row_to_cal(
                    self._conn.execute(
                        "SELECT * FROM frost_calibrations WHERE calibration_epoch = ?", (new_epoch,)
                    ).fetchone()
                )
                snap = self._row_to_snap(
                    self._conn.execute(
                        "SELECT * FROM rod_snapshots WHERE window_id = ?", (window_id,)
                    ).fetchone()
                )
                self._conn.execute("COMMIT")
                return CommitResult(window_id, cal, False, snap)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_window(self, window_id: str, reason: str = "late_borehole_fault") -> RetractionResult:
        """Retract a committed window and advance calibration_epoch to fence stale accumulators."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                snap_row = self._conn.execute(
                    "SELECT * FROM rod_snapshots WHERE window_id = ?", (window_id,)
                ).fetchone()
                if snap_row is None:
                    raise WindowNotFoundError(f"Window '{window_id}' not found")
                snap = self._row_to_snap(snap_row)
                if snap.status == "retracted":
                    raise OptimisticConcurrencyError(f"Window '{window_id}' is already retracted")

                active = self._fetch_active_locked()
                prior_row = self._conn.execute(
                    "SELECT * FROM frost_calibrations WHERE calibration_epoch = ?", (snap.prior_epoch,)
                ).fetchone()
                if prior_row is None:
                    raise WindowNotFoundError(f"Prior epoch {snap.prior_epoch} missing for '{window_id}'")
                prior = self._row_to_cal(prior_row)

                new_epoch = active.calibration_epoch + 1
                self._conn.execute(
                    "UPDATE frost_calibrations SET status = 'superseded' WHERE calibration_epoch = ?",
                    (active.calibration_epoch,),
                )
                self._conn.execute("UPDATE rod_snapshots SET status = 'retracted' WHERE window_id = ?", (window_id,))
                self._conn.execute(
                    "INSERT INTO retracted_windows (window_id, retracted_at_epoch, new_epoch, reason, retracted_ts) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (window_id, active.calibration_epoch, new_epoch, reason, now),
                )
                self._conn.execute(
                    _INS_CAL,
                    (
                        new_epoch,
                        prior.conductance_coeff,
                        prior.bias_offset,
                        prior.step_index,
                        prior.season_day,
                        f"retract:{window_id}",
                        "active",
                        now,
                    ),
                )
                new_cal = self._row_to_cal(
                    self._conn.execute(
                        "SELECT * FROM frost_calibrations WHERE calibration_epoch = ?", (new_epoch,)
                    ).fetchone()
                )
                updated_snap = self._row_to_snap(
                    self._conn.execute(
                        "SELECT * FROM rod_snapshots WHERE window_id = ?", (window_id,)
                    ).fetchone()
                )
                self._conn.execute("COMMIT")
                return RetractionResult(window_id, active.calibration_epoch, new_cal, updated_snap, reason)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_epoch(self, target_epoch: int, reason: str = "operator_rollback") -> RollbackResult:
        """Restore parameters from target_epoch under a strictly higher fenced epoch."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target_row = self._conn.execute(
                    "SELECT * FROM frost_calibrations WHERE calibration_epoch = ?", (target_epoch,)
                ).fetchone()
                if target_row is None:
                    raise WindowNotFoundError(f"Target calibration epoch {target_epoch} not found")
                target = self._row_to_cal(target_row)
                active = self._fetch_active_locked()

                affected = tuple(
                    str(r["window_id"])
                    for r in self._conn.execute(
                        "SELECT window_id FROM rod_snapshots WHERE calibration_epoch > ? AND status = 'committed' "
                        "ORDER BY calibration_epoch ASC",
                        (target_epoch,),
                    ).fetchall()
                )
                self._conn.execute(
                    "UPDATE rod_snapshots SET status = 'rolled_back' "
                    "WHERE calibration_epoch > ? AND status = 'committed'",
                    (target_epoch,),
                )
                self._conn.execute(
                    "UPDATE frost_calibrations SET status = 'rolled_back' WHERE calibration_epoch = ?",
                    (active.calibration_epoch,),
                )
                new_epoch = active.calibration_epoch + 1
                self._conn.execute(
                    _INS_CAL,
                    (
                        new_epoch,
                        target.conductance_coeff,
                        target.bias_offset,
                        target.step_index,
                        target.season_day,
                        f"rollback:{target_epoch}",
                        "active",
                        now,
                    ),
                )
                new_cal = self._row_to_cal(
                    self._conn.execute(
                        "SELECT * FROM frost_calibrations WHERE calibration_epoch = ?", (new_epoch,)
                    ).fetchone()
                )
                self._conn.execute("COMMIT")
                return RollbackResult(target_epoch, active.calibration_epoch, new_cal, affected, reason)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def summarize_status(self) -> dict[str, object]:
        """Return structured ledger diagnostics for status endpoints and CLI output."""
        with self._lock:
            active = self._fetch_active_locked()
            counts = self._conn.execute(
                "SELECT SUM(CASE WHEN status = 'committed' THEN 1 ELSE 0 END) AS committed, "
                "SUM(CASE WHEN status = 'retracted' THEN 1 ELSE 0 END) AS retracted, "
                "SUM(CASE WHEN status = 'rolled_back' THEN 1 ELSE 0 END) AS rolled_back "
                "FROM rod_snapshots"
            ).fetchone()
            epoch_total = self._conn.execute("SELECT COUNT(*) AS cnt FROM frost_calibrations").fetchone()["cnt"]
            return {
                "active_epoch": active.calibration_epoch,
                "conductance_coeff": round(active.conductance_coeff, 10),
                "bias_offset": round(active.bias_offset, 10),
                "step_index": active.step_index,
                "season_day": active.season_day,
                "canonical_digest": active.canonical_digest,
                "total_calibration_epochs": int(epoch_total),
                "committed_windows": int(counts["committed"] or 0),
                "retracted_windows": int(counts["retracted"] or 0),
                "rolled_back_windows": int(counts["rolled_back"] or 0),
            }
