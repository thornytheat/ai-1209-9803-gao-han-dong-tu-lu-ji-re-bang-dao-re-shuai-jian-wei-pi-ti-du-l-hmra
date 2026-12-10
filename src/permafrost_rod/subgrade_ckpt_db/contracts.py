"""Data contracts for SQLite WAL calibration ledger and versioned rollback."""

from __future__ import annotations

from dataclasses import dataclass

from permafrost_rod.cond_grad_sched.contracts import ConductanceParams
from permafrost_rod.embankment_fold.contracts import CompensatedPair


class OptimisticConcurrencyError(RuntimeError):
    """Raised when expected_epoch does not match the active ledger calibration_epoch."""


class IdempotencyConflictError(ValueError):
    """Raised when an existing window_id is resubmitted with a different payload digest."""


class WindowNotFoundError(KeyError):
    """Raised when a requested window_id or target_epoch does not exist in the ledger."""


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    """Persisted calibration epoch entry from frost_calibrations."""

    calibration_epoch: int
    conductance_coeff: float
    bias_offset: float
    step_index: int
    season_day: int
    canonical_digest: str
    status: str
    created_ts: float

    def to_params(self) -> ConductanceParams:
        return ConductanceParams(
            conductance_coeff=self.conductance_coeff,
            bias_offset=self.bias_offset,
            calibration_epoch=self.calibration_epoch,
            step_index=self.step_index,
            season_day=self.season_day,
        )


@dataclass(frozen=True, slots=True)
class SnapshotRecord:
    """Persisted window gradient snapshot from rod_snapshots."""

    window_id: str
    calibration_epoch: int
    prior_epoch: int
    section_id: str
    grad_c: CompensatedPair
    grad_b: CompensatedPair
    loss_sum: CompensatedPair
    active_count: int
    payload_digest: str
    status: str
    committed_ts: float


@dataclass(frozen=True, slots=True)
class CommitResult:
    """Outcome of committing a calibration window into SQLite WAL storage."""

    window_id: str
    calibration: CalibrationRecord
    idempotent_replay: bool
    snapshot: SnapshotRecord


@dataclass(frozen=True, slots=True)
class RetractionResult:
    """Outcome of retracting a late or faulty borehole window with epoch fence advancement."""

    window_id: str
    retracted_at_epoch: int
    new_calibration: CalibrationRecord
    retracted_snapshot: SnapshotRecord
    reason: str


@dataclass(frozen=True, slots=True)
class RollbackResult:
    """Outcome of rolling back calibration parameters under a strictly higher fenced epoch."""

    restored_from_epoch: int
    previous_active_epoch: int
    new_calibration: CalibrationRecord
    rolled_back_windows: tuple[str, ...]
    reason: str
