"""Public facade for SQLite WAL checkpoint ledger, idempotency, retraction, and rollback."""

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
from .service import SubgradeCheckpointStore

__all__ = [
    "CalibrationRecord",
    "SnapshotRecord",
    "CommitResult",
    "RetractionResult",
    "RollbackResult",
    "OptimisticConcurrencyError",
    "IdempotencyConflictError",
    "WindowNotFoundError",
    "SubgradeCheckpointStore",
]
