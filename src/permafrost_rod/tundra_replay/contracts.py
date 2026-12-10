"""Data contracts for multi-mode invariance verification and memory scaling probes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModeEvaluation:
    """Computed evaluation signature for one batch-partitioning execution mode."""

    mode: str
    active_count: int
    conductance_coeff: float
    bias_offset: float
    mean_loss: float
    section_weights: dict[str, float]
    canonical_digest: str


@dataclass(frozen=True, slots=True)
class ParitySuiteReport:
    """Comparison across single/micro/full/shuffled/sharded/padded execution modes."""

    baseline_mode: str
    tolerance: float
    all_invariant: bool
    max_conductance_diff: float
    max_bias_diff: float
    max_loss_diff: float
    max_weight_diff: float
    modes: tuple[ModeEvaluation, ...]


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    """End-to-end fault injection verification for epochs, idempotency, retraction, and rollback."""

    idempotent_replay_verified: bool
    stale_scheduler_rejected: bool
    stale_arbiter_rejected: bool
    stale_ledger_rejected: bool
    retraction_cancellation_error: float
    retraction_fenced_epoch: int
    rollback_restored_params_match: bool
    rollback_fenced_epoch: int
    all_fault_guards_passed: bool


@dataclass(frozen=True, slots=True)
class MemoryProbePoint:
    """Single tracemalloc peak measurement at a given borehole sample scale."""

    item_count: int
    peak_kb: float
    bytes_per_item: float
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class MemoryProbeReport:
    """Linear memory growth verification across increasing array sizes."""

    points: tuple[MemoryProbePoint, ...]
    max_bytes_per_item: float
    growth_ratio: float
    linear_bounded: bool
