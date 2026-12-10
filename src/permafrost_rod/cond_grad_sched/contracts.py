"""Data contracts for conductance-decay gradient accumulation and seasonal LR scheduling."""

from __future__ import annotations

from dataclasses import dataclass

from permafrost_rod.embankment_fold.contracts import CompensatedPair


class CalibrationEpochMismatchError(RuntimeError):
    """Raised when a stale micro-batch attempts to update an advanced calibration epoch."""


@dataclass(frozen=True, slots=True)
class ConductanceParams:
    """Estimated thermosyphon thermal conductance model parameters at a calibration epoch."""

    conductance_coeff: float = 0.90
    bias_offset: float = 0.0
    calibration_epoch: int = 1
    step_index: int = 0
    season_day: int = 1


@dataclass(frozen=True, slots=True)
class ScheduleConfig:
    """Hyperparameters for seasonal decay LR, L2 gradient clipping, and parameter bounds."""

    base_lr: float = 0.045
    min_lr: float = 0.004
    decay_half_life_days: float = 90.0
    freeze_cycle_days: float = 180.0
    max_grad_norm: float = 1.5
    min_conductance: float = 0.15
    max_conductance: float = 1.60
    min_bias: float = -0.80
    max_bias: float = 0.80


@dataclass(frozen=True, slots=True)
class MicroBatchAccumState:
    """Unnormalized compensated micro-batch accumulator fenced by calibration_epoch."""

    calibration_epoch: int
    accumulated_micro_batches: int = 0
    total_active_samples: int = 0
    grad_c: CompensatedPair = CompensatedPair()
    grad_b: CompensatedPair = CompensatedPair()
    loss_sum: CompensatedPair = CompensatedPair()
    weight_sum: CompensatedPair = CompensatedPair()


@dataclass(frozen=True, slots=True)
class StepOutcome:
    """Result of committing an accumulated micro-batch gradient step."""

    previous_params: ConductanceParams
    updated_params: ConductanceParams
    learning_rate: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    mean_grad_c: float
    mean_grad_b: float
    mean_loss: float
    total_active_samples: int
    accumulated_micro_batches: int
