"""Micro-batch conductance gradient accumulation, L2 clipping, seasonal decay, and epoch fencing."""

from __future__ import annotations

import math
from typing import Mapping

from permafrost_rod.embankment_fold.contracts import CompensatedPair, SectionFoldState
from permafrost_rod.embankment_fold.service import add_float_to_pair, merge_pairs

from .contracts import (
    CalibrationEpochMismatchError,
    ConductanceParams,
    MicroBatchAccumState,
    ScheduleConfig,
    StepOutcome,
)


def seasonal_learning_rate(season_day: int, step_index: int, config: ScheduleConfig) -> float:
    """Compute freeze-season decayed learning rate bounded within [min_lr, base_lr]."""
    day = max(0, season_day)
    step = max(0, step_index)
    half_life = max(config.decay_half_life_days, 1.0)
    cycle = max(config.freeze_cycle_days, 1.0)

    exp_factor = math.pow(0.5, day / half_life)
    phase = min(day, cycle) / cycle
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * phase))
    step_damping = 1.0 / (1.0 + 0.05 * step)

    blended = config.base_lr * (0.65 * exp_factor + 0.35 * cosine_factor) * step_damping
    return min(config.base_lr, max(config.min_lr, blended))


def clip_gradient_l2(
    grad_c: float,
    grad_b: float,
    max_norm: float,
) -> tuple[float, float, float, float, bool]:
    """Overflow-safe L2 norm clipping via math.hypot."""
    if not (math.isfinite(grad_c) and math.isfinite(grad_b)):
        return 0.0, 0.0, 0.0, 0.0, True
    raw_norm = math.hypot(grad_c, grad_b)
    cap = max(max_norm, 1e-9)
    if raw_norm <= cap or raw_norm == 0.0:
        return grad_c, grad_b, raw_norm, raw_norm, False
    scale = cap / raw_norm
    clipped_c = grad_c * scale
    clipped_b = grad_b * scale
    clipped_norm = math.hypot(clipped_c, clipped_b)
    return clipped_c, clipped_b, raw_norm, clipped_norm, True


def _scale_pair(pair: CompensatedPair, factor: float) -> CompensatedPair:
    scaled = add_float_to_pair(CompensatedPair(), pair.primary * factor)
    return add_float_to_pair(scaled, pair.residual * factor)


class ConductanceGradientScheduler:
    """Fenced micro-batch gradient accumulator guaranteeing batch-size-invariant parameter steps."""

    def __init__(self, config: ScheduleConfig | None = None) -> None:
        self._config = config or ScheduleConfig()

    @property
    def config(self) -> ScheduleConfig:
        return self._config

    def begin_window(self, calibration_epoch: int) -> MicroBatchAccumState:
        """Create a fresh zeroed accumulator fenced to calibration_epoch."""
        if calibration_epoch < 1:
            raise ValueError("calibration_epoch must be >= 1")
        return MicroBatchAccumState(calibration_epoch=calibration_epoch)

    def assert_epoch(self, state: MicroBatchAccumState, batch_epoch: int) -> None:
        """Reject any micro-batch whose epoch does not match the active fence."""
        if batch_epoch != state.calibration_epoch:
            raise CalibrationEpochMismatchError(
                f"Stale or mismatched calibration_epoch={batch_epoch}; "
                f"active accumulator requires epoch={state.calibration_epoch}"
            )

    def accumulate_section_fold(
        self,
        state: MicroBatchAccumState,
        fold: SectionFoldState,
        batch_epoch: int,
        section_weight: float = 1.0,
    ) -> MicroBatchAccumState:
        """Accumulate one section fold into unnormalized micro-batch gradient buffers."""
        self.assert_epoch(state, batch_epoch)
        if fold.active_count <= 0 or section_weight <= 0.0 or not math.isfinite(section_weight):
            return MicroBatchAccumState(
                calibration_epoch=state.calibration_epoch,
                accumulated_micro_batches=state.accumulated_micro_batches + 1,
                total_active_samples=state.total_active_samples,
                grad_c=state.grad_c,
                grad_b=state.grad_b,
                loss_sum=state.loss_sum,
                weight_sum=state.weight_sum,
            )

        scaled_gc = _scale_pair(fold.grad_c, section_weight)
        scaled_gb = _scale_pair(fold.grad_b, section_weight)
        scaled_loss = _scale_pair(fold.loss_sum, section_weight)
        scaled_weight = _scale_pair(fold.weight_sum, section_weight)

        return MicroBatchAccumState(
            calibration_epoch=state.calibration_epoch,
            accumulated_micro_batches=state.accumulated_micro_batches + 1,
            total_active_samples=state.total_active_samples + fold.active_count,
            grad_c=merge_pairs(state.grad_c, scaled_gc),
            grad_b=merge_pairs(state.grad_b, scaled_gb),
            loss_sum=merge_pairs(state.loss_sum, scaled_loss),
            weight_sum=merge_pairs(state.weight_sum, scaled_weight),
        )

    def accumulate_table(
        self,
        state: MicroBatchAccumState,
        section_table: Mapping[str, SectionFoldState],
        batch_epoch: int,
        section_weights: Mapping[str, float] | None = None,
    ) -> MicroBatchAccumState:
        """Accumulate a multi-section fold table in canonical sorted section order."""
        self.assert_epoch(state, batch_epoch)
        current = state
        for section_id in sorted(section_table):
            fold = section_table[section_id]
            weight = 1.0 if section_weights is None else float(section_weights.get(section_id, 0.0))
            current = self.accumulate_section_fold(
                current,
                fold,
                batch_epoch=batch_epoch,
                section_weight=weight,
            )
        return current

    def commit_step(
        self,
        params: ConductanceParams,
        accum: MicroBatchAccumState,
        season_day: int,
        advance_epoch: bool = True,
    ) -> StepOutcome:
        """Normalize accumulated gradients once at step boundary, clip L2 norm, and update params."""
        if accum.calibration_epoch != params.calibration_epoch:
            raise CalibrationEpochMismatchError(
                f"Cannot commit accumulator epoch={accum.calibration_epoch} "
                f"onto params epoch={params.calibration_epoch}"
            )

        lr = seasonal_learning_rate(season_day, params.step_index, self._config)
        denom = accum.weight_sum.value
        if accum.total_active_samples <= 0 or denom <= 1e-15:
            next_epoch = params.calibration_epoch + 1 if advance_epoch else params.calibration_epoch
            unchanged = ConductanceParams(
                conductance_coeff=params.conductance_coeff,
                bias_offset=params.bias_offset,
                calibration_epoch=next_epoch,
                step_index=params.step_index,
                season_day=season_day,
            )
            return StepOutcome(
                previous_params=params,
                updated_params=unchanged,
                learning_rate=lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                mean_grad_c=0.0,
                mean_grad_b=0.0,
                mean_loss=0.0,
                total_active_samples=0,
                accumulated_micro_batches=accum.accumulated_micro_batches,
            )

        mean_gc = accum.grad_c.value / denom
        mean_gb = accum.grad_b.value / denom
        mean_loss = max(0.0, accum.loss_sum.value / denom)

        clip_gc, clip_gb, raw_norm, clipped_norm, was_clipped = clip_gradient_l2(
            mean_gc,
            mean_gb,
            self._config.max_grad_norm,
        )

        new_cond = params.conductance_coeff - lr * clip_gc
        new_bias = params.bias_offset - lr * clip_gb
        new_cond = min(self._config.max_conductance, max(self._config.min_conductance, new_cond))
        new_bias = min(self._config.max_bias, max(self._config.min_bias, new_bias))

        next_epoch = params.calibration_epoch + 1 if advance_epoch else params.calibration_epoch
        updated = ConductanceParams(
            conductance_coeff=new_cond,
            bias_offset=new_bias,
            calibration_epoch=next_epoch,
            step_index=params.step_index + 1,
            season_day=season_day,
        )
        return StepOutcome(
            previous_params=params,
            updated_params=updated,
            learning_rate=lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            mean_grad_c=mean_gc,
            mean_grad_b=mean_gb,
            mean_loss=mean_loss,
            total_active_samples=accum.total_active_samples,
            accumulated_micro_batches=accum.accumulated_micro_batches,
        )
