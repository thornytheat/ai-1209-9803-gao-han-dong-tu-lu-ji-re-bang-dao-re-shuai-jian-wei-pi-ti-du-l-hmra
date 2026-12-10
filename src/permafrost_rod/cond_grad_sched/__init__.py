"""Public facade for micro-batch conductance-decay gradient accumulation and scheduling."""

from .contracts import (
    CalibrationEpochMismatchError,
    ConductanceParams,
    MicroBatchAccumState,
    ScheduleConfig,
    StepOutcome,
)
from .service import (
    ConductanceGradientScheduler,
    clip_gradient_l2,
    seasonal_learning_rate,
)

__all__ = [
    "CalibrationEpochMismatchError",
    "ConductanceParams",
    "ScheduleConfig",
    "MicroBatchAccumState",
    "StepOutcome",
    "ConductanceGradientScheduler",
    "clip_gradient_l2",
    "seasonal_learning_rate",
]
