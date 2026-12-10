"""Public facade for batch-invariance parity verification and linear-memory probing."""

from .contracts import (
    FaultReplayReport,
    MemoryProbePoint,
    MemoryProbeReport,
    ModeEvaluation,
    ParitySuiteReport,
)
from .service import (
    TundraReplayVerifier,
    generate_synthetic_array,
)

__all__ = [
    "ModeEvaluation",
    "ParitySuiteReport",
    "FaultReplayReport",
    "MemoryProbePoint",
    "MemoryProbeReport",
    "TundraReplayVerifier",
    "generate_synthetic_array",
]
