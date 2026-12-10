"""Public facade for thaw-bulb outlier attenuation, quarantine, and safe weight normalization."""

from .contracts import (
    ArbiterPolicy,
    ArbiterVerdict,
    SectionDecision,
    SectionHealthSignal,
)
from .service import (
    ThawGuardArbiter,
    build_health_signals,
    safe_normalized_weights,
)

__all__ = [
    "SectionHealthSignal",
    "ArbiterPolicy",
    "SectionDecision",
    "ArbiterVerdict",
    "ThawGuardArbiter",
    "build_health_signals",
    "safe_normalized_weights",
]
