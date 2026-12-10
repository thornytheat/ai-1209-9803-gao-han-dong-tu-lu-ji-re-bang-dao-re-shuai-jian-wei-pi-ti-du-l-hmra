"""Data contracts for compensated double-component embankment section folding."""

from __future__ import annotations

from dataclasses import dataclass


class FoldDigestMismatchError(ValueError):
    """Raised when incompatible section fold states are merged or retracted."""


@dataclass(frozen=True, slots=True)
class CompensatedPair:
    """Error-free two-component scalar accumulator (primary + residual)."""

    primary: float = 0.0
    residual: float = 0.0

    @property
    def value(self) -> float:
        return self.primary + self.residual


@dataclass(frozen=True, slots=True)
class SectionDelta:
    """Per-observation gradient and loss contribution tagged for canonical folding."""

    section_id: str
    borehole_id: str
    rod_id: str
    depth_key: int
    window_id: str
    grad_conductance: float
    grad_bias: float
    loss_contrib: float
    weight_contrib: float
    temp_c: float
    active_count: int = 1
    sign: int = 1


@dataclass(frozen=True, slots=True)
class SectionFoldState:
    """Compensated reduction state for one embankment section."""

    section_id: str
    grad_c: CompensatedPair
    grad_b: CompensatedPair
    loss_sum: CompensatedPair
    weight_sum: CompensatedPair
    temp_sum: CompensatedPair
    active_count: int
    canonical_digest: str
    entry_count: int

    @property
    def mean_loss(self) -> float:
        w = self.weight_sum.value
        return 0.0 if self.active_count <= 0 or w <= 0.0 else self.loss_sum.value / w

    @property
    def mean_temp_c(self) -> float:
        return 0.0 if self.active_count <= 0 else self.temp_sum.value / self.active_count
