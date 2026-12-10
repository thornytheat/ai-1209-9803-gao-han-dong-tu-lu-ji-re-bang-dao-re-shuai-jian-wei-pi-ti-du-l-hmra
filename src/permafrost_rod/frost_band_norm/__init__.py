"""Public facade for shifted stratum moment alignment and cold-snap scaling."""

from .contracts import (
    BandMomentState,
    BandNormConfig,
    BandNormReport,
    NormalizedPoint,
)
from .service import (
    FrostBandNormalizer,
    compute_stratum_moments,
    merge_band_moments,
    merge_stratum_tables,
    stable_cold_snap_confidence,
    stable_logistic,
)

__all__ = [
    "BandMomentState",
    "BandNormConfig",
    "NormalizedPoint",
    "BandNormReport",
    "FrostBandNormalizer",
    "compute_stratum_moments",
    "merge_band_moments",
    "merge_stratum_tables",
    "stable_logistic",
    "stable_cold_snap_confidence",
]
