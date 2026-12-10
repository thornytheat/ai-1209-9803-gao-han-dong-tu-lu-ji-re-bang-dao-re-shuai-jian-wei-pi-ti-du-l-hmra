"""Public facade for compensated double-component embankment section folding."""

from .contracts import (
    CompensatedPair,
    FoldDigestMismatchError,
    SectionDelta,
    SectionFoldState,
)
from .service import (
    EmbankmentFolder,
    add_float_to_pair,
    build_section_deltas,
    canonical_delta_key,
    merge_pairs,
    merge_section_folds,
    negate_delta,
    negate_pair,
    two_sum,
)

__all__ = [
    "CompensatedPair",
    "SectionDelta",
    "SectionFoldState",
    "FoldDigestMismatchError",
    "EmbankmentFolder",
    "two_sum",
    "add_float_to_pair",
    "merge_pairs",
    "negate_pair",
    "negate_delta",
    "canonical_delta_key",
    "build_section_deltas",
    "merge_section_folds",
]
