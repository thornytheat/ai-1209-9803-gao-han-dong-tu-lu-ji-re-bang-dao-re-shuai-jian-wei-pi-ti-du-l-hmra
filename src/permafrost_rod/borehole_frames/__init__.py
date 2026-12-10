"""Public facade for borehole thermistor string frame ingestion."""

from .contracts import (
    VALID_STRATA,
    CleanFrameBundle,
    CutoffPolicy,
    FrameValidationError,
    ThermistorReading,
)
from .service import (
    BoreholeFrameIngestor,
    canonical_sort_key,
    compute_bundle_digest,
    parse_readings_payload,
    partition_into_micro_batches,
    shard_readings_by_section,
)

__all__ = [
    "VALID_STRATA",
    "ThermistorReading",
    "CutoffPolicy",
    "CleanFrameBundle",
    "FrameValidationError",
    "BoreholeFrameIngestor",
    "canonical_sort_key",
    "compute_bundle_digest",
    "parse_readings_payload",
    "partition_into_micro_batches",
    "shard_readings_by_section",
]
