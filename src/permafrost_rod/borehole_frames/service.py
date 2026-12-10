"""Causal freeze-season cutoff, probe masking, and canonical sorting for borehole frames."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    VALID_STRATA,
    CleanFrameBundle,
    CutoffPolicy,
    FrameValidationError,
    ThermistorReading,
)


def canonical_sort_key(
    reading: ThermistorReading,
) -> tuple[str, str, str, int, int, str]:
    """Deterministic ordering key independent of wire arrival order."""
    depth_tenth_mm = round(reading.depth_m * 10000.0)
    ts_millis = round(reading.timestamp_s * 1000.0)
    return (
        reading.section_id,
        reading.borehole_id,
        reading.rod_id,
        depth_tenth_mm,
        ts_millis,
        reading.stratum_band,
    )


def _is_finite_number(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _coerce_float(raw: Mapping[str, object], field: str, default: float | None = None) -> float:
    if field not in raw:
        if default is not None:
            return default
        raise FrameValidationError(f"Missing required numeric field '{field}'")
    val = raw[field]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise FrameValidationError(f"Field '{field}' must be numeric, got {type(val).__name__}")
    return float(val)


def _coerce_str(raw: Mapping[str, object], field: str) -> str:
    val = raw.get(field)
    if not isinstance(val, str) or not val.strip():
        raise FrameValidationError(f"Field '{field}' must be a non-empty string")
    return val.strip()


def parse_readings_payload(raw_items: Sequence[Mapping[str, object]]) -> list[ThermistorReading]:
    """Parse raw JSON-like reading dictionaries into validated ThermistorReading records."""
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        raise FrameValidationError("readings payload must be a sequence of objects")
    parsed: list[ThermistorReading] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, Mapping):
            raise FrameValidationError(f"reading at index {idx} must be a mapping")
        stratum = _coerce_str(item, "stratum_band")
        if stratum not in VALID_STRATA:
            raise FrameValidationError(
                f"reading[{idx}] invalid stratum_band '{stratum}', expected one of {VALID_STRATA}"
            )
        depth_m = _coerce_float(item, "depth_m")
        if not _is_finite_number(depth_m) or depth_m < 0.0:
            raise FrameValidationError(f"reading[{idx}] depth_m must be finite and >= 0")
        probe_active = bool(item.get("probe_active", True))
        is_padding = bool(item.get("is_padding", False))
        reading = ThermistorReading(
            section_id=_coerce_str(item, "section_id"),
            borehole_id=_coerce_str(item, "borehole_id"),
            rod_id=_coerce_str(item, "rod_id"),
            depth_m=depth_m,
            stratum_band=stratum,
            timestamp_s=_coerce_float(item, "timestamp_s"),
            temp_c=_coerce_float(item, "temp_c"),
            flux_w_m2=_coerce_float(item, "flux_w_m2"),
            probe_active=probe_active,
            is_padding=is_padding,
            nominal_conductance=_coerce_float(item, "nominal_conductance", 0.9),
            sample_weight=_coerce_float(item, "sample_weight", 1.0),
        )
        parsed.append(reading)
    return parsed


def compute_bundle_digest(window_id: str, cutoff_ts: float, records: Sequence[ThermistorReading]) -> str:
    """Compute a deterministic SHA-256 digest over causally accepted canonical records."""
    payload = {
        "window_id": window_id,
        "cutoff_ts": round(cutoff_ts, 6),
        "records": [
            [
                r.section_id,
                r.borehole_id,
                r.rod_id,
                round(r.depth_m, 6),
                r.stratum_band,
                round(r.timestamp_s, 6),
                round(r.temp_c, 9),
                round(r.flux_w_m2, 9),
                round(r.nominal_conductance, 9),
                round(r.sample_weight, 9),
            ]
            for r in records
        ],
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class BoreholeFrameIngestor:
    """Ingests raw thermistor frames with strict causal cutoff and zero-contribution masking."""

    def __init__(self, policy: CutoffPolicy) -> None:
        if not _is_finite_number(policy.cutoff_ts):
            raise FrameValidationError("cutoff_ts must be finite")
        self._policy = policy

    @property
    def policy(self) -> CutoffPolicy:
        return self._policy

    def is_future_record(self, reading: ThermistorReading) -> bool:
        if not _is_finite_number(reading.timestamp_s):
            return True
        return reading.timestamp_s > self._policy.cutoff_ts

    def classify_mask(self, reading: ThermistorReading) -> str | None:
        """Return mask category if record must contribute zero, else None when active."""
        if reading.is_padding:
            return "padding"
        if not reading.probe_active:
            return "broken_probe"
        numeric_fields = (
            reading.depth_m,
            reading.timestamp_s,
            reading.temp_c,
            reading.flux_w_m2,
            reading.nominal_conductance,
            reading.sample_weight,
        )
        if not all(_is_finite_number(v) for v in numeric_fields):
            return "broken_probe"
        if reading.sample_weight <= 0.0 or reading.nominal_conductance <= 0.0:
            return "broken_probe"
        if reading.temp_c <= self._policy.sentinel_temp_c:
            return "broken_probe"
        if not self._policy.allow_high_offset_temp:
            if reading.temp_c < self._policy.min_valid_temp_c or reading.temp_c > self._policy.max_valid_temp_c:
                return "broken_probe"
        if abs(reading.flux_w_m2) > self._policy.max_abs_flux_w_m2:
            return "broken_probe"
        return None

    def ingest(self, window_id: str, readings: Iterable[ThermistorReading]) -> CleanFrameBundle:
        """Filter future timestamps, isolate masked records, and emit canonical sorted bundle."""
        if not isinstance(window_id, str) or not window_id.strip():
            raise FrameValidationError("window_id must be a non-empty string")
        clean_window_id = window_id.strip()

        raw_count = 0
        rejected_future = 0
        masked_probe = 0
        masked_padding = 0
        accepted: list[ThermistorReading] = []

        for reading in readings:
            raw_count += 1
            if reading.stratum_band not in VALID_STRATA:
                masked_probe += 1
                continue
            mask_kind = self.classify_mask(reading)
            if mask_kind == "padding":
                masked_padding += 1
                continue
            if mask_kind == "broken_probe":
                masked_probe += 1
                continue
            if self.is_future_record(reading):
                rejected_future += 1
                continue
            accepted.append(reading)

        accepted.sort(key=canonical_sort_key)
        canonical_records = tuple(accepted)
        stratum_counts = {band: 0 for band in VALID_STRATA}
        sections: set[str] = set()
        for rec in canonical_records:
            stratum_counts[rec.stratum_band] += 1
            sections.add(rec.section_id)

        digest = compute_bundle_digest(clean_window_id, self._policy.cutoff_ts, canonical_records)
        return CleanFrameBundle(
            window_id=clean_window_id,
            cutoff_ts=self._policy.cutoff_ts,
            records=canonical_records,
            raw_count=raw_count,
            rejected_future_count=rejected_future,
            masked_probe_count=masked_probe,
            masked_padding_count=masked_padding,
            canonical_digest=digest,
            section_ids=tuple(sorted(sections)),
            stratum_counts=stratum_counts,
        )


def partition_into_micro_batches(
    records: Sequence[ThermistorReading],
    micro_batch_size: int,
) -> list[tuple[ThermistorReading, ...]]:
    """Split canonical records into deterministic micro-batches."""
    if micro_batch_size <= 0:
        raise FrameValidationError("micro_batch_size must be positive")
    if not records:
        return []
    return [
        tuple(records[idx : idx + micro_batch_size])
        for idx in range(0, len(records), micro_batch_size)
    ]


def shard_readings_by_section(
    records: Sequence[ThermistorReading],
) -> dict[str, tuple[ThermistorReading, ...]]:
    """Group canonical records by embankment section_id in sorted section order."""
    grouped: dict[str, list[ThermistorReading]] = {}
    for rec in records:
        grouped.setdefault(rec.section_id, []).append(rec)
    return {
        section_id: tuple(sorted(items, key=canonical_sort_key))
        for section_id, items in sorted(grouped.items())
    }
