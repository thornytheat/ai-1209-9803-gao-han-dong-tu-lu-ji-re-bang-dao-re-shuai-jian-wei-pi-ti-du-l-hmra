"""Tests for borehole thermistor string ingestion, causal cutoff, masking, and sorting."""

from __future__ import annotations

import math
import unittest

from permafrost_rod.borehole_frames.contracts import (
    CutoffPolicy,
    FrameValidationError,
    ThermistorReading,
)
from permafrost_rod.borehole_frames.service import (
    BoreholeFrameIngestor,
    parse_readings_payload,
    partition_into_micro_batches,
    shard_readings_by_section,
)


def _reading(
    section_id: str = "K12-NORTH",
    borehole_id: str = "BH-01",
    rod_id: str = "ROD-01",
    depth_m: float = 1.5,
    stratum_band: str = "active_layer",
    timestamp_s: float = 1000.0,
    temp_c: float = -3.5,
    flux_w_m2: float = 15.0,
    probe_active: bool = True,
    is_padding: bool = False,
    nominal_conductance: float = 0.9,
    sample_weight: float = 1.0,
) -> ThermistorReading:
    return ThermistorReading(
        section_id=section_id,
        borehole_id=borehole_id,
        rod_id=rod_id,
        depth_m=depth_m,
        stratum_band=stratum_band,
        timestamp_s=timestamp_s,
        temp_c=temp_c,
        flux_w_m2=flux_w_m2,
        probe_active=probe_active,
        is_padding=is_padding,
        nominal_conductance=nominal_conductance,
        sample_weight=sample_weight,
    )


class TestBoreholeFrames(unittest.TestCase):
    def test_causal_cutoff_rejects_future_freeze_timestamps(self) -> None:
        ingestor = BoreholeFrameIngestor(CutoffPolicy(cutoff_ts=1000.0))
        records = [
            _reading(rod_id="ROD-01", timestamp_s=950.0, temp_c=-4.1),
            _reading(rod_id="ROD-02", timestamp_s=1000.0, temp_c=-3.8),
            _reading(rod_id="ROD-03", timestamp_s=1000.001, temp_c=2.4),
            _reading(rod_id="ROD-04", timestamp_s=1500.0, temp_c=4.0),
        ]
        bundle = ingestor.ingest("win-causal", records)
        self.assertEqual(len(bundle.records), 2)
        self.assertEqual(bundle.rejected_future_count, 2)
        self.assertTrue(all(r.timestamp_s <= 1000.0 for r in bundle.records))

    def test_padding_broken_and_sentinel_masks_contribute_zero(self) -> None:
        ingestor = BoreholeFrameIngestor(CutoffPolicy(cutoff_ts=1000.0))
        valid = [_reading(rod_id="ROD-01", temp_c=-4.0), _reading(rod_id="ROD-02", temp_c=-5.0)]
        polluted = valid + [
            _reading(rod_id="ROD-PAD", is_padding=True, probe_active=False, sample_weight=0.0),
            _reading(rod_id="ROD-OFF", probe_active=False, temp_c=-3.0),
            _reading(rod_id="ROD-SENT", temp_c=-999.0),
            _reading(rod_id="ROD-NAN", temp_c=math.nan),
            _reading(rod_id="ROD-ZERO-W", sample_weight=0.0),
        ]
        clean_a = ingestor.ingest("win-mask", valid)
        clean_b = ingestor.ingest("win-mask", polluted)
        self.assertEqual(clean_a.records, clean_b.records)
        self.assertEqual(clean_a.canonical_digest, clean_b.canonical_digest)
        self.assertEqual(clean_b.masked_padding_count, 1)
        self.assertEqual(clean_b.masked_probe_count, 4)

    def test_canonical_sorting_is_permutation_invariant(self) -> None:
        ingestor = BoreholeFrameIngestor(CutoffPolicy(cutoff_ts=2000.0))
        ordered = [
            _reading(section_id="K12-A", borehole_id="BH-01", rod_id="ROD-01", depth_m=1.5),
            _reading(section_id="K12-A", borehole_id="BH-01", rod_id="ROD-01", depth_m=4.0, stratum_band="transition_zone"),
            _reading(section_id="K12-B", borehole_id="BH-02", rod_id="ROD-02", depth_m=8.0, stratum_band="permafrost_core"),
        ]
        reversed_in = list(reversed(ordered))
        b1 = ingestor.ingest("win-sort", ordered)
        b2 = ingestor.ingest("win-sort", reversed_in)
        self.assertEqual(b1.records, b2.records)
        self.assertEqual(b1.canonical_digest, b2.canonical_digest)

    def test_parse_readings_payload_validates_fields(self) -> None:
        raw = [
            {
                "section_id": "K12-NORTH",
                "borehole_id": "BH-01",
                "rod_id": "ROD-01",
                "depth_m": 2.5,
                "stratum_band": "active_layer",
                "timestamp_s": 900.0,
                "temp_c": -3.1,
                "flux_w_m2": 16.2,
            }
        ]
        parsed = parse_readings_payload(raw)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].nominal_conductance, 0.9)

        with self.assertRaises(FrameValidationError):
            parse_readings_payload([{**raw[0], "stratum_band": "bedrock_unknown"}])
        with self.assertRaises(FrameValidationError):
            parse_readings_payload([{**raw[0], "depth_m": -1.0}])

    def test_partition_micro_batches_and_section_sharding(self) -> None:
        recs = [
            _reading(section_id="K12-B", rod_id="ROD-02", depth_m=1.5),
            _reading(section_id="K12-A", rod_id="ROD-01", depth_m=4.0),
            _reading(section_id="K12-B", rod_id="ROD-03", depth_m=8.0),
            _reading(section_id="K12-A", rod_id="ROD-04", depth_m=1.5),
        ]
        batches = partition_into_micro_batches(recs, 3)
        self.assertEqual([len(b) for b in batches], [3, 1])
        shards = shard_readings_by_section(recs)
        self.assertEqual(list(shards.keys()), ["K12-A", "K12-B"])
        self.assertEqual(len(shards["K12-A"]), 2)
        with self.assertRaises(FrameValidationError):
            partition_into_micro_batches(recs, 0)

    def test_rejects_empty_window_id_or_non_finite_cutoff(self) -> None:
        with self.assertRaises(FrameValidationError):
            BoreholeFrameIngestor(CutoffPolicy(cutoff_ts=math.inf))
        ingestor = BoreholeFrameIngestor(CutoffPolicy(cutoff_ts=1000.0))
        with self.assertRaises(FrameValidationError):
            ingestor.ingest("   ", [_reading()])

    def test_physical_bounds_mask_out_of_range_flux_and_temp(self) -> None:
        ingestor = BoreholeFrameIngestor(CutoffPolicy(cutoff_ts=1000.0))
        recs = [
            _reading(rod_id="ROD-OK", temp_c=-12.0, flux_w_m2=25.0),
            _reading(rod_id="ROD-HOT", temp_c=85.0, flux_w_m2=25.0),
            _reading(rod_id="ROD-FLUX", temp_c=-5.0, flux_w_m2=950.0),
        ]
        bundle = ingestor.ingest("win-bounds", recs)
        self.assertEqual(len(bundle.records), 1)
        self.assertEqual(bundle.masked_probe_count, 2)

