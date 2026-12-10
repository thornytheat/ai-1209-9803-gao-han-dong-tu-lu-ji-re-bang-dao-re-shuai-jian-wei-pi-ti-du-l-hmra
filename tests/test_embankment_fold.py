"""Tests for compensated double-component pair fold, shard invariance, and retraction."""

from __future__ import annotations

import random
import unittest

from permafrost_rod.borehole_frames.contracts import ThermistorReading
from permafrost_rod.embankment_fold.contracts import (
    CompensatedPair,
    FoldDigestMismatchError,
    SectionDelta,
)
from permafrost_rod.embankment_fold.service import (
    EmbankmentFolder,
    add_float_to_pair,
    build_section_deltas,
    merge_pairs,
    merge_section_folds,
    negate_delta,
    two_sum,
)
from permafrost_rod.frost_band_norm.service import FrostBandNormalizer


def _delta(section_id: str, rod_id: str, depth_key: int, val: float, win: str = "w1") -> SectionDelta:
    return SectionDelta(
        section_id=section_id,
        borehole_id="BH-01",
        rod_id=rod_id,
        depth_key=depth_key,
        window_id=win,
        grad_conductance=val,
        grad_bias=val * 0.25,
        loss_contrib=abs(val) * 0.5,
        weight_contrib=1.0,
        temp_c=-4.5,
    )


class TestEmbankmentFold(unittest.TestCase):
    def test_two_sum_and_compensated_pair_preserve_small_residuals(self) -> None:
        pair = CompensatedPair()
        pair = add_float_to_pair(pair, 1e16)
        for _ in range(1000):
            pair = add_float_to_pair(pair, 0.25)
        pair = add_float_to_pair(pair, -1e16)
        self.assertAlmostEqual(pair.value, 250.0, places=9)

        s, err = two_sum(1.0, 1e-16)
        self.assertEqual(s + err, 1.0 + 1e-16)

    def test_fold_is_order_invariant_across_shuffles(self) -> None:
        folder = EmbankmentFolder()
        deltas = [
            _delta("K12-NORTH", f"ROD-{i:02d}", 1000 * i, (1e8 if i == 0 else (-1e8 if i == 1 else 0.001 * i)))
            for i in range(20)
        ]
        ref = folder.fold_deltas(deltas)["K12-NORTH"]
        rng = random.Random(77)
        for _ in range(5):
            shuffled = list(deltas)
            rng.shuffle(shuffled)
            cur = folder.fold_deltas(shuffled)["K12-NORTH"]
            self.assertAlmostEqual(cur.grad_c.value, ref.grad_c.value, places=12)
            self.assertEqual(cur.canonical_digest, ref.canonical_digest)

    def test_shard_merge_matches_monolithic_fold(self) -> None:
        folder = EmbankmentFolder()
        deltas = [
            _delta("K12-A" if i % 2 == 0 else "K12-B", f"ROD-{i:02d}", 100 * i, 0.13 * (i + 1))
            for i in range(18)
        ]
        mono = folder.fold_deltas(deltas)
        chunks = [folder.fold_deltas(deltas[i : i + 5]) for i in range(0, len(deltas), 5)]
        merged = folder.merge_tables(chunks)
        for sec in ("K12-A", "K12-B"):
            self.assertAlmostEqual(merged[sec].grad_c.value, mono[sec].grad_c.value, places=13)
            self.assertAlmostEqual(merged[sec].grad_b.value, mono[sec].grad_b.value, places=13)
            self.assertEqual(merged[sec].active_count, mono[sec].active_count)

    def test_retraction_cancels_window_contribution_cleanly(self) -> None:
        folder = EmbankmentFolder()
        d_w1 = [_delta("K12-NORTH", f"ROD-{i:02d}", 100 * i, 0.37 * (i + 1), "w1") for i in range(6)]
        d_w2 = [_delta("K12-NORTH", f"ROD-{i:02d}", 100 * i, 12.5 * (i + 1), "w2") for i in range(6)]
        f1 = folder.fold_deltas(d_w1)
        f2 = folder.fold_deltas(d_w2)
        combined = folder.merge_tables([f1, f2])
        retracted = folder.retract_window(combined, f2)
        self.assertAlmostEqual(retracted["K12-NORTH"].grad_c.value, f1["K12-NORTH"].grad_c.value, places=12)
        self.assertEqual(retracted["K12-NORTH"].active_count, f1["K12-NORTH"].active_count)

        inv = negate_delta(d_w2[0])
        self.assertEqual(inv.sign, -1)
        self.assertEqual(inv.grad_conductance, -d_w2[0].grad_conductance)

    def test_build_section_deltas_from_normalized_points(self) -> None:
        readings = [
            ThermistorReading("K12-NORTH", "BH-01", "ROD-01", 1.5, "active_layer", 100.0, -3.5, 17.0),
            ThermistorReading("K12-SOUTH", "BH-02", "ROD-02", 4.0, "transition_zone", 110.0, -5.2, 13.0),
        ]
        norm = FrostBandNormalizer().fit_transform(readings)
        deltas = build_section_deltas("win-build", norm.points, 0.9, 0.0)
        self.assertEqual(len(deltas), 2)
        self.assertEqual(deltas[0].section_id, "K12-NORTH")

    def test_merge_pairs_and_mismatched_section_error(self) -> None:
        p = merge_pairs(CompensatedPair(1e15, 0.125), CompensatedPair(-1e15, 0.375))
        self.assertAlmostEqual(p.value, 0.5, places=12)
        folder = EmbankmentFolder()
        with self.assertRaises(FoldDigestMismatchError):
            merge_section_folds(folder.empty_section("K12-A"), folder.empty_section("K12-B"))
