"""Multi-mode batch invariance verifier, fault replay harness, and tracemalloc linear-memory probe."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from permafrost_rod.borehole_frames.contracts import VALID_STRATA, CutoffPolicy, ThermistorReading
from permafrost_rod.borehole_frames.service import (
    BoreholeFrameIngestor,
    partition_into_micro_batches,
    shard_readings_by_section,
)
from permafrost_rod.cond_grad_sched.contracts import (
    CalibrationEpochMismatchError,
    ConductanceParams,
    ScheduleConfig,
)
from permafrost_rod.cond_grad_sched.service import ConductanceGradientScheduler
from permafrost_rod.embankment_fold.contracts import CompensatedPair, SectionFoldState
from permafrost_rod.embankment_fold.service import EmbankmentFolder, build_section_deltas
from permafrost_rod.frost_band_norm.contracts import BandNormConfig
from permafrost_rod.frost_band_norm.service import (
    FrostBandNormalizer,
    compute_stratum_moments,
    merge_stratum_tables,
)
from permafrost_rod.subgrade_ckpt_db.contracts import OptimisticConcurrencyError
from permafrost_rod.subgrade_ckpt_db.service import SubgradeCheckpointStore
from permafrost_rod.thaw_guard_arbiter.contracts import ArbiterPolicy
from permafrost_rod.thaw_guard_arbiter.service import ThawGuardArbiter, build_health_signals

from .contracts import (
    FaultReplayReport,
    MemoryProbePoint,
    MemoryProbeReport,
    ModeEvaluation,
    ParitySuiteReport,
)


def generate_synthetic_array(
    item_count: int,
    cutoff_ts: float = 1737158400.0,
    seed: int = 9803,
    include_thaw_outlier: bool = False,
) -> list[ThermistorReading]:
    """Generate deterministic multi-section thermistor string observations."""
    rng = random.Random(seed)
    sections = ("K12-NORTH", "K12-SOUTH", "K12-EAST")
    depths = (1.5, 4.0, 8.0)
    base_temps = (-3.2, -5.1, -7.8)
    base_fluxes = (17.5, 13.4, 8.8)
    readings: list[ThermistorReading] = []

    for idx in range(item_count):
        s_idx = idx % 3
        b_idx = (idx // 3) % 3
        readings.append(
            ThermistorReading(
                section_id=sections[s_idx],
                borehole_id=f"BH-{s_idx + 1:02d}-{(idx // 9) % 12:02d}",
                rod_id=f"ROD-{100 + (idx % 18)}",
                depth_m=depths[b_idx] + 0.001 * (idx % 5),
                stratum_band=VALID_STRATA[b_idx],
                timestamp_s=cutoff_ts - 3600.0 + float((idx * 17) % 3500),
                temp_c=base_temps[b_idx] + rng.uniform(-0.65, 0.65) - 0.15 * s_idx,
                flux_w_m2=base_fluxes[b_idx] + rng.uniform(-1.4, 1.4) + 0.3 * s_idx,
                nominal_conductance=0.88 + rng.uniform(-0.04, 0.04),
            )
        )
    if include_thaw_outlier:
        for k in range(3):
            readings.append(
                ThermistorReading(
                    section_id="K12-THAW-OUTLIER",
                    borehole_id=f"BH-THAW-{k:02d}",
                    rod_id=f"ROD-THAW-{k:02d}",
                    depth_m=depths[k],
                    stratum_band=VALID_STRATA[k],
                    timestamp_s=cutoff_ts - 600.0 + k * 60.0,
                    temp_c=1.8 + 0.2 * k,
                    flux_w_m2=2.5,
                    nominal_conductance=0.38,
                )
            )
    return readings


class TundraReplayVerifier:
    """Verifies multi-mode numerical invariance, fault isolation, and linear memory scaling."""

    def __init__(
        self,
        norm_config: BandNormConfig | None = None,
        sched_config: ScheduleConfig | None = None,
    ) -> None:
        self._normalizer = FrostBandNormalizer(norm_config or BandNormConfig())
        self._folder = EmbankmentFolder()
        self._scheduler = ConductanceGradientScheduler(sched_config or ScheduleConfig())
        self._arbiter = ThawGuardArbiter()

    def _evaluate_partitioned(
        self,
        mode: str,
        window_id: str,
        raw_readings: Sequence[ThermistorReading],
        cutoff_ts: float,
        initial_params: ConductanceParams,
        season_day: int,
        micro_batch_size: int | None = None,
        shard_by_section: bool = False,
    ) -> ModeEvaluation:
        bundle = BoreholeFrameIngestor(CutoffPolicy(cutoff_ts=cutoff_ts)).ingest(window_id, raw_readings)
        if shard_by_section:
            chunks = list(shard_readings_by_section(bundle.records).values())
        elif micro_batch_size is not None:
            chunks = partition_into_micro_batches(bundle.records, micro_batch_size)
        else:
            chunks = [bundle.records] if bundle.records else []

        merged_moments = merge_stratum_tables(
            [compute_stratum_moments(c, self._normalizer.config) for c in chunks],
            variance_floor=self._normalizer.config.variance_floor,
        )
        fold_tables: list[dict[str, SectionFoldState]] = []
        for chunk in chunks:
            norm_report = self._normalizer.normalize_with_moments(chunk, merged_moments)
            deltas = build_section_deltas(
                window_id, norm_report.points, initial_params.conductance_coeff, initial_params.bias_offset
            )
            fold_tables.append(self._folder.fold_deltas(deltas))

        merged_folds = self._folder.merge_tables(fold_tables)
        signals = build_health_signals(merged_folds, initial_params.calibration_epoch)
        verdict = self._arbiter.evaluate(signals, ArbiterPolicy(expected_epoch=initial_params.calibration_epoch))

        accum = self._scheduler.begin_window(initial_params.calibration_epoch)
        for table in fold_tables:
            accum = self._scheduler.accumulate_table(
                accum, table, batch_epoch=initial_params.calibration_epoch, section_weights=verdict.section_weights
            )
        outcome = self._scheduler.commit_step(initial_params, accum, season_day=season_day)
        return ModeEvaluation(
            mode=mode,
            active_count=len(bundle.records),
            conductance_coeff=outcome.updated_params.conductance_coeff,
            bias_offset=outcome.updated_params.bias_offset,
            mean_loss=outcome.mean_loss,
            section_weights=verdict.section_weights,
            canonical_digest=bundle.canonical_digest,
        )

    def run_parity_suite(
        self,
        readings: Sequence[ThermistorReading],
        cutoff_ts: float = 1737158400.0,
        initial_params: ConductanceParams | None = None,
        season_day: int = 42,
        tolerance: float = 1e-11,
    ) -> ParitySuiteReport:
        """Compare 6 partitioning/perturbation modes against full-batch reference."""
        params = initial_params or ConductanceParams()
        shuffled = list(readings)
        random.Random(2026).shuffle(shuffled)
        padded = list(readings) + [
            ThermistorReading("K12-PAD", "BH-P", "ROD-P", 0.0, "active_layer", cutoff_ts - 10.0, 0.0, 0.0, False, True, 0.0, 0.0),
            ThermistorReading("K12-NORTH", "BH-B", "ROD-B", 2.0, "transition_zone", cutoff_ts - 20.0, -999.0, 0.0, False, False, 0.9, 1.0),
            ThermistorReading("K12-SOUTH", "BH-F", "ROD-F", 3.0, "permafrost_core", cutoff_ts + 7200.0, 5.5, 40.0, True, False, 0.4, 1.0),
        ]

        modes = (
            self._evaluate_partitioned("full_batch", "parity-w1", readings, cutoff_ts, params, season_day),
            self._evaluate_partitioned("single_item", "parity-w1", readings, cutoff_ts, params, season_day, micro_batch_size=1),
            self._evaluate_partitioned("micro_batch", "parity-w1", readings, cutoff_ts, params, season_day, micro_batch_size=3),
            self._evaluate_partitioned("shuffled", "parity-w1", shuffled, cutoff_ts, params, season_day, micro_batch_size=4),
            self._evaluate_partitioned("section_sharded", "parity-w1", readings, cutoff_ts, params, season_day, shard_by_section=True),
            self._evaluate_partitioned("padded_and_broken", "parity-w1", padded, cutoff_ts, params, season_day, micro_batch_size=3),
        )
        ref = modes[0]
        max_c = max(abs(m.conductance_coeff - ref.conductance_coeff) for m in modes)
        max_b = max(abs(m.bias_offset - ref.bias_offset) for m in modes)
        max_l = max(abs(m.mean_loss - ref.mean_loss) for m in modes)
        max_w = max(
            abs(m.section_weights.get(sec, -1.0) - ref_w)
            for m in modes
            for sec, ref_w in ref.section_weights.items()
        )
        all_ok = (
            max(max_c, max_b, max_l, max_w) <= tolerance
            and all(m.canonical_digest == ref.canonical_digest for m in modes)
        )
        return ParitySuiteReport(ref.mode, tolerance, all_ok, max_c, max_b, max_l, max_w, modes)

    def _agg_from_accum(self, accum, digest: str) -> SectionFoldState:
        return SectionFoldState(
            "ALL", accum.grad_c, accum.grad_b, accum.loss_sum, accum.weight_sum,
            CompensatedPair(), accum.total_active_samples, digest[:24], accum.total_active_samples,
        )

    def run_fault_replay(
        self,
        readings: Sequence[ThermistorReading],
        cutoff_ts: float = 1737158400.0,
    ) -> FaultReplayReport:
        """Exercise stale-epoch fencing, idempotent commits, retraction cancellation, and rollback."""
        store = SubgradeCheckpointStore(":memory:")
        try:
            ingestor = BoreholeFrameIngestor(CutoffPolicy(cutoff_ts=cutoff_ts))
            mid = len(readings) // 2
            b1, b2 = ingestor.ingest("fault-w1", readings[:mid]), ingestor.ingest("fault-w2", readings[mid:])

            p1 = store.get_active_calibration().to_params()
            f1 = self._folder.fold_deltas(
                build_section_deltas("fault-w1", self._normalizer.fit_transform(b1.records).points, p1.conductance_coeff, p1.bias_offset)
            )
            acc1 = self._scheduler.accumulate_table(self._scheduler.begin_window(p1.calibration_epoch), f1, p1.calibration_epoch)
            step1 = self._scheduler.commit_step(p1, acc1, season_day=40)
            agg1 = self._agg_from_accum(acc1, b1.canonical_digest)
            c1 = store.commit_window("fault-w1", p1.calibration_epoch, step1.updated_params, b1.canonical_digest, agg1)
            c1_dup = store.commit_window("fault-w1", p1.calibration_epoch, step1.updated_params, b1.canonical_digest, agg1)
            idem_ok = c1_dup.idempotent_replay and c1_dup.calibration.calibration_epoch == c1.calibration.calibration_epoch

            p2 = store.get_active_calibration().to_params()
            stale_sched = False
            try:
                self._scheduler.accumulate_table(self._scheduler.begin_window(p2.calibration_epoch), f1, p1.calibration_epoch)
            except CalibrationEpochMismatchError:
                stale_sched = True

            stale_sigs = build_health_signals(f1, calibration_epoch=p1.calibration_epoch)
            stale_v = self._arbiter.evaluate(stale_sigs, ArbiterPolicy(expected_epoch=p2.calibration_epoch))
            stale_arb = len(stale_v.rejected_stale_sections) == len(stale_sigs) and stale_v.weight_sum == 0.0

            stale_db = False
            try:
                store.commit_window("fault-w2-stale", p1.calibration_epoch, step1.updated_params, b2.canonical_digest, agg1)
            except OptimisticConcurrencyError:
                stale_db = True

            f2 = self._folder.fold_deltas(
                build_section_deltas("fault-w2", self._normalizer.fit_transform(b2.records).points, p2.conductance_coeff, p2.bias_offset)
            )
            combined = self._folder.merge_tables([f1, f2])
            cancelled = self._folder.retract_window(combined, f2)
            cancel_err = max(
                abs(cancelled[s].grad_c.value - f1.get(s, self._folder.empty_section(s)).grad_c.value)
                for s in combined
            )

            acc2 = self._scheduler.accumulate_table(self._scheduler.begin_window(p2.calibration_epoch), f2, p2.calibration_epoch)
            step2 = self._scheduler.commit_step(p2, acc2, season_day=45)
            store.commit_window("fault-w2", p2.calibration_epoch, step2.updated_params, b2.canonical_digest, self._agg_from_accum(acc2, b2.canonical_digest))
            retraction = store.retract_window("fault-w2", reason="late_borehole_drift")
            rollback = store.rollback_to_epoch(1, reason="verify_genesis_restore")
            genesis = store.get_calibration(1)
            rb_match = (
                math.isclose(rollback.new_calibration.conductance_coeff, genesis.conductance_coeff, abs_tol=1e-12)
                and math.isclose(rollback.new_calibration.bias_offset, genesis.bias_offset, abs_tol=1e-12)
                and rollback.new_calibration.calibration_epoch > retraction.new_calibration.calibration_epoch
            )
            all_ok = idem_ok and stale_sched and stale_arb and stale_db and cancel_err <= 1e-12 and rb_match
            return FaultReplayReport(
                idem_ok, stale_sched, stale_arb, stale_db, cancel_err,
                retraction.new_calibration.calibration_epoch, rb_match,
                rollback.new_calibration.calibration_epoch, all_ok,
            )
        finally:
            store.close()

    def probe_linear_memory(self, scales: Sequence[int] = (120, 360, 720)) -> MemoryProbeReport:
        """Measure tracemalloc peak memory scaling across increasing borehole counts."""
        points: list[MemoryProbePoint] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            for count in scales:
                dataset = generate_synthetic_array(count, seed=9803 + count)
                tracemalloc.reset_peak()
                start_ns = time.perf_counter_ns()
                self._evaluate_partitioned(
                    f"probe_{count}", f"mem-{count}", dataset, 1737158400.0,
                    ConductanceParams(), season_day=30, micro_batch_size=32,
                )
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                _, peak_bytes = tracemalloc.get_traced_memory()
                points.append(
                    MemoryProbePoint(count, round(peak_bytes / 1024.0, 2), round(peak_bytes / max(count, 1), 2), round(elapsed_ms, 3))
                )
        finally:
            if not was_tracing:
                tracemalloc.stop()

        max_bpi = max(p.bytes_per_item for p in points) if points else 0.0
        min_bpi = min(p.bytes_per_item for p in points) if points else 1.0
        growth = round(max_bpi / max(min_bpi, 1.0), 3)
        return MemoryProbeReport(tuple(points), max_bpi, growth, max_bpi <= 16384.0 and growth <= 4.0)
