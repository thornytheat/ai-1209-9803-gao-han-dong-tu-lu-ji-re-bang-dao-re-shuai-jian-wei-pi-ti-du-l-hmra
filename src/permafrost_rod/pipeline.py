"""End-to-end orchestration pipeline for permafrost thermosyphon conductance evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .borehole_frames.contracts import CutoffPolicy, ThermistorReading
from .borehole_frames.service import (
    BoreholeFrameIngestor,
    parse_readings_payload,
    partition_into_micro_batches,
)
from .cond_grad_sched.contracts import ConductanceParams, ScheduleConfig
from .cond_grad_sched.service import ConductanceGradientScheduler
from .embankment_fold.contracts import CompensatedPair, SectionFoldState
from .embankment_fold.service import EmbankmentFolder, build_section_deltas
from .frost_band_norm.contracts import BandNormConfig
from .frost_band_norm.service import (
    FrostBandNormalizer,
    compute_stratum_moments,
    merge_stratum_tables,
)
from .subgrade_ckpt_db.service import SubgradeCheckpointStore
from .thaw_guard_arbiter.contracts import ArbiterPolicy
from .thaw_guard_arbiter.service import ThawGuardArbiter, build_health_signals


class PermafrostSubgradePipeline:
    """Coordinates ingestion, normalization, compensated folding, arbitration, and WAL commits."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        norm_config: BandNormConfig | None = None,
        sched_config: ScheduleConfig | None = None,
        initial_params: ConductanceParams | None = None,
    ) -> None:
        self._store = SubgradeCheckpointStore(db_path=db_path, initial_params=initial_params)
        self._normalizer = FrostBandNormalizer(norm_config or BandNormConfig())
        self._folder = EmbankmentFolder()
        self._scheduler = ConductanceGradientScheduler(sched_config or ScheduleConfig())
        self._arbiter = ThawGuardArbiter()
        self._window_section_folds: dict[str, dict[str, SectionFoldState]] = {}
        self._cumulative_folds: dict[str, SectionFoldState] = {}

    @property
    def store(self) -> SubgradeCheckpointStore:
        return self._store

    def close(self) -> None:
        self._store.close()

    def ingest_window(
        self,
        window_id: str,
        raw_readings: Sequence[ThermistorReading | Mapping[str, object]],
        cutoff_ts: float,
        season_day: int = 30,
        micro_batch_size: int = 4,
        expected_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Execute batch-invariant micro-batch alignment and commit to SQLite WAL ledger."""
        readings = [
            item
            if isinstance(item, ThermistorReading)
            else parse_readings_payload([item])[0]
            for item in raw_readings
        ]
        ingestor = BoreholeFrameIngestor(CutoffPolicy(cutoff_ts=cutoff_ts))
        bundle = ingestor.ingest(window_id, readings)

        active_cal = self._store.get_active_calibration()
        params = active_cal.to_params()
        target_epoch = params.calibration_epoch if expected_epoch is None else int(expected_epoch)

        chunks = partition_into_micro_batches(bundle.records, micro_batch_size)
        moment_tables = [
            compute_stratum_moments(chunk, self._normalizer.config) for chunk in chunks
        ]
        merged_moments = merge_stratum_tables(
            moment_tables,
            variance_floor=self._normalizer.config.variance_floor,
        )

        fold_tables: list[dict[str, SectionFoldState]] = []
        for chunk in chunks:
            norm_report = self._normalizer.normalize_with_moments(chunk, merged_moments)
            deltas = build_section_deltas(
                bundle.window_id,
                norm_report.points,
                params.conductance_coeff,
                params.bias_offset,
            )
            fold_tables.append(self._folder.fold_deltas(deltas))

        merged_folds = self._folder.merge_tables(fold_tables)
        signals = build_health_signals(merged_folds, calibration_epoch=target_epoch)
        verdict = self._arbiter.evaluate(
            signals,
            ArbiterPolicy(expected_epoch=params.calibration_epoch),
        )

        accum = self._scheduler.begin_window(params.calibration_epoch)
        for table in fold_tables:
            accum = self._scheduler.accumulate_table(
                accum,
                table,
                batch_epoch=target_epoch,
                section_weights=verdict.section_weights,
            )
        step = self._scheduler.commit_step(params, accum, season_day=season_day, advance_epoch=True)

        agg_fold = SectionFoldState(
            section_id="ALL",
            grad_c=accum.grad_c,
            grad_b=accum.grad_b,
            loss_sum=accum.loss_sum,
            weight_sum=accum.weight_sum,
            temp_sum=CompensatedPair(),
            active_count=accum.total_active_samples,
            canonical_digest=bundle.canonical_digest[:24],
            entry_count=len(bundle.records),
        )
        commit = self._store.commit_window(
            window_id=bundle.window_id,
            expected_epoch=target_epoch,
            updated_params=step.updated_params,
            payload_digest=bundle.canonical_digest,
            aggregate_fold=agg_fold,
        )
        if not commit.idempotent_replay:
            self._window_section_folds[bundle.window_id] = merged_folds
            self._cumulative_folds = self._folder.merge_tables(
                [self._cumulative_folds, merged_folds]
            )

        return {
            "window_id": commit.window_id,
            "calibration_epoch": commit.calibration.calibration_epoch,
            "idempotent_replay": commit.idempotent_replay,
            "conductance_coeff": round(commit.calibration.conductance_coeff, 10),
            "bias_offset": round(commit.calibration.bias_offset, 10),
            "step_index": commit.calibration.step_index,
            "learning_rate": round(step.learning_rate, 8),
            "mean_loss": round(step.mean_loss, 10),
            "was_clipped": step.was_clipped,
            "active_count": len(bundle.records),
            "raw_count": bundle.raw_count,
            "rejected_future_count": bundle.rejected_future_count,
            "masked_probe_count": bundle.masked_probe_count,
            "masked_padding_count": bundle.masked_padding_count,
            "canonical_digest": bundle.canonical_digest,
            "arbiter_summary": {
                "section_weights": {k: round(v, 8) for k, v in verdict.section_weights.items()},
                "quarantined_sections": list(verdict.quarantined_sections),
                "attenuated_sections": list(verdict.attenuated_sections),
                "rejected_stale_sections": list(verdict.rejected_stale_sections),
            },
        }

    def retract_window(self, window_id: str, reason: str = "late_borehole_fault") -> dict[str, Any]:
        """Retract a committed window, cancel its folded deltas, and advance the epoch fence."""
        retraction = self._store.retract_window(window_id, reason=reason)
        if window_id in self._window_section_folds:
            self._cumulative_folds = self._folder.retract_window(
                self._cumulative_folds,
                self._window_section_folds.pop(window_id),
            )
        return {
            "retracted_window_id": retraction.window_id,
            "retracted_at_epoch": retraction.retracted_at_epoch,
            "new_epoch": retraction.new_calibration.calibration_epoch,
            "conductance_coeff": round(retraction.new_calibration.conductance_coeff, 10),
            "bias_offset": round(retraction.new_calibration.bias_offset, 10),
            "reason": retraction.reason,
        }

    def rollback_to_epoch(self, target_epoch: int, reason: str = "operator_rollback") -> dict[str, Any]:
        """Roll back conductance parameters to target_epoch while advancing the epoch fence."""
        rb = self._store.rollback_to_epoch(target_epoch, reason=reason)
        for wid in rb.rolled_back_windows:
            if wid in self._window_section_folds:
                self._cumulative_folds = self._folder.retract_window(
                    self._cumulative_folds,
                    self._window_section_folds.pop(wid),
                )
        return {
            "restored_from_epoch": rb.restored_from_epoch,
            "previous_active_epoch": rb.previous_active_epoch,
            "new_epoch": rb.new_calibration.calibration_epoch,
            "conductance_coeff": round(rb.new_calibration.conductance_coeff, 10),
            "bias_offset": round(rb.new_calibration.bias_offset, 10),
            "rolled_back_windows": list(rb.rolled_back_windows),
            "reason": rb.reason,
        }

    def get_status(self) -> dict[str, Any]:
        """Return active calibration, ledger counts, retractions, and section fold summary."""
        summary = self._store.summarize_status()
        summary["retracted_history"] = list(self._store.list_retracted_windows())
        summary["tracked_sections"] = {
            sec: {
                "active_count": st.active_count,
                "grad_c": round(st.grad_c.value, 10),
                "grad_b": round(st.grad_b.value, 10),
                "mean_loss": round(st.mean_loss, 10),
            }
            for sec, st in sorted(self._cumulative_folds.items())
        }
        return summary

    def ingest_payload_dict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Helper used by HTTP API and CLI to ingest a decoded JSON dictionary."""
        if not isinstance(payload, Mapping):
            raise ValueError("Payload must be a JSON object")
        window_id = str(payload.get("window_id", "")).strip()
        if not window_id:
            raise ValueError("Missing non-empty 'window_id'")
        if "cutoff_ts" not in payload:
            raise ValueError("Missing required 'cutoff_ts'")
        cutoff_ts = float(payload["cutoff_ts"])
        season_day = int(payload.get("season_day", 30))
        micro_batch_size = int(payload.get("micro_batch_size", 4))
        expected_epoch = payload.get("expected_epoch")
        if expected_epoch is not None:
            expected_epoch = int(expected_epoch)
        raw_readings = payload.get("readings")
        if not isinstance(raw_readings, list):
            raise ValueError("'readings' must be a JSON array")
        return self.ingest_window(
            window_id=window_id,
            raw_readings=raw_readings,
            cutoff_ts=cutoff_ts,
            season_day=season_day,
            micro_batch_size=micro_batch_size,
            expected_epoch=expected_epoch,
        )

    @staticmethod
    def load_sample_payload(path: str | Path) -> dict[str, Any]:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Sample file {path} must contain a JSON object")
        return raw


def dataclass_to_jsonable(obj: Any) -> Any:
    """Convert dataclass results cleanly into JSON-serializable structures."""
    return asdict(obj)
