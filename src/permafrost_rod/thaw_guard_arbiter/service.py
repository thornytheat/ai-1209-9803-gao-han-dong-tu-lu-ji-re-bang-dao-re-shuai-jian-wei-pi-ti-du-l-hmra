"""Thaw-bulb outlier attenuation, quarantine gating, and extreme-logit safe normalization."""

from __future__ import annotations

import math
import statistics
from typing import Mapping, Sequence

from permafrost_rod.embankment_fold.contracts import SectionFoldState

from .contracts import (
    ArbiterPolicy,
    ArbiterVerdict,
    SectionDecision,
    SectionHealthSignal,
)


def safe_normalized_weights(
    logits: Sequence[float],
    temperature: float = 1.0,
) -> tuple[float, ...]:
    """Max-shifted log-domain probability normalization safe for extreme +/-1e4 logits."""
    if not logits:
        return ()
    temp = max(temperature, 1e-6)
    scaled: list[float] = []
    for raw in logits:
        if not math.isfinite(raw):
            scaled.append(-1e9)
        else:
            scaled.append(raw / temp)

    max_val = max(scaled)
    if not math.isfinite(max_val):
        uniform = 1.0 / len(scaled)
        return tuple(uniform for _ in scaled)

    shifted = [val - max_val for val in scaled]
    exp_terms = [math.exp(max(v, -700.0)) for v in shifted]
    denom = sum(exp_terms)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scaled)
        return tuple(uniform for _ in scaled)

    log_denom = math.log(denom)
    weights = [math.exp(max(v - log_denom, -700.0)) for v in shifted]
    total = sum(weights)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(scaled)
        return tuple(uniform for _ in scaled)
    return tuple(w / total for w in weights)


def build_health_signals(
    section_table: Mapping[str, SectionFoldState],
    calibration_epoch: int,
) -> tuple[SectionHealthSignal, ...]:
    """Derive deterministic SectionHealthSignal records from folded section states."""
    signals: list[SectionHealthSignal] = []
    for section_id in sorted(section_table):
        state = section_table[section_id]
        mean_loss = state.mean_loss
        mean_temp = state.mean_temp_c
        warm_excess = max(0.0, mean_temp + 1.2)
        thaw_index = 0.55 * warm_excess + 0.45 * math.sqrt(max(0.0, mean_loss))
        raw_logit = -1.6 * thaw_index - 0.8 * mean_loss
        signals.append(
            SectionHealthSignal(
                section_id=section_id,
                calibration_epoch=calibration_epoch,
                raw_anomaly_logit=raw_logit,
                residual_loss=mean_loss,
                active_count=state.active_count,
                thaw_bulb_index=thaw_index,
                mean_temp_c=mean_temp,
            )
        )
    return tuple(signals)


def _robust_loss_baseline(losses: Sequence[float]) -> tuple[float, float]:
    """Compute median and median-absolute-deviation scale for residual section losses."""
    finite_losses = [v for v in losses if math.isfinite(v) and v >= 0.0]
    if not finite_losses:
        return 0.0, 1.0
    med = statistics.median(finite_losses)
    deviations = [abs(v - med) for v in finite_losses]
    mad = statistics.median(deviations)
    scale = max(1.4826 * mad, max(med * 0.35, 1e-4))
    return med, scale


class ThawGuardArbiter:
    """Arbitrates embankment sections by rejecting stale epochs and isolating thaw-bulb outliers."""

    def evaluate(
        self,
        signals: Sequence[SectionHealthSignal],
        policy: ArbiterPolicy,
    ) -> ArbiterVerdict:
        """Classify each section as accepted, attenuated, quarantined, or rejected_stale."""
        ordered = sorted(signals, key=lambda s: s.section_id)
        stale_decisions: dict[str, SectionDecision] = {}
        eligible: list[SectionHealthSignal] = []

        for sig in ordered:
            if sig.calibration_epoch != policy.expected_epoch:
                stale_decisions[sig.section_id] = SectionDecision(
                    section_id=sig.section_id,
                    status="rejected_stale",
                    weight=0.0,
                    attenuation_factor=0.0,
                    reason=(
                        f"stale_epoch={sig.calibration_epoch} "
                        f"expected={policy.expected_epoch}"
                    ),
                )
            elif sig.active_count <= 0:
                stale_decisions[sig.section_id] = SectionDecision(
                    section_id=sig.section_id,
                    status="quarantined",
                    weight=0.0,
                    attenuation_factor=0.0,
                    reason="empty_active_samples",
                )
            else:
                eligible.append(sig)

        med_loss, loss_scale = _robust_loss_baseline([s.residual_loss for s in eligible])

        survivors: list[tuple[SectionHealthSignal, float, str, str]] = []
        quarantined_map: dict[str, SectionDecision] = {}

        for sig in eligible:
            robust_z = (sig.residual_loss - med_loss) / loss_scale if len(eligible) >= 3 else 0.0
            is_warm_thaw = sig.mean_temp_c >= policy.max_warm_temp_c
            if (
                sig.thaw_bulb_index >= policy.quarantine_thaw_index
                or is_warm_thaw
                or robust_z >= policy.quarantine_loss_ratio
            ):
                quarantined_map[sig.section_id] = SectionDecision(
                    section_id=sig.section_id,
                    status="quarantined",
                    weight=0.0,
                    attenuation_factor=0.0,
                    reason=(
                        f"thaw_bulb_quarantine(index={sig.thaw_bulb_index:.3f},"
                        f"temp={sig.mean_temp_c:.2f},z={robust_z:.2f})"
                    ),
                )
            elif sig.thaw_bulb_index >= policy.attenuate_thaw_index or robust_z >= 2.2:
                span = max(policy.quarantine_thaw_index - policy.attenuate_thaw_index, 1e-6)
                severity = min(1.0, max(0.0, (sig.thaw_bulb_index - policy.attenuate_thaw_index) / span))
                floor = min(max(policy.attenuation_floor, 0.05), 0.95)
                factor = max(floor, 1.0 - (1.0 - floor) * severity)
                survivors.append((sig, factor, "attenuated", "thaw_bulb_attenuated"))
            else:
                survivors.append((sig, 1.0, "accepted", "healthy_permafrost_section"))

        raw_logits = [
            item[0].raw_anomaly_logit + math.log(max(item[1], 1e-9))
            for item in survivors
        ]
        norm_weights = safe_normalized_weights(raw_logits, temperature=policy.temperature)

        final_map: dict[str, SectionDecision] = {}
        final_map.update(stale_decisions)
        final_map.update(quarantined_map)
        for (sig, factor, status, reason), weight in zip(survivors, norm_weights):
            final_map[sig.section_id] = SectionDecision(
                section_id=sig.section_id,
                status=status,
                weight=weight,
                attenuation_factor=factor,
                reason=reason,
            )

        decisions = tuple(final_map[sec] for sec in sorted(final_map))
        section_weights = {d.section_id: d.weight for d in decisions}
        quarantined = tuple(d.section_id for d in decisions if d.status == "quarantined")
        attenuated = tuple(d.section_id for d in decisions if d.status == "attenuated")
        rejected_stale = tuple(d.section_id for d in decisions if d.status == "rejected_stale")
        return ArbiterVerdict(
            expected_epoch=policy.expected_epoch,
            decisions=decisions,
            section_weights=section_weights,
            quarantined_sections=quarantined,
            attenuated_sections=attenuated,
            rejected_stale_sections=rejected_stale,
            weight_sum=sum(section_weights.values()),
        )
