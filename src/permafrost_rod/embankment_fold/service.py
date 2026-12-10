"""Compensated double-component pair fold with canonical key ordering and exact retraction."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, Mapping, Sequence

from permafrost_rod.frost_band_norm.contracts import NormalizedPoint

from .contracts import (
    CompensatedPair,
    FoldDigestMismatchError,
    SectionDelta,
    SectionFoldState,
)


def two_sum(a: float, b: float) -> tuple[float, float]:
    """Exact error-free transformation returning (primary_sum, rounding_error)."""
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    return s, err


def add_float_to_pair(pair: CompensatedPair, term: float) -> CompensatedPair:
    """Fold a scalar float into a CompensatedPair while preserving rounding error."""
    s, e = two_sum(pair.primary, term)
    r = pair.residual + e
    p_out, r_out = two_sum(s, r)
    return CompensatedPair(primary=p_out, residual=r_out)


def merge_pairs(left: CompensatedPair, right: CompensatedPair) -> CompensatedPair:
    """Associatively combine two CompensatedPair accumulators."""
    s, e1 = two_sum(left.primary, right.primary)
    t, e2 = two_sum(left.residual, right.residual)
    c = e1 + t
    p_mid, r_mid = two_sum(s, c)
    p_out, r_out = two_sum(p_mid, r_mid + e2)
    return CompensatedPair(primary=p_out, residual=r_out)


def negate_pair(pair: CompensatedPair) -> CompensatedPair:
    """Exact arithmetic negation of a CompensatedPair for retraction cancellation."""
    return CompensatedPair(primary=-pair.primary, residual=-pair.residual)


def negate_delta(delta: SectionDelta) -> SectionDelta:
    """Construct the exact additive inverse of a SectionDelta for window retraction."""
    return SectionDelta(
        section_id=delta.section_id,
        borehole_id=delta.borehole_id,
        rod_id=delta.rod_id,
        depth_key=delta.depth_key,
        window_id=delta.window_id,
        grad_conductance=-delta.grad_conductance,
        grad_bias=-delta.grad_bias,
        loss_contrib=-delta.loss_contrib,
        weight_contrib=-delta.weight_contrib,
        temp_c=-delta.temp_c,
        active_count=-delta.active_count,
        sign=-delta.sign,
    )


def canonical_delta_key(delta: SectionDelta) -> tuple[str, str, str, int, str, int]:
    """Deterministic key ensuring order-invariant folding across shuffles and shards."""
    return (
        delta.section_id,
        delta.borehole_id,
        delta.rod_id,
        delta.depth_key,
        delta.window_id,
        delta.sign,
    )


def _fold_digest(
    section_id: str,
    grad_c: CompensatedPair,
    grad_b: CompensatedPair,
    loss_sum: CompensatedPair,
    active_count: int,
) -> str:
    payload = {
        "section_id": section_id,
        "grad_c": round(grad_c.value, 11),
        "grad_b": round(grad_b.value, 11),
        "loss": round(loss_sum.value, 11),
        "active_count": active_count,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def build_section_deltas(
    window_id: str,
    points: Sequence[NormalizedPoint],
    conductance_coeff: float,
    bias_offset: float,
) -> tuple[SectionDelta, ...]:
    """Compute per-point conductance-decay gradients and squared-error loss terms."""
    deltas: list[SectionDelta] = []
    for pt in points:
        rec = pt.reading
        if rec.is_padding or not rec.probe_active or pt.effective_weight <= 0.0:
            continue
        pred = conductance_coeff * pt.thermal_feature + bias_offset
        err = pred - pt.target_conductance_signal
        w = pt.effective_weight
        grad_c = 2.0 * w * err * pt.thermal_feature
        grad_b = 2.0 * w * err
        loss = w * err * err
        deltas.append(
            SectionDelta(
                section_id=rec.section_id,
                borehole_id=rec.borehole_id,
                rod_id=rec.rod_id,
                depth_key=round(rec.depth_m * 10000.0),
                window_id=window_id,
                grad_conductance=grad_c,
                grad_bias=grad_b,
                loss_contrib=loss,
                weight_contrib=w,
                temp_c=rec.temp_c,
                active_count=1,
                sign=1,
            )
        )
    deltas.sort(key=canonical_delta_key)
    return tuple(deltas)


def merge_section_folds(
    left: SectionFoldState,
    right: SectionFoldState,
) -> SectionFoldState:
    """Associatively merge two SectionFoldState objects for the same embankment section."""
    if left.section_id != right.section_id:
        raise FoldDigestMismatchError(
            f"Cannot merge section '{left.section_id}' with '{right.section_id}'"
        )
    grad_c = merge_pairs(left.grad_c, right.grad_c)
    grad_b = merge_pairs(left.grad_b, right.grad_b)
    loss_sum = merge_pairs(left.loss_sum, right.loss_sum)
    weight_sum = merge_pairs(left.weight_sum, right.weight_sum)
    temp_sum = merge_pairs(left.temp_sum, right.temp_sum)
    active_count = left.active_count + right.active_count
    entry_count = left.entry_count + right.entry_count
    return SectionFoldState(
        section_id=left.section_id,
        grad_c=grad_c,
        grad_b=grad_b,
        loss_sum=loss_sum,
        weight_sum=weight_sum,
        temp_sum=temp_sum,
        active_count=active_count,
        canonical_digest=_fold_digest(left.section_id, grad_c, grad_b, loss_sum, active_count),
        entry_count=entry_count,
    )


class EmbankmentFolder:
    """Order-, partition-, and shard-invariant compensated reducer across embankment sections."""

    def empty_section(self, section_id: str) -> SectionFoldState:
        zero = CompensatedPair(0.0, 0.0)
        return SectionFoldState(
            section_id=section_id,
            grad_c=zero,
            grad_b=zero,
            loss_sum=zero,
            weight_sum=zero,
            temp_sum=zero,
            active_count=0,
            canonical_digest=_fold_digest(section_id, zero, zero, zero, 0),
            entry_count=0,
        )

    def fold_deltas(self, deltas: Iterable[SectionDelta]) -> dict[str, SectionFoldState]:
        """Canonically sort and fold deltas into per-section CompensatedPair states."""
        ordered = sorted(deltas, key=canonical_delta_key)
        grouped: dict[str, list[SectionDelta]] = {}
        for item in ordered:
            grouped.setdefault(item.section_id, []).append(item)

        result: dict[str, SectionFoldState] = {}
        for section_id, items in sorted(grouped.items()):
            grad_c = CompensatedPair()
            grad_b = CompensatedPair()
            loss_sum = CompensatedPair()
            weight_sum = CompensatedPair()
            temp_sum = CompensatedPair()
            active_count = 0
            for d in items:
                grad_c = add_float_to_pair(grad_c, d.grad_conductance)
                grad_b = add_float_to_pair(grad_b, d.grad_bias)
                loss_sum = add_float_to_pair(loss_sum, d.loss_contrib)
                weight_sum = add_float_to_pair(weight_sum, d.weight_contrib)
                temp_sum = add_float_to_pair(temp_sum, d.temp_c)
                active_count += d.active_count
            result[section_id] = SectionFoldState(
                section_id=section_id,
                grad_c=grad_c,
                grad_b=grad_b,
                loss_sum=loss_sum,
                weight_sum=weight_sum,
                temp_sum=temp_sum,
                active_count=active_count,
                canonical_digest=_fold_digest(section_id, grad_c, grad_b, loss_sum, active_count),
                entry_count=len(items),
            )
        return result

    def merge_tables(
        self,
        tables: Sequence[Mapping[str, SectionFoldState]],
    ) -> dict[str, SectionFoldState]:
        """Merge multiple shard or micro-batch section tables in canonical section order."""
        all_sections = sorted({sec for table in tables for sec in table})
        merged: dict[str, SectionFoldState] = {}
        for section_id in all_sections:
            acc = self.empty_section(section_id)
            for table in tables:
                if section_id in table:
                    acc = merge_section_folds(acc, table[section_id])
            merged[section_id] = acc
        return merged

    def retract_window(
        self,
        current_table: Mapping[str, SectionFoldState],
        retracted_table: Mapping[str, SectionFoldState],
    ) -> dict[str, SectionFoldState]:
        """Cancel a previously folded window table using exact negated CompensatedPairs."""
        updated = dict(current_table)
        for section_id, snap in sorted(retracted_table.items()):
            neg_state = SectionFoldState(
                section_id=section_id,
                grad_c=negate_pair(snap.grad_c),
                grad_b=negate_pair(snap.grad_b),
                loss_sum=negate_pair(snap.loss_sum),
                weight_sum=negate_pair(snap.weight_sum),
                temp_sum=negate_pair(snap.temp_sum),
                active_count=-snap.active_count,
                canonical_digest="",
                entry_count=snap.entry_count,
            )
            base = updated.get(section_id, self.empty_section(section_id))
            updated[section_id] = merge_section_folds(base, neg_state)
        return updated
