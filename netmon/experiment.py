"""Comparison harness: merged vs per-member estimation over the same traffic.

For each seed the simulator emits one batch of traffic that swaps between two
members.  The *same* generated batch is replayed through three estimators and
each is scored against the simulator's full packet counts:

* ``merged``        -- pooled, ownership-aware, with an honest overlap band and
                       un-attributable intervals (the recommended estimator);
* ``per_member``    -- each member estimated alone and summed (double-counts
                       overlap, no band, no un-attributable time);
* ``counter_blind`` -- per-member but assuming a monotonic port counter, so a
                       reconnect that restarts the counter silently drops the
                       post-reset samples.

Reported per estimator: relative error, whether the truth lies in the band, the
coverage of reported un-attributable time versus the simulator's true
unobserved windows, and retained-state overhead.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field

from .collector import Collector
from .simulate import Generated, simulate


def _rel_err(est: float, truth: float) -> float:
    if truth == 0:
        return 0.0 if est == 0 else float("inf")
    return (est - truth) / truth


def _overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Total length of the intersection of two window sets."""
    total = 0.0
    for a0, a1 in a:
        for b0, b1 in b:
            total += max(0.0, min(a1, b1) - max(a0, b0))
    return total


@dataclass
class FlowScore:
    flow_id: str
    truth: int
    observed: int
    overlap: int
    unobserved: int
    merged: float
    merged_band: float
    merged_lo: float
    merged_hi: float
    per_member: float
    counter_blind: float
    counter_blind_dropped: int
    merged_unattr_s: float
    true_unobs_s: float
    unattr_hit_s: float

    def row(self) -> dict:
        obs = self.observed
        return {
            "flow": self.flow_id,
            "truth_total": self.truth,
            "truth_observed": obs,
            "truth_overlap": self.overlap,
            "truth_unobserved": self.unobserved,
            "merged_est": round(self.merged, 1),
            "merged_err": round(_rel_err(self.merged, obs), 4),
            "merged_band": round(self.merged_band, 1),
            # the band should bracket the double-count it exists to represent:
            # low end ~= distinct observed, high end ~= per-member sum
            "band_lo_covers_observed": self.merged_lo <= obs + 1e-6,
            "band_hi_covers_per_member": self.merged_hi + 1e-6 >= self.per_member,
            "per_member_est": round(self.per_member, 1),
            "per_member_err": round(_rel_err(self.per_member, obs), 4),
            "counter_blind_est": round(self.counter_blind, 1),
            "counter_blind_err": round(_rel_err(self.counter_blind, obs), 4),
            "counter_blind_dropped_samples": self.counter_blind_dropped,
            "merged_unattr_s": round(self.merged_unattr_s, 1),
            "true_unobserved_s": round(self.true_unobs_s, 1),
            "unattr_hit_s": round(self.unattr_hit_s, 1),
            "unattr_hit_rate": round(self.unattr_hit_s / self.true_unobs_s, 4) if self.true_unobs_s > 0 else 1.0,
        }


def score_generated(g: Generated) -> list[FlowScore]:
    col = Collector()
    col.ingest_many(g.records)
    col.finalize(g.obs_end)
    out: list[FlowScore] = []
    for f in sorted(g.truth):
        t = g.truth[f]
        m = col.estimate_merged(f)
        pm = col.estimate_per_member(f)
        cb = col.estimate_counter_blind(f)
        true_windows = [(a, b) for a, b in t.unobserved_windows if b > a]
        true_unobs_s = sum(b - a for a, b in true_windows)
        est_windows = [(iv.start, iv.end) for iv in m.unattributable]
        out.append(
            FlowScore(
                flow_id=f,
                truth=t.total_packets,
                observed=t.observed_packets,
                overlap=t.overlap_packets,
                unobserved=t.unobserved_packets,
                merged=m.point,
                merged_band=m.band,
                merged_lo=m.lo,
                merged_hi=m.hi,
                per_member=pm.point,
                counter_blind=cb.point,
                counter_blind_dropped=col.last_counter_blind_dropped,
                merged_unattr_s=m.unattributable_s,
                true_unobs_s=true_unobs_s,
                unattr_hit_s=_overlap(est_windows, true_windows),
            )
        )
    return out


@dataclass
class Summary:
    seeds: int
    per_estimator: dict = field(default_factory=dict)
    flows: list = field(default_factory=list)
    overhead_merged: dict = field(default_factory=dict)
    overhead_per_member: dict = field(default_factory=dict)
    overhead_streaming: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "seeds": self.seeds,
            "per_estimator": self.per_estimator,
            "overhead": {
                "merged": self.overhead_merged,
                "per_member": self.overhead_per_member,
                "streaming_running_sum": self.overhead_streaming,
            },
            "flows": self.flows,
        }


def _agg(vals: list[float]) -> dict:
    vals = [v for v in vals if v == v and abs(v) != float("inf") and abs(v) != float("-inf")]
    if not vals:
        return {"mean": 0.0, "median": 0.0, "max_abs": 0.0, "n": 0}
    return {
        "mean": statistics.fmean(vals),
        "median": statistics.median(vals),
        "max_abs": max(abs(v) for v in vals),
        "n": len(vals),
    }


def run(
    seeds: int = 25,
    base_seed: int = 1,
    sampling_p: float = 0.02,
    rate: float = 40.0,
    duration: float = 600.0,
    flows: list[str] | None = None,
    batch_size: int = 8,
    as_json: bool = True,
) -> Summary:
    all_rows: list[FlowScore] = []
    merged_ovh: list[dict] = []
    pm_ovh: list[dict] = []
    stream_ovh: list[dict] = []
    band_lo_ok = 0
    band_total = 0
    for i in range(seeds):
        g = simulate(
            seed=base_seed + i,
            sampling_p=sampling_p,
            rate=rate,
            duration=duration,
            flows=flows,
            batch_size=batch_size,
        )
        rows = score_generated(g)
        all_rows.extend(rows)
        col = Collector()
        # Feed the same records over the wire as JSON lines so bytes_in and the
        # retained-state accounting reflect the real serialised payload.
        if as_json:
            col.ingest_many(r if isinstance(r, str) else json.dumps(r, sort_keys=True) for r in g.records)
        else:
            col.ingest_many(g.records)
        col.finalize(g.obs_end)
        merged_ovh.append(col.overhead().to_dict())
        pm_ovh.append(col.per_member_overhead().to_dict())
        stream_ovh.append(col.streaming_overhead().to_dict())
        for r in rows:
            band_total += 1
            band_lo_ok += r.merged_lo <= r.observed + 1e-6

    def errs(attr: str) -> list[float]:
        return [_rel_err(getattr(r, attr), r.observed) for r in all_rows]

    # bias: signed mean error, and absolute-error stats
    per_est = {
        "merged": {
            **_agg(errs("merged")),
            "mean_abs_err": statistics.fmean(abs(e) for e in errs("merged")),
            "mean_band": statistics.fmean(r.merged_band for r in all_rows),
            "band_lo_covers_observed_rate": band_lo_ok / band_total if band_total else 0.0,
            "band_hi_equals_per_member_rate": statistics.fmean(
                1.0 if abs(r.merged_hi - r.per_member) < 1e-6 else 0.0 for r in all_rows
            ),
            "flows_with_band": sum(1 for r in all_rows if r.merged_band > 0),
            "mean_unattr_s": statistics.fmean(r.merged_unattr_s for r in all_rows),
            "mean_true_unobserved_s": statistics.fmean(r.true_unobs_s for r in all_rows),
            "mean_unattr_hit_rate": statistics.fmean(r.row()["unattr_hit_rate"] for r in all_rows),
        },
        "per_member": {
            **_agg(errs("per_member")),
            "mean_abs_err": statistics.fmean(abs(e) for e in errs("per_member")),
            "bias_double_count": statistics.fmean(
                _rel_err(r.per_member, r.observed) for r in all_rows
            ),
        },
        "counter_blind": {
            **_agg(errs("counter_blind")),
            "mean_abs_err": statistics.fmean(abs(e) for e in errs("counter_blind")),
            "total_samples_dropped": sum(r.counter_blind_dropped for r in all_rows),
            "flows_losing_samples": sum(1 for r in all_rows if r.counter_blind_dropped > 0),
        },
    }

    def mean_of(dicts: list[dict], key: str) -> float:
        return statistics.fmean(d[key] for d in dicts)

    summary = Summary(
        seeds=seeds,
        per_estimator=per_est,
        flows=[r.row() for r in all_rows],
        overhead_merged={
            "state_entries": mean_of(merged_ovh, "state_entries"),
            "retained_samples": mean_of(merged_ovh, "retained_samples"),
            "retained_segments": mean_of(merged_ovh, "retained_segments"),
            "retained_switches": mean_of(merged_ovh, "retained_switches"),
            "records_in": mean_of(merged_ovh, "records_in"),
            "bytes_in": mean_of(merged_ovh, "bytes_in"),
        },
        overhead_per_member={
            "state_entries": mean_of(pm_ovh, "state_entries"),
            "retained_samples": mean_of(pm_ovh, "retained_samples"),
            "retained_segments": mean_of(pm_ovh, "retained_segments"),
            "retained_switches": mean_of(pm_ovh, "retained_switches"),
            "records_in": mean_of(pm_ovh, "records_in"),
            "bytes_in": mean_of(pm_ovh, "bytes_in"),
        },
        overhead_streaming={
            "state_entries": mean_of(stream_ovh, "state_entries"),
            "retained_samples": mean_of(stream_ovh, "retained_samples"),
            "retained_segments": mean_of(stream_ovh, "retained_segments"),
            "retained_switches": mean_of(stream_ovh, "retained_switches"),
            "records_in": mean_of(stream_ovh, "records_in"),
            "bytes_in": mean_of(stream_ovh, "bytes_in"),
        },
    )
    return summary
