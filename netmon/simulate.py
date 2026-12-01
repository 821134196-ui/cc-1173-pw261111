"""Synthetic two-member aggregation, with ground truth.

Produces one batch of traffic whose flows move between member ``A`` and member
``B``.  Each member samples at ``p``, batches sampled packets, and exposes a
per-flow emission counter on the port (``port_counter``) that **restarts at 0
when the port reattaches** after a restart.  Member restarts also close the
current segment (samples still in flight are delivered late, after the close
and after the member is back), and create a stretch of time in which a flow
owned by that member is observed by nobody.

The generator returns:

* ``records`` -- the wire records (samples, segment closes, switch events) in
  delivery order, deliberately jittered and late;
* ``truth``   -- per-flow full packet counts and the exact unobserved windows,
  so an estimate can be checked without trusting the collector;
* ``sampled`` -- the distinct packets actually sampled, for reference.
"""

from __future__ import annotations

import json
import random
from bisect import bisect_right
from dataclasses import dataclass, field
from decimal import Decimal

from .model import Sample, SegmentClose, SwitchEvent
from .ownership import build_ownership, owners_at


@dataclass
class FlowTruth:
    flow_id: str
    total_packets: int = 0
    observed_packets: int = 0  # carried by >=1 up member
    overlap_packets: int = 0  # carried by 2 members at once
    unobserved_packets: int = 0  # carried by nobody (owner down)
    per_member_packets: dict[str, int] = field(default_factory=dict)
    unobserved_windows: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "flow_id": self.flow_id,
            "total_packets": self.total_packets,
            "observed_packets": self.observed_packets,
            "overlap_packets": self.overlap_packets,
            "unobserved_packets": self.unobserved_packets,
            "per_member_packets": dict(self.per_member_packets),
            "unobserved_windows": [list(w) for w in self.unobserved_windows],
        }


@dataclass
class Generated:
    records: list[dict]
    truth: dict[str, FlowTruth]
    obs_end: float
    meta: dict = field(default_factory=dict)

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in self.records)


@dataclass
class _Seg:
    member: str
    seg_id: int
    pid: int
    start: float
    end: float | None

    def contains(self, t: float) -> bool:
        if t < self.start:
            return False
        return self.end is None or t <= self.end


DEFAULT_SWITCH_PLAN = {
    # (t_frac, member_from, member_to, overlap_s) -- wide make-before-break so
    # both members genuinely observe the same packets for a while.
    "f0": [(0.55, "A", "B", 120.0)],
    "f1": [(0.25, "A", "B", 120.0), (0.68, "B", "A", 120.0)],
    "f2": [(0.35, "A", "B", 120.0), (0.60, "B", "A", 120.0)],
    "f3": [(0.82, "A", "B", 120.0)],
}

DEFAULT_RESTARTS = {
    # (t_frac, downtime_s) for each member's port reattach.  Two things must
    # hold for the reset to be visible: the member must reconnect *inside* the
    # window, and the counter's pre-reset high-water mark must take longer to
    # climb back past than the remaining window allows -- otherwise the blind
    # dedup stops losing samples.
    "A": [(0.20, 60.0)],
    "B": [(0.75, 60.0)],
}


def _segments(members, restarts, duration):
    segs: dict[str, list[_Seg]] = {}
    for i, m in enumerate(members):
        out: list[_Seg] = []
        sid = 1
        t0 = 0.0
        for frac, down in restarts.get(m, []):
            t = frac * duration
            out.append(_Seg(m, sid, i + 1, t0, t))
            sid += 1
            t0 = t + down
        out.append(_Seg(m, sid, i + 1, t0, None))
        segs[m] = out
    return segs


def _active(seglist: list[_Seg], t: float) -> _Seg | None:
    for s in seglist:
        if s.contains(t):
            return s
    return None


def _merge_windows(times: list[float], gap: float = 1e-6) -> list[tuple[float, float]]:
    if not times:
        return []
    times = sorted(times)
    out = [[times[0], times[0]]]
    for t in times[1:]:
        if t <= out[-1][1] + gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out]


def simulate(
    seed: int = 0,
    duration: float = 600.0,
    flows: list[str] | None = None,
    rate: float = 40.0,
    sampling_p: float = 0.01,
    batch_size: int = 8,
    max_delay: float = 20.0,
    close_delay: float = 5.0,
    switch_plan: dict | None = None,
    restarts: dict | None = None,
    members: tuple[str, str] = ("A", "B"),
) -> Generated:
    flows = flows or ["f0", "f1", "f2", "f3"]
    switch_plan = DEFAULT_SWITCH_PLAN if switch_plan is None else switch_plan
    restarts = DEFAULT_RESTARTS if restarts is None else restarts
    rng = random.Random(seed * 1_000_003 + 17)

    # --- topology -------------------------------------------------------
    segs = _segments(members, restarts, duration)
    switches: dict[str, list[SwitchEvent]] = {}
    for f in flows:
        evs = [
            SwitchEvent(f, frac * duration, src, dst, overlap)
            for frac, src, dst, overlap in switch_plan.get(f, [])
        ]
        switches[f] = evs
    ownership = {f: build_ownership(switches[f], obs_end=duration) for f in flows}

    # --- traffic --------------------------------------------------------
    events: list[tuple[float, str]] = []
    for f in flows:
        t = 0.0
        while True:
            t += rng.expovariate(rate)
            if t > duration:
                break
            events.append((t, f))
    events.sort(key=lambda e: (e[0], e[1]))

    truth = {f: FlowTruth(f) for f in flows}
    unobs_times: dict[str, list[float]] = {f: [] for f in flows}
    batches: dict[tuple[str, int, str], list[float]] = {}
    # every packet routed through a port segment, for the cumulative port counter
    port_packets: dict[tuple[str, int], list[float]] = {}
    seg_by_key: dict[tuple[str, int], _Seg] = {
        (s.member, s.seg_id): s for lst in segs.values() for s in lst
    }

    for t, f in events:
        owners = owners_at(ownership[f], t)
        observers = [(m, _active(segs[m], t)) for m in owners]
        observers = [(m, s) for m, s in observers if s is not None]
        tr = truth[f]
        tr.total_packets += 1
        if not observers:
            tr.unobserved_packets += 1
            unobs_times[f].append(t)
            continue
        tr.observed_packets += 1
        if len(observers) >= 2:
            tr.overlap_packets += 1
        for m, s in observers:
            tr.per_member_packets[m] = tr.per_member_packets.get(m, 0) + 1
            port_packets.setdefault((m, s.seg_id), []).append(t)
            if rng.random() < sampling_p:
                batches.setdefault((m, s.seg_id, f), []).append(t)
    # --- emit samples ---------------------------------------------------
    # ``port_counter`` is the cumulative count of packets routed by the port
    # *within its current segment*: it restarts at 0 when the port reattaches.
    p_dec = Decimal(str(sampling_p))
    samples: list[Sample] = []
    for (m, seg_id, f), times in batches.items():
        seg = seg_by_key[(m, seg_id)]
        flush_ts = seg.end if seg.end is not None else duration
        chunks: list[tuple[float, int]] = []
        for i in range(0, len(times), batch_size):
            chunk = times[i : i + batch_size]
            emit_ts = chunk[-1] if len(chunk) == batch_size else max(chunk[-1], flush_ts)
            chunks.append((emit_ts, len(chunk)))
        port = port_packets[(m, seg_id)]
        for emit_ts, cnt in chunks:
            px = Decimal(cnt) / p_dec
            samples.append(
                Sample(
                    member=m,
                    seg_id=seg_id,
                    pid=seg.pid,
                    flow_id=f,
                    p=str(sampling_p),
                    count=cnt,
                    px=format(px, "f"),
                    port_counter=bisect_right(port, emit_ts),
                    ts=emit_ts,
                    seg_start_ts=seg.start,
                )
            )

    # --- closes and switches -------------------------------------------
    closes = [
        SegmentClose(s.member, s.seg_id, s.pid, s.end)
        for lst in segs.values()
        for s in lst
        if s.end is not None
    ]
    all_switches = [e for f in flows for e in switches[f]]

    # --- delivery order: jittered, late, out of order -------------------
    deliveries: list[tuple[float, int, dict]] = []
    for s in samples:
        d = s.ts + rng.uniform(0.0, max_delay)
        deliveries.append((d, 1, s.to_dict()))
    for c in closes:
        deliveries.append((c.seg_end_ts + close_delay + rng.uniform(0, 2), 0, c.to_dict()))
    for e in all_switches:
        deliveries.append((e.ts + rng.uniform(0, 2), 2, e.to_dict()))
    deliveries.sort(key=lambda x: (x[0], x[1]))
    records = [rec for _, _, rec in deliveries]

    for f in flows:
        truth[f].unobserved_windows = _merge_windows(unobs_times[f], gap=0.2)

    meta = {
        "seed": seed,
        "duration": duration,
        "flows": flows,
        "rate": rate,
        "sampling_p": sampling_p,
        "batch_size": batch_size,
        "members": list(members),
        "segments": {
            m: [{"seg_id": s.seg_id, "start": s.start, "end": s.end} for s in lst]
            for m, lst in segs.items()
        },
        "switches": [e.to_dict() for e in all_switches],
    }
    return Generated(records=records, truth=truth, obs_end=duration, meta=meta)
