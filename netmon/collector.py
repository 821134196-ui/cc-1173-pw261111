"""Merging collector for two aggregating members.

Design goals, in the order the problem states them:

1. **Merge both members' sampling counts and switch events.**  Every sample is
   keyed by ``(member, seg_id, port_counter, flow_id)``.  The switch log
   reconstructs, per flow, which member was authorised to carry it at each
   instant, including the make-before-break overlap where *both* are.

2. **Old samples that arrive after a member exits are still worth counting.**
   A sample is kept as long as its timestamp lies inside its own segment's
   lifetime, whatever the delivery order and whether or not the member that
   emitted it has since gone away.  Redelivery is idempotent.

3. **A reconnected port counter may reset to zero.**  Nothing de-duplicates on
   ``port_counter`` alone.  Two samples that both carry ``port_counter == 0``
   have different ``seg_id`` values and are two real observations.
   ``estimate_counter_blind`` deliberately uses the wrong key to *measure* the
   loss from getting this wrong.

Estimators:

``estimate_merged``
    Pool every sample.  Traffic observed by exactly one member is counted once
    (including late records from a member that has since exited).  Traffic in a
    make-before-break overlap is reported as the midpoint of the honest band
    ``[max(per_member), sum(per_member)]`` and that band is exposed.  Stretches
    with no authorised owner, and silent open tails, are reported as
    un-attributable intervals.

``estimate_per_member``
    Sum each member's own Horvitz-Thompson estimate.  Cheap and order-free, but
    it counts overlap traffic twice -- it is the *upper* end of the merged band
    -- and it can express neither a lower bound nor an un-attributable interval.

``estimate_counter_blind``
    A per-member estimate that dedups on ``(member, port_counter)``.  Records a
    lower point estimate caused specifically by the counter reset, to quantify
    sample loss.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field

from .model import Config, Sample, SegmentClose, SwitchEvent
from .ownership import Ownership, build_ownership, overlap_regions, owners_at

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class Interval:
    """A stretch the collector cannot attribute traffic to."""

    start: float
    end: float
    reason: str  # "ownership_gap" | "open_tail"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "reason": self.reason,
        }


@dataclass
class Estimate:
    flow_id: str
    point: float
    lo: float
    hi: float
    estimator: str
    samples_used: int = 0
    ambiguous_samples: int = 0
    late_samples: int = 0
    segments: int = 0
    unattributable: list[Interval] = field(default_factory=list)

    @property
    def unattributable_s(self) -> float:
        return sum(iv.duration for iv in self.unattributable)

    @property
    def band(self) -> float:
        return max(0.0, self.hi - self.lo)

    def to_dict(self) -> dict:
        return {
            "flow_id": self.flow_id,
            "estimator": self.estimator,
            "point": self.point,
            "lo": self.lo,
            "hi": self.hi,
            "band": self.band,
            "samples_used": self.samples_used,
            "ambiguous_samples": self.ambiguous_samples,
            "late_samples": self.late_samples,
            "segments": self.segments,
            "unattributable_s": self.unattributable_s,
            "unattributable": [iv.to_dict() for iv in self.unattributable],
        }


@dataclass
class Overhead:
    """Retained-state and wire accounting, comparable across estimators."""

    records_in: int = 0
    bytes_in: int = 0
    samples: int = 0
    segment_closes: int = 0
    switches: int = 0
    state_entries: int = 0
    retained_samples: int = 0
    retained_segments: int = 0
    retained_switches: int = 0

    def to_dict(self) -> dict:
        return {
            "records_in": self.records_in,
            "bytes_in": self.bytes_in,
            "samples": self.samples,
            "segment_closes": self.segment_closes,
            "switches": self.switches,
            "state_entries": self.state_entries,
            "retained_samples": self.retained_samples,
            "retained_segments": self.retained_segments,
            "retained_switches": self.retained_switches,
        }


# ---------------------------------------------------------------------------
# Internal bookkeeping
# ---------------------------------------------------------------------------


@dataclass
class _Segment:
    member: str
    seg_id: int
    pid: int
    start: float
    end: float | None = None
    closed: bool = False

    def contains(self, ts: float) -> bool:
        if ts < self.start - 1e-9:
            return False
        if self.end is None:
            return True
        return ts <= self.end + 1e-9


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------


class Collector:
    """Ingests an arbitrary-order stream of member records and estimates flows."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()
        self._samples: dict[tuple, Sample] = {}
        self._segments: dict[tuple[str, int], _Segment] = {}
        self._switches: dict[str, list[SwitchEvent]] = defaultdict(list)
        self._switch_keys: set[tuple] = set()
        self._flows: set[str] = set()
        self._obs_end: float | None = None
        self._records_in = 0
        self._bytes_in = 0
        self._n_closes = 0
        self.last_counter_blind_dropped = 0
        # delivery order, to identify samples that arrive after their segment's
        # close event (a member exit) yet still carry valid observations
        self._seq = 0
        self._sample_arrival: dict[tuple, int] = {}
        self._close_arrival: dict[tuple[str, int], int] = {}

    # -- ingest ------------------------------------------------------------

    def ingest(self, record) -> bool:
        """Ingest one record (object, dict, or JSON line).  Order-independent."""
        self._records_in += 1
        self._seq += 1
        if isinstance(record, str):
            self._bytes_in += len(record.encode())
            record = json.loads(record)
        if isinstance(record, dict):
            kind = record.get("kind")
            body = {k: v for k, v in record.items() if k != "kind"}
            if kind == "sample":
                record = Sample(**body)
            elif kind == "close":
                record = SegmentClose(**body)
            elif kind == "switch":
                record = SwitchEvent(**body)
            else:
                raise ValueError(f"unrecognised record kind {kind!r}")

        if isinstance(record, Sample):
            return self._ingest_sample(record)
        if isinstance(record, SegmentClose):
            return self._ingest_close(record)
        if isinstance(record, SwitchEvent):
            return self._ingest_switch(record)
        raise TypeError(f"unsupported record type {type(record)!r}")

    def ingest_many(self, records) -> int:
        return sum(1 for r in records if self.ingest(r))

    def _ingest_sample(self, s: Sample) -> bool:
        key = (s.member, s.seg_id, s.port_counter, s.flow_id)
        if key in self._samples:
            return False
        self._samples[key] = s
        self._sample_arrival[key] = self._seq
        self._flows.add(s.flow_id)
        seg = self._segments.get((s.member, s.seg_id))
        if seg is None:
            self._segments[(s.member, s.seg_id)] = _Segment(
                s.member, s.seg_id, s.pid, s.seg_start_ts
            )
        else:
            seg.start = min(seg.start, s.seg_start_ts)
        return True

    def _ingest_close(self, c: SegmentClose) -> bool:
        self._close_arrival.setdefault((c.member, c.seg_id), self._seq)
        seg = self._segments.get((c.member, c.seg_id))
        if seg is None:
            seg = _Segment(c.member, c.seg_id, c.pid, c.seg_end_ts)
            self._segments[(c.member, c.seg_id)] = seg
        if seg.closed:
            seg.end = max(seg.end or c.seg_end_ts, c.seg_end_ts)
            return False
        seg.closed = True
        seg.end = c.seg_end_ts
        self._n_closes += 1
        return True

    def _ingest_switch(self, e: SwitchEvent) -> bool:
        key = (e.flow_id, e.ts, e.member_from, e.member_to, e.overlap_s)
        if key in self._switch_keys:
            return False
        self._switch_keys.add(key)
        self._switches[e.flow_id].append(e)
        self._flows.add(e.flow_id)
        return True

    def finalize(self, obs_end: float | None = None) -> None:
        """Freeze the observation window (needed for open-tail accounting)."""
        if obs_end is None:
            candidates = [s.ts for s in self._samples.values()]
            candidates += [seg.end for seg in self._segments.values() if seg.end is not None]
            obs_end = max(candidates, default=0.0)
        self._obs_end = float(obs_end)

    # -- ownership ---------------------------------------------------------

    def _ownership(self, flow_id: str) -> list[Ownership]:
        obs_end = self._obs_end if self._obs_end is not None else float("inf")
        return build_ownership(self._switches.get(flow_id, []), obs_end)

    # -- classification ----------------------------------------------------

    def _classify(self, flow_id: str):
        """Classify each de-duplicated sample of ``flow_id``.

        Kinds:
          ``certain``   -- emitter is the sole authorised owner
          ``ambiguous`` -- emitter is one of two authorised owners (overlap)
          ``orphan``    -- emitter not currently authorised but the sample lies
                           inside its own segment's life: a real late record
          ``invalid``   -- timestamp outside the emitter's segment life
        """
        intervals = self._ownership(flow_id)
        rows = []
        for s in self._samples.values():
            if s.flow_id != flow_id:
                continue
            seg = self._segments.get((s.member, s.seg_id))
            in_seg = seg.contains(s.ts) if seg is not None else True
            owners = owners_at(intervals, s.ts) if intervals else []
            if not owners:
                kind = "certain" if in_seg else "invalid"
            elif len(owners) == 1:
                kind = "certain" if s.member in owners else ("orphan" if in_seg else "invalid")
            else:
                kind = "ambiguous" if s.member in owners else ("orphan" if in_seg else "invalid")
            rows.append((s, kind, owners))
        return rows, intervals

    # -- coverage / un-attributable time ----------------------------------

    def _live_windows(self, member: str) -> list[tuple[float, float]]:
        """Union of the member's live segment windows, with +inf for open ones."""
        wins = [
            (seg.start, seg.end if seg.end is not None else float("inf"))
            for seg in self._segments.values()
            if seg.member == member
        ]
        wins.sort()
        merged: list[list[float]] = []
        for a, b in wins:
            if merged and a <= merged[-1][1] + self.config.eps:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return [(a, b) for a, b in merged]

    def _covered_windows(self, flow_id: str, intervals: list[Ownership]) -> list[tuple[float, float]]:
        """Instants at which *some authorised owner also had a live port*.

        This is the truly observable set: a flow can only be sampled while its
        owner is up.  When the owning member has restarted (no live segment),
        the traffic that would have crossed it is un-attributable time.
        """
        per_member_live = {m: self._live_windows(m) for m in {iv.member for iv in intervals}}
        covered: list[list[float]] = []
        for iv in intervals:
            for a, b in per_member_live.get(iv.member, []):
                a2, b2 = max(a, iv.start), min(b, iv.end)
                if b2 > a2:
                    covered.append([a2, b2])
        covered.sort()
        merged: list[list[float]] = []
        for a, b in covered:
            if merged and a <= merged[-1][1] + self.config.eps:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return [(a, b) for a, b in merged]

    def _coverage_gaps(self, flow_id: str, intervals: list[Ownership]) -> list[Interval]:
        """Time the flow could not have been observed by anyone.

        Coverage is ``owner authorised AND that owner's port alive``.  We report
        gaps over ``[first_sample, obs_end]``: before the first sample we cannot
        know the flow existed, but after it we can say that while an owner was
        merely *authorised* the flow was not necessarily observable.

        Two reasons are distinguished:

        * ``owner_down``  -- an interior gap bounded by samples: the flow was
          demonstrably active on both sides and nobody could see the middle.
        * ``silent_tail`` -- the tail from the last sample to the end of the
          window during which the only authorised owner had no live port.  We
          cannot prove traffic continued, but we also cannot attribute it.
        """
        ts_list = [s.ts for s in self._samples.values() if s.flow_id == flow_id]
        if not ts_list or not intervals:
            return []
        lo = min(ts_list)
        hi = self._obs_end if self._obs_end is not None else max(ts_list)
        if hi - lo < self.config.eps:
            return []
        covered = [
            (max(a, lo), min(b, hi))
            for a, b in self._covered_windows(flow_id, intervals)
            if min(b, hi) > max(a, lo)
        ]
        gaps: list[Interval] = []
        cursor = lo
        for a, b in covered:
            if a > cursor + self.config.eps:
                reason = "silent_tail" if cursor >= max(ts_list) - self.config.eps else "owner_down"
                gaps.append(Interval(cursor, a, reason))
            cursor = max(cursor, b)
        if cursor < hi - self.config.eps:
            reason = "silent_tail" if cursor >= max(ts_list) - self.config.eps else "owner_down"
            gaps.append(Interval(cursor, hi, reason))
        return gaps

    # -- estimators --------------------------------------------------------

    def flows(self) -> list[str]:
        return sorted(self._flows)

    def _arrived_after_close(self, s: Sample) -> bool:
        """True if the sample was delivered after its own segment's close record.

        This is the "member exited, its buffered sample arrived later" case: the
        record is out of order in delivery, but still a valid observation from a
        segment that was live when the sample was taken.
        """
        cl = self._close_arrival.get((s.member, s.seg_id))
        ar = self._sample_arrival.get((s.member, s.seg_id, s.port_counter, s.flow_id))
        return cl is not None and ar is not None and ar > cl

    @staticmethod
    def _region_index(regions, ts: float) -> int | None:
        for i, r in enumerate(regions):
            if r.contains(ts):
                return i
        return None

    def estimate_merged(self, flow_id: str) -> Estimate:
        rows, intervals = self._classify(flow_id)
        regions = overlap_regions(intervals)
        certain = 0.0
        # each overlap *region* (a contiguous instant where >=2 members are
        # authorised) is accounted separately; a flow that switches A->B->A has
        # two regions and they must not be pooled.
        overlap: list[dict[str, float]] = [defaultdict(float) for _ in regions]
        n_used = 0
        n_amb = 0
        n_late = 0
        segs: set[tuple[str, int]] = set()
        for s, kind, owners in rows:
            w = s.count / s.p_float
            if kind in ("certain", "orphan"):
                certain += w
                n_used += 1
                segs.add((s.member, s.seg_id))
                if self._arrived_after_close(s):
                    n_late += 1
            elif kind == "ambiguous":
                idx = self._region_index(regions, s.ts)
                if idx is None:  # shouldn't happen; fall back to pooled bound
                    overlap.append(defaultdict(float))
                    idx = len(overlap) - 1
                overlap[idx][s.member] += w
                n_amb += 1
                segs.add((s.member, s.seg_id))
                if self._arrived_after_close(s):
                    n_late += 1
            # "invalid": excluded, and reported via the un-attributable accounting

        ov_lo = ov_hi = 0.0
        for by_member in overlap:
            vals = list(by_member.values())
            ov_lo += max(vals) if vals else 0.0
            ov_hi += sum(vals)
        # Under make-before-break the same packets are mirrored to both members,
        # so the de-duplicated distinct count is the *max* per-member estimate
        # within each overlap region.  The band's upper end assumes every overlap
        # packet was seen only once.
        point = certain + ov_lo
        gaps = self._coverage_gaps(flow_id, intervals)
        return Estimate(
            flow_id=flow_id,
            point=point,
            lo=certain + ov_lo,
            hi=certain + ov_hi,
            estimator="merged",
            samples_used=n_used,
            ambiguous_samples=n_amb,
            late_samples=n_late,
            segments=len(segs),
            unattributable=gaps,
        )

    def estimate_per_member(self, flow_id: str) -> Estimate:
        per: dict[str, float] = defaultdict(float)
        segs: set[tuple[str, int]] = set()
        n = 0
        for s in self._samples.values():
            if s.flow_id != flow_id:
                continue
            per[s.member] += s.count / s.p_float
            segs.add((s.member, s.seg_id))
            n += 1
        point = sum(per.values())
        return Estimate(
            flow_id=flow_id,
            point=point,
            lo=point,
            hi=point,
            estimator="per_member",
            samples_used=n,
            segments=len(segs),
        )

    def estimate_counter_blind(self, flow_id: str) -> Estimate:
        """Estimate that treats the port counter as a monotonic per-port serial.

        The natural-but-wrong assumption: ``port_counter`` only increases, so a
        sample whose counter is below the high-water mark already seen is a
        stale duplicate and is dropped.  The counter is maintained *per port and
        shared across flows*, so the high-water mark must be per member (across
        all flows), not per (member, flow) -- otherwise the dedup is either
        vacuous (a flow never repeats a counter) or over-eager.  When the port
        reattaches and restarts its counter at 0, every sample until the counter
        climbs back past the old mark is discarded.

        The shortfall versus the merged estimate is the sample loss attributable
        to assuming a monotonic counter across a reset.
        """
        high_water: dict[str, int] = {}
        per: dict[str, float] = defaultdict(float)
        segs: set[tuple[str, int]] = set()
        n = 0
        dropped = 0
        rows = sorted(
            (s for s in self._samples.values() if s.flow_id == flow_id),
            key=lambda r: (r.ts, r.seg_id, r.port_counter),
        )
        for s in rows:
            hw = high_water.get(s.member, -1)
            if s.port_counter < hw:
                dropped += 1
                continue
            high_water[s.member] = max(hw, s.port_counter)
            per[s.member] += s.count / s.p_float
            segs.add((s.member, s.seg_id))
            n += 1
        point = sum(per.values())
        self.last_counter_blind_dropped = dropped
        return Estimate(
            flow_id=flow_id,
            point=point,
            lo=point,
            hi=point,
            estimator="counter_blind",
            samples_used=n,
            segments=len(segs),
        )

    # -- accounting --------------------------------------------------------

    def overhead(self) -> Overhead:
        """State the merged estimator retains: every sample, segment and switch."""
        return Overhead(
            records_in=self._records_in,
            bytes_in=self._bytes_in,
            samples=len(self._samples),
            segment_closes=self._n_closes,
            switches=len(self._switch_keys),
            state_entries=len(self._samples) + len(self._segments) + len(self._switch_keys),
            retained_samples=len(self._samples),
            retained_segments=len(self._segments),
            retained_switches=len(self._switch_keys),
        )

    def per_member_overhead(self) -> Overhead:
        """State a per-member estimator retains *if* it still dedups records.

        Per-(member, flow) running sums plus one key per record so redelivered /
        late records are counted once.  No segments or switches -- which is why
        it can report neither a bound nor an un-attributable interval.
        """
        agg = len({(s.member, s.flow_id) for s in self._samples.values()})
        keys = len(self._samples)
        return Overhead(
            records_in=self._records_in,
            bytes_in=self._bytes_in,
            samples=len(self._samples),
            segment_closes=self._n_closes,
            switches=len(self._switch_keys),
            state_entries=agg + keys,
            retained_samples=keys,
            retained_segments=0,
            retained_switches=0,
        )

    def streaming_overhead(self) -> Overhead:
        """State a naive per-member *running-sum* retains: one accumulator per
        ``(member, flow)`` and nothing else.

        The cheapest possible profile -- but it cannot tell a redelivered or
        late record from a fresh one, so old samples arriving after a member
        exits would be double-counted (or must be dropped).  It also cannot
        reconstruct overlap or un-attributable time.
        """
        agg = len({(s.member, s.flow_id) for s in self._samples.values()})
        return Overhead(
            records_in=self._records_in,
            bytes_in=self._bytes_in,
            samples=len(self._samples),
            segment_closes=self._n_closes,
            switches=len(self._switch_keys),
            state_entries=agg,
            retained_samples=0,
            retained_segments=0,
            retained_switches=0,
        )
