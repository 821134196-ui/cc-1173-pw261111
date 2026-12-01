"""Reconstruction of the authorised-owner timeline from switch events.

A switch at ``ts`` with overlap ``w`` is *make-before-break*: the old member may
still carry the flow until ``ts + w/2`` and the new member may already carry it
from ``ts - w/2``.  The overlap window is the only interval in which two
members are both authorised, and therefore the only source of legitimate
double observation.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import SwitchEvent

INF = float("inf")


@dataclass(frozen=True)
class Ownership:
    member: str
    start: float
    end: float

    def contains(self, ts: float, eps: float = 1e-9) -> bool:
        return self.start - eps <= ts <= self.end + eps


def build_ownership(switches: list[SwitchEvent], obs_end: float = INF) -> list[Ownership]:
    """Authorised-owner intervals for one flow, from its switch log.

    The first switch names the member that owned the flow before it
    (``member_from``), so ownership extends back to ``-inf``.  The final owner
    extends to ``obs_end``.
    """
    if not switches:
        return []
    ordered = sorted(switches, key=lambda e: (e.ts, e.member_to))
    first = ordered[0]
    intervals: list[Ownership] = [
        Ownership(first.member_from, -INF, first.ts + first.overlap_s / 2.0)
    ]
    for e in ordered:
        cutoff = e.ts + e.overlap_s / 2.0
        for i, iv in enumerate(intervals):
            if iv.member == e.member_from and iv.end > cutoff:
                intervals[i] = Ownership(iv.member, iv.start, cutoff)
        intervals.append(Ownership(e.member_to, e.ts - e.overlap_s / 2.0, obs_end))
    intervals = [iv for iv in intervals if iv.end > iv.start]
    intervals.sort(key=lambda iv: (iv.start, iv.end, iv.member))
    return intervals


def owners_at(intervals: list[Ownership], ts: float, eps: float = 1e-9) -> list[str]:
    out: list[str] = []
    for iv in intervals:
        if iv.contains(ts, eps) and iv.member not in out:
            out.append(iv.member)
    return out


def primary_at(intervals: list[Ownership], ts: float, eps: float = 1e-9) -> str | None:
    """Deterministic canonical owner for an instant.

    The member that began carrying the flow earliest is canonical; the later
    joiner (the make-before-break newcomer) is the potential duplicate.
    """
    cand = [iv for iv in intervals if iv.contains(ts, eps)]
    if not cand:
        return None
    cand.sort(key=lambda iv: (iv.start, -(iv.end - iv.start), iv.member))
    return cand[0].member


@dataclass(frozen=True)
class OverlapRegion:
    start: float
    end: float
    members: frozenset[str]

    def contains(self, ts: float, eps: float = 1e-9) -> bool:
        return self.start - eps <= ts <= self.end + eps


def overlap_regions(intervals: list[Ownership]) -> list[OverlapRegion]:
    """Maximal time regions where two or more members are simultaneously authorised.

    Regions are split on *time*, not on member set: a flow that switches
    A->B->A has two distinct overlap regions even though both involve ``{A,B}``.
    They must stay separate so each region's double-count bound is computed on
    its own traffic.
    """
    bounds = sorted({iv.start for iv in intervals} | {iv.end for iv in intervals})
    regions: list[OverlapRegion] = []
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2.0
        members = frozenset(iv.member for iv in intervals if iv.contains(mid))
        if len(members) < 2:
            continue
        if regions and regions[-1].members == members and abs(regions[-1].end - a) < 1e-9:
            prev = regions.pop()
            regions.append(OverlapRegion(prev.start, b, members))
        else:
            regions.append(OverlapRegion(a, b, members))
    return regions
