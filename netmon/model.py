"""Wire format exchanged between an aggregating member and the collector.

Each member keeps one *segment* per physical port attach.  A segment is the
lifetime of a port counter between resets: member restart, link flap, or
counter wrap closes the current segment and opens a new one whose
``port_counter`` restarts at 0.

That reset is exactly why two samples for the same flow can legitimately carry
the same ``port_counter`` -- they belong to different segments and both are
real observations.  The collector therefore keys everything by
``(member, seg_id)`` and never de-duplicates on ``port_counter``.

A sample aggregates ``count`` sampled packets and reports the pointwise
(Horvitz-Thompson) estimate ``px = count / p`` for that batch.  ``count`` and
``px`` travel as exact decimal strings so the collector does not inherit float
rounding from a member.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

SCHEMA_VERSION = "netmon/aggregator-collector/1"


@dataclass(frozen=True)
class Sample:
    """One sampling emission from an aggregating member.

    ``ts`` is the member-local time at which the batch was completed.  A sample
    can reach the collector *after* its member has exited or after the segment
    close event: buffered / in-flight records are still valid observations and
    must be counted (see ``Collector.ingest``).

    ``seg_start_ts`` lets the collector reconstruct the segment interval even if
    the close event is lost.  ``port_counter`` is the *cumulative routed packet*
    counter of the port at emission time; it restarts at 0 on a new segment.
    """

    member: str
    seg_id: int
    pid: int
    flow_id: str
    p: str
    count: int
    px: str
    port_counter: int
    ts: float
    seg_start_ts: float

    def __post_init__(self) -> None:
        if not (0.0 < float(self.p) <= 1.0):
            raise ValueError(f"sampling probability p={self.p!r} outside (0, 1]")
        if self.count < 0:
            raise ValueError("negative count")
        if self.port_counter < 0:
            raise ValueError("negative port_counter")
        if self.ts < self.seg_start_ts:
            raise ValueError("sample emitted before its segment started")

    @property
    def px_float(self) -> float:
        return float(self.px)

    @property
    def p_float(self) -> float:
        return float(self.p)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = "sample"
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, blob: str) -> "Sample":
        raw = json.loads(blob)
        raw.pop("kind", None)
        return cls(**raw)


@dataclass(frozen=True)
class SegmentClose:
    """A member closed a segment (port reset, restart, link flap, shutdown).

    ``seg_end_ts`` is the authoritative end of the segment.  Samples from that
    segment may still arrive after this event; the collector attaches them to
    the closed segment by ``(member, seg_id)`` and counts them.
    """

    member: str
    seg_id: int
    pid: int
    seg_end_ts: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = "close"
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, blob: str) -> "SegmentClose":
        raw = json.loads(blob)
        raw.pop("kind", None)
        return cls(**raw)


@dataclass(frozen=True)
class SwitchEvent:
    """A flow moved from ``member_from`` to ``member_to`` at ``ts``.

    ``overlap_s`` is the make-before-break window: traffic for the flow may be
    observable on *both* members for ``overlap_s`` seconds centred on ``ts``.
    This is the only source of legitimate double-observation.
    """

    flow_id: str
    ts: float
    member_from: str
    member_to: str
    overlap_s: float = 0.0

    def __post_init__(self) -> None:
        if self.member_from == self.member_to:
            raise ValueError("switch without a change of member")
        if self.overlap_s < 0:
            raise ValueError("negative overlap")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = "switch"
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, blob: str) -> "SwitchEvent":
        raw = json.loads(blob)
        raw.pop("kind", None)
        return cls(**raw)


@dataclass
class Config:
    """Collector configuration."""

    # Timestamps closer than this are treated as contiguous.  Covers float
    # noise, not real gaps.
    eps: float = 1e-9
