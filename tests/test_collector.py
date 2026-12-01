"""Tests for the merging collector.

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from netmon.collector import Collector
from netmon.model import Config, Sample, SegmentClose, SwitchEvent
from netmon.ownership import build_ownership, owners_at, primary_at


def sample(
    member,
    seg_id,
    flow,
    count,
    ts,
    seg_start=0.0,
    port_counter=0,
    p="1.0",
    pid=1,
):
    return Sample(
        member=member,
        seg_id=seg_id,
        pid=pid,
        flow_id=flow,
        p=p,
        count=count,
        px=str(count / float(p)),
        port_counter=port_counter,
        ts=ts,
        seg_start_ts=seg_start,
    )


class TestOwnership(unittest.TestCase):
    def test_overlap_window_has_two_owners(self):
        sw = [SwitchEvent("f", ts=100.0, member_from="A", member_to="B", overlap_s=20.0)]
        ivs = build_ownership(sw, obs_end=200.0)
        self.assertEqual(owners_at(ivs, 85.0), ["A"])
        self.assertCountEqual(owners_at(ivs, 100.0), ["A", "B"])
        self.assertEqual(owners_at(ivs, 115.0), ["B"])

    def test_primary_is_first_carrier(self):
        sw = [SwitchEvent("f", ts=100.0, member_from="A", member_to="B", overlap_s=20.0)]
        ivs = build_ownership(sw, obs_end=200.0)
        self.assertEqual(primary_at(ivs, 100.0), "A")


class TestIngest(unittest.TestCase):
    def test_order_independent(self):
        recs = [
            sample("A", 1, "f", 5, ts=10.0),
            SwitchEvent("f", ts=50.0, member_from="A", member_to="B"),
            sample("B", 1, "f", 7, ts=60.0),
            SegmentClose("A", 1, 1, 500.0),
        ]
        a = Collector()
        a.ingest_many(recs)
        a.finalize(100.0)
        b = Collector()
        b.ingest_many(reversed(recs))
        b.finalize(100.0)
        self.assertAlmostEqual(a.estimate_merged("f").point, 12.0)
        self.assertAlmostEqual(b.estimate_merged("f").point, 12.0)

    def test_redelivery_is_idempotent(self):
        s = sample("A", 1, "f", 5, ts=10.0)
        c = Collector()
        self.assertTrue(c.ingest(s))
        self.assertFalse(c.ingest(s))
        self.assertEqual(c.estimate_merged("f").point, 5.0)

    def test_json_roundtrip(self):
        s = sample("A", 1, "f", 5, ts=10.0, port_counter=3)
        blob = s.to_json()
        self.assertEqual(Sample.from_json(blob), s)


class TestLateSamples(unittest.TestCase):
    """Old samples delivered after a member exits are still counted."""

    def test_sample_after_close_is_counted(self):
        c = Collector()
        c.ingest(sample("A", 1, "f", 10, ts=100.0, seg_start=0.0, port_counter=100))
        # member exits, close is delivered first
        c.ingest(SegmentClose("A", 1, 1, 100.0))
        # an in-flight sample from that segment arrives afterwards
        c.ingest(sample("A", 1, "f", 4, ts=90.0, seg_start=0.0, port_counter=80))
        c.finalize(150.0)
        e = c.estimate_merged("f")
        self.assertEqual(e.point, 14.0)
        self.assertEqual(e.late_samples, 1)

    def test_counted_even_without_any_close(self):
        c = Collector()
        c.ingest(sample("A", 1, "f", 9, ts=10.0, seg_start=0.0))
        c.ingest(sample("A", 1, "f", 6, ts=20.0, seg_start=0.0, port_counter=1))
        c.finalize(30.0)
        self.assertEqual(c.estimate_merged("f").point, 15.0)


class TestCounterReset(unittest.TestCase):
    """A reconnected port counter restarts at zero: real samples must not vanish."""

    def test_same_port_counter_two_segments_both_counted(self):
        c = Collector()
        c.ingest(sample("A", 1, "f", 8, ts=100.0, seg_start=0.0, port_counter=500))
        c.ingest(SegmentClose("A", 1, 1, 100.0))
        # reattached port: fresh segment, counter restarts at 0
        c.ingest(sample("A", 2, "f", 8, ts=200.0, seg_start=120.0, port_counter=0))
        c.finalize(220.0)
        e = c.estimate_merged("f")
        self.assertEqual(e.point, 16.0)
        self.assertEqual(e.segments, 2)

    def test_counter_blind_drops_post_reset_samples(self):
        c = Collector()
        c.ingest(sample("A", 1, "f", 8, ts=100.0, seg_start=0.0, port_counter=500))
        c.ingest(sample("A", 2, "f", 8, ts=200.0, seg_start=120.0, port_counter=10))
        c.finalize(220.0)
        merged = c.estimate_merged("f")
        blind = c.estimate_counter_blind("f")
        self.assertEqual(merged.point, 16.0)
        self.assertEqual(blind.point, 8.0)  # post-reset sample dropped
        self.assertEqual(c.last_counter_blind_dropped, 1)


class TestOverlap(unittest.TestCase):
    def test_per_member_double_counts_overlap(self):
        c = Collector()
        c.ingest(SwitchEvent("f", ts=100.0, member_from="A", member_to="B", overlap_s=20.0))
        # both members see the same traffic inside the overlap
        c.ingest(sample("A", 1, "f", 10, ts=100.0))
        c.ingest(sample("B", 1, "f", 10, ts=100.0))
        c.finalize(200.0)
        m = c.estimate_merged("f")
        pm = c.estimate_per_member("f")
        self.assertEqual(m.lo, 10.0)
        self.assertEqual(m.hi, 20.0)
        self.assertEqual(m.point, 10.0)  # de-duplicated distinct count
        self.assertEqual(pm.point, 20.0)  # naive sum double-counts
        self.assertEqual(m.ambiguous_samples, 2)

    def test_single_owner_counted_exactly_once(self):
        c = Collector()
        c.ingest(SwitchEvent("f", ts=100.0, member_from="A", member_to="B", overlap_s=0.0))
        c.ingest(sample("A", 1, "f", 10, ts=50.0))
        c.ingest(sample("B", 1, "f", 6, ts=150.0))
        c.finalize(200.0)
        m = c.estimate_merged("f")
        self.assertEqual(m.point, 16.0)
        self.assertEqual(m.band, 0.0)
        self.assertEqual(m.ambiguous_samples, 0)

    def test_separate_overlap_regions_not_pooled(self):
        # A->B at 100, B->A at 300. Each region has a different dominant member;
        # pooling both regions by member set would take one max across all four
        # samples and badly under-count the distinct packets.
        c = Collector()
        c.ingest(SwitchEvent("f", ts=100.0, member_from="A", member_to="B", overlap_s=20.0))
        c.ingest(SwitchEvent("f", ts=300.0, member_from="B", member_to="A", overlap_s=20.0))
        c.ingest(sample("A", 1, "f", 100, ts=100.0))
        c.ingest(sample("B", 1, "f", 10, ts=100.0))
        c.ingest(sample("B", 1, "f", 10, ts=300.0, port_counter=1))
        c.ingest(sample("A", 1, "f", 100, ts=300.0, port_counter=1))
        c.finalize(400.0)
        e = c.estimate_merged("f")
        self.assertEqual(e.lo, 200.0)  # 100 + 100, one per region
        self.assertEqual(e.hi, 220.0)  # 110 + 110


class TestUnattributable(unittest.TestCase):
    def test_owner_downtime_is_reported(self):
        c = Collector()
        # A owns f before the switch; A is down from 100 to 150, then B takes over
        c.ingest(SegmentClose("A", 1, 1, 100.0))
        c.ingest(SwitchEvent("f", ts=100.0, member_from="A", member_to="B", overlap_s=0.0))
        c.ingest(sample("A", 1, "f", 5, ts=90.0, seg_start=0.0))
        c.ingest(sample("B", 1, "f", 5, ts=160.0, seg_start=150.0))
        c.finalize(200.0)
        e = c.estimate_merged("f")
        reasons = {iv.reason for iv in e.unattributable}
        self.assertIn("owner_down", reasons)
        self.assertGreaterEqual(e.unattributable_s, 50.0)

    def test_no_switch_log_trusts_emitter(self):
        c = Collector()
        c.ingest(sample("A", 1, "f", 5, ts=10.0))
        c.ingest(sample("B", 1, "f", 5, ts=20.0))
        c.finalize(30.0)
        e = c.estimate_merged("f")
        self.assertEqual(e.point, 10.0)
        self.assertEqual(e.unattributable_s, 0.0)


class TestOverhead(unittest.TestCase):
    def test_streaming_retains_less(self):
        c = Collector()
        for i in range(5):
            c.ingest(sample("A", 1, "f", 1, ts=float(i), port_counter=i))
        c.finalize(10.0)
        self.assertEqual(c.overhead().state_entries, 5 + 1)
        self.assertEqual(c.streaming_overhead().state_entries, 1)

    def test_redelivery_does_not_inflate_counts(self):
        recs = [
            sample("A", 1, "f", 5, ts=10.0),
            SegmentClose("A", 1, 1, 20.0),
            sample("A", 1, "f", 3, ts=15.0, port_counter=2),
        ]
        c = Collector()
        c.ingest_many(recs)
        c.finalize(30.0)
        base = c.overhead()
        c.ingest_many(recs)  # redeliver everything
        c.finalize(30.0)
        again = c.overhead()
        self.assertEqual(base.samples, again.samples)
        self.assertEqual(base.segment_closes, again.segment_closes)
        self.assertEqual(c.estimate_merged("f").point, 8.0)


class TestValidation(unittest.TestCase):
    def test_bad_probability(self):
        with self.assertRaises(ValueError):
            sample("A", 1, "f", 1, ts=1.0, p="1.5")

    def test_bad_switch(self):
        with self.assertRaises(ValueError):
            SwitchEvent("f", ts=1.0, member_from="A", member_to="A")


if __name__ == "__main__":
    unittest.main()
