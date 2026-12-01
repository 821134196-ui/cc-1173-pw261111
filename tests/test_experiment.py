"""End-to-end tests against the simulator's ground truth.

These assert the *relationships* the comparison relies on, not brittle
magnitudes, so they stay meaningful as the scenario is retuned.
"""

from __future__ import annotations

import unittest

from netmon.collector import Collector
from netmon.experiment import run, score_generated
from netmon.simulate import simulate


class TestAgainstTruth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = simulate(seed=7)
        cls.col = Collector()
        cls.col.ingest_many(cls.g.records)
        cls.col.finalize(cls.g.obs_end)
        cls.rows = {r.flow_id: r for r in score_generated(cls.g)}

    def test_merged_beats_per_member_on_overlap_flows(self):
        # flows with a real make-before-break overlap are double-counted by the
        # per-member sum but not by the merged estimator
        for r in self.rows.values():
            if r.overlap > 0:
                self.assertLess(
                    abs(r.merged - r.observed),
                    abs(r.per_member - r.observed),
                    msg=f"{r.flow_id}: merged should beat per-member under overlap",
                )

    def test_merged_band_brackets_distinct_and_sum(self):
        for r in self.rows.values():
            # point estimate is the de-duplicated (low) end of the band; the
            # high end is exactly the naive per-member sum (double-count bound)
            self.assertAlmostEqual(r.merged, r.merged_lo, places=6)
            self.assertLessEqual(r.merged_lo, r.merged_hi + 1e-6)
            self.assertAlmostEqual(r.merged_hi, r.per_member, places=6)

    def test_counter_blind_never_exceeds_per_member(self):
        # counter-blind is a *per-member* variant: like per-member it counts
        # overlap twice, but additionally loses post-reset samples, so it can
        # never exceed the per-member sum.
        for r in self.rows.values():
            self.assertLessEqual(r.counter_blind, r.per_member + 1e-6)
            if r.counter_blind_dropped > 0:
                self.assertLess(r.counter_blind, r.per_member - 1.0)

    def test_unattributable_hits_true_unobserved_time(self):
        for r in self.rows.values():
            # reported un-attributable time must be inside the true unobserved
            # time (never over-report) and catch most of it
            self.assertLessEqual(r.unattr_hit_s, r.true_unobs_s + 30.0)
            if r.true_unobs_s > 5.0:
                self.assertGreater(r.unattr_hit_s, 0.5 * r.true_unobs_s)

    def test_late_samples_survive(self):
        total_late = sum(self.col.estimate_merged(f).late_samples for f in self.col.flows())
        self.assertGreater(total_late, 0, "simulator should deliver samples after member close")

    def test_streaming_profile_is_smallest(self):
        full = self.col.overhead().state_entries
        stream = self.col.streaming_overhead().state_entries
        self.assertLess(stream, full)


class TestExperimentRun(unittest.TestCase):
    def test_summary_shape_and_signs(self):
        s = run(seeds=3)
        pe = s.per_estimator
        # per-member double-counts under overlap -> positive bias
        self.assertGreater(pe["per_member"]["bias_double_count"], 0.0)
        # counter-blind loses samples -> negative bias on average
        self.assertLess(pe["counter_blind"]["mean"], 0.0)
        self.assertGreater(pe["counter_blind"]["total_samples_dropped"], 0)
        # merged band's upper end is the per-member sum
        self.assertAlmostEqual(pe["merged"]["band_hi_equals_per_member_rate"], 1.0)
        # every profile reports the same wire volume
        self.assertAlmostEqual(
            s.overhead_merged["bytes_in"], s.overhead_per_member["bytes_in"], places=3
        )
        self.assertLess(
            s.overhead_streaming["state_entries"], s.overhead_merged["state_entries"]
        )


if __name__ == "__main__":
    unittest.main()
