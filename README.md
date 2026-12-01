# netmon — merging collector for two aggregating members

A collector that merges per-flow pointwise (Horvitz–Thompson) sampling
estimates from **two aggregating members** that hand a flow back and forth,
survives **port counter resets on reconnect**, keeps counting **samples that
arrive after a member exits**, and reports how well two estimation strategies
do against **full packet counts** on the very same generated traffic.

Pure Python 3.11, standard library only.

## Run it

```bash
python3 -m netmon generate --out out --seed 1     # log + ground truth
python3 -m netmon estimate --records out/records.jsonl --truth out/truth.json
python3 -m netmon compare --seeds 40              # merged vs per-member comparison
python3 -m unittest discover -s tests -v          # tests
```

## The traffic and the log

`netmon.simulate` generates **one batch of packets** whose flows move between
member `A` and member `B` (see `DEFAULT_SWITCH_PLAN` / `DEFAULT_RESTARTS`).
The same packet batch is replayed through every estimator, so the comparison is
apples-to-apples. The wire records are:

| record         | meaning |
|----------------|---------|
| `Sample`       | one member's batch of `count` sampled packets for a flow; `px = count / p` |
| `SegmentClose` | a member closed a port segment (restart / link flap / exit); `seg_end_ts` is authoritative |
| `SwitchEvent`  | a flow moved `member_from → member_to` with a make-before-break `overlap_s` |

Records are delivered **jittered and out of order**, including samples that
arrive *after* their own segment's `SegmentClose`. The ground truth in
`truth.json` records, per flow, the total packets, the packets actually observed
by ≥1 member, the packets seen by both (overlap), and the exact time windows
where **nobody** could observe the flow (unobserved).

## The three things the problem is about

### 1. Old samples after a member exits

A sample is keyed by `(member, seg_id, port_counter, flow_id)` and kept as long
as its timestamp lies inside its own segment's lifetime — regardless of delivery
order or whether the emitting member has since gone away. `ingest` is
order-independent and idempotent on redelivery. `Estimate.late_samples` counts
samples delivered *after* their segment's close record; they are still folded
into the estimate.

### 2. A reconnected port counter restarts at zero

Nothing de-duplicates on `port_counter` alone. Two samples that both carry
`port_counter == 0` have different `seg_id` values and are **two real
observations**. The wrong (but natural) assumption — that the per-port counter
only increases — is measured explicitly by `estimate_counter_blind`: it drops
every sample whose counter is below the high-water mark seen so far on that
member, which after a reset is everything until the counter climbs back. That
estimator is *not* recommended; it exists to **quantify the loss**.

### 3. Two members, one flow, and overlap

Inside a switch's `overlap_s` window both members are authorised, so the same
packets can be sampled by both. That is the only source of legitimate double
observation.

## The two estimation strategies

- **`estimate_merged`** — pools all samples, attributes each to its authorised
  owner via the switch log, and de-duplicates overlap by taking the **max** of
  the per-member contributions in the overlap (make-before-break mirrors the
  same packets). It returns a point estimate equal to the de-duplicated count,
  a band `[distinct, per-member-sum]` whose width is the honest double-count
  ambiguity, and `unattributable` intervals (an authorised owner whose port was
  down, or a silent tail) where the flow could not be observed at all.
- **`estimate_per_member`** — sums each member's own estimate. Cheap and
  order-free, but it counts overlap twice (it equals the band's upper end) and
  cannot report a bound or an un-attributable interval.

## Comparison (`python3 -m netmon compare`)

Over 40 seeds:

```
Accuracy (error vs. truly observed packet count):
  estimator          mean err  median err  mean |err|  max |err|
  merged              +1.213%     +1.060%      4.116%    15.761%
  per_member         +25.224%    +25.201%     25.224%    54.202%
  counter_blind       -5.713%     -7.900%     24.095%    43.755%

Mechanisms:
  merged band width (mean)            : 5327.2 pkts
  per-member double-count bias        : +25.224%
  counter-blind samples dropped       : 2621 across 160 flow-runs
  un-attributable time reported/true  : 52.5s / 52.3s (hit rate 100.0%)
```

| estimator | mean error | what it shows |
|-----------|-----------:|---------------|
| merged | **+1.2%** | near-unbiased; band brackets the double-count |
| per-member | +25% | overlap counted twice (positive bias ≈ overlap fraction) |
| counter-blind | −5.7% | reset drops real samples (2,621 dropped); never exceeds per-member |

**Record cost** (mean retained state per run, `compare` output):

| profile | state entries | samples | segments | switches |
|---------|--------------:|--------:|---------:|---------:|
| merged | 290.9 | 280.9 | 4 | 6 |
| per-member (+dedup) | 288.9 | 280.9 | 0 | 0 |
| streaming running-sum | **8.0** | 0 | 0 | 0 |

The merged estimator retains ~2 extra entries (segments + switches) over
per-member and ~283 over a pure running sum — that is the price of being able
to **bound overlap and report un-attributable time**. The streaming sum is
cheapest but cannot tolerate late/redelivered records or report either metric.

**Un-attributable intervals** are reported as `Interval` objects with a
`reason` (`owner_down` or `silent_tail`) and cover the windows where the
authorised owner had no live port; across seeds they match the simulator's true
unobserved windows to within ~0.2 s (hit rate 100%). Sampling noise on the
point estimate is separate from this and is why `merged |err|` is not exactly
zero.

## Design notes / limits

- Overlap de-duplication assumes make-before-break (the same packets mirrored to
  both members). If a switch genuinely splits traffic between members rather
  than mirroring it, the true count sits between `lo` and `hi`; the band covers
  that case, the point estimate alone does not.
- Without a switch log a flow's ownership is unknown and the emitter is trusted;
  overlap and ownership gaps then cannot be bounded (reported as such).
- `unattributable` only marks time the collector can *prove* was unobservable;
  it does not extrapolate traffic into it.
