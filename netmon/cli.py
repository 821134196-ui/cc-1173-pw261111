"""Command-line entry point.

    python -m netmon generate --out out/ --seed 1
    python -m netmon compare  --seeds 25 --json
    python -m netmon estimate --records out/records.jsonl --truth out/truth.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .collector import Collector
from .experiment import run
from .simulate import simulate


def _cmd_generate(args: argparse.Namespace) -> int:
    g = simulate(seed=args.seed, sampling_p=args.p, duration=args.duration, rate=args.rate)
    os.makedirs(args.out, exist_ok=True)
    rec_path = os.path.join(args.out, "records.jsonl")
    with open(rec_path, "w", encoding="utf-8") as fh:
        fh.write(g.to_jsonl())
        fh.write("\n")
    truth_path = os.path.join(args.out, "truth.json")
    with open(truth_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "obs_end": g.obs_end,
                "meta": g.meta,
                "flows": {f: t.to_dict() for f, t in g.truth.items()},
            },
            fh,
            indent=2,
            sort_keys=True,
        )
    print(f"wrote {len(g.records)} records -> {rec_path}")
    print(f"wrote ground truth -> {truth_path}")
    print()
    print(f"{'flow':>6} {'total':>8} {'observed':>9} {'overlap':>8} {'unobserved':>11}")
    for f, t in sorted(g.truth.items()):
        print(
            f"{f:>6} {t.total_packets:>8} {t.observed_packets:>9} "
            f"{t.overlap_packets:>8} {t.unobserved_packets:>11}"
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    s = run(seeds=args.seeds, base_seed=args.base_seed, sampling_p=args.p, rate=args.rate)
    if args.json:
        json.dump(s.to_dict(), sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0
    print(f"Comparison over {s.seeds} seeds ({len(s.flows)} flow-runs)\n")
    print("Accuracy (error vs. truly observed packet count):")
    print(f"  {'estimator':<16} {'mean err':>10} {'median err':>11} {'mean |err|':>11} {'max |err|':>10}")
    for name in ("merged", "per_member", "counter_blind"):
        e = s.per_estimator[name]
        print(
            f"  {name:<16} {e['mean']:>+10.3%} {e['median']:>+11.3%} "
            f"{e['mean_abs_err']:>11.3%} {e['max_abs']:>10.3%}"
        )
    print()
    print("Mechanisms:")
    m = s.per_estimator["merged"]
    pm = s.per_estimator["per_member"]
    cb = s.per_estimator["counter_blind"]
    print(f"  merged band width (mean)            : {m['mean_band']:.1f} pkts")
    print(f"  per-member double-count bias        : {pm['bias_double_count']:+.3%}")
    print(f"  counter-blind samples dropped       : {cb['total_samples_dropped']} "
          f"across {cb['flows_losing_samples']} flow-runs")
    print(f"  un-attributable time reported/true  : {m['mean_unattr_s']:.1f}s / "
          f"{m['mean_true_unobserved_s']:.1f}s (hit rate {m['mean_unattr_hit_rate']:.1%})")
    print()
    print("Retained-state overhead (mean per run):")
    print(f"  {'profile':<22} {'state entries':>14} {'samples':>9} {'segments':>9} {'switches':>9}")
    for name, key in (
        ("merged", "overhead_merged"),
        ("per_member(+dedup)", "overhead_per_member"),
        ("streaming running-sum", "overhead_streaming"),
    ):
        o = getattr(s, key)
        print(
            f"  {name:<22} {o['state_entries']:>14.1f} {o['retained_samples']:>9.1f} "
            f"{o['retained_segments']:>9.1f} {o['retained_switches']:>9.1f}"
        )
    print()
    print("  merged retains segments+switches so it can bound overlap and report")
    print("  un-attributable time; the streaming sum is cheapest but cannot do either.")
    return 0


def _cmd_estimate(args: argparse.Namespace) -> int:
    col = Collector()
    with open(args.records, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                col.ingest(line)
    obs_end = None
    if args.truth:
        with open(args.truth, encoding="utf-8") as fh:
            truth = json.load(fh)
        obs_end = truth.get("obs_end")
    col.finalize(obs_end)
    result = {
        "observation_end": col._obs_end,
        "overhead": col.overhead().to_dict(),
        "flows": {},
    }
    for f in col.flows():
        m = col.estimate_merged(f)
        pm = col.estimate_per_member(f)
        cb = col.estimate_counter_blind(f)
        result["flows"][f] = {
            "merged": m.to_dict(),
            "per_member": pm.to_dict(),
            "counter_blind": cb.to_dict(),
            "counter_blind_dropped_samples": col.last_counter_blind_dropped,
        }
    json.dump(result, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="netmon", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a switching-traffic log and ground truth")
    g.add_argument("--out", default="out", help="output directory (default: out)")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--p", type=float, default=0.02, help="sampling probability")
    g.add_argument("--duration", type=float, default=600.0)
    g.add_argument("--rate", type=float, default=40.0)
    g.set_defaults(func=_cmd_generate)

    c = sub.add_parser("compare", help="compare merged vs per-member estimators")
    c.add_argument("--seeds", type=int, default=25)
    c.add_argument("--base-seed", type=int, default=1)
    c.add_argument("--p", type=float, default=0.02)
    c.add_argument("--rate", type=float, default=40.0)
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=_cmd_compare)

    e = sub.add_parser("estimate", help="estimate flows from a generated log")
    e.add_argument("--records", required=True)
    e.add_argument("--truth", default=None, help="optional ground-truth file for obs_end")
    e.set_defaults(func=_cmd_estimate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
