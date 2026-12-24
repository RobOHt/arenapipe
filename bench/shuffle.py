"""How well mixed are the batches, and how much memory does that take?

For batches of 16, counts the pairs of samples that show the same second of the same game.
A true random order is the best this footage allows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from arenapipe import Spec, draw, near_pairs, open_rig, plan_sweep  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rigs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pools", type=int, nargs="+", default=[0, 64, 256, 512, 1024])
    ap.add_argument("--lanes", type=int, nargs="+", default=[1, 4])
    a = ap.parse_args()
    rigs = [open_rig(p) for p in a.rigs]
    spec = Spec()
    count = round(sum(r.moments * len(r.cameras) for r in rigs) / spec.views)
    seeds = range(5)
    drawn = [draw(rigs, spec, count, s) for s in seeds]
    order = [np.random.default_rng(s).permutation(count) for s in seeds]
    full = float(np.mean([near_pairs(rigs, d, o) for d, o in zip(drawn, order)]))
    print(f"{count} samples, true random order: {full:.1%} of pairs in a batch show the same second")
    rows = []
    for lanes in a.lanes:
        for pool in a.pools:
            plans = [plan_sweep(rigs, spec, d, seed=s, pool=pool, lanes=lanes) for s, d in zip(seeds, drawn)]
            share = float(np.mean([near_pairs(rigs, d, p.order) for d, p in zip(drawn, plans)]))
            peak = max(p.peak_samples for p in plans)
            rows.append({"pool": pool, "lanes": lanes, "near_pairs": share, "peak_samples": peak,
                         "peak_bytes": peak * spec.bytes})
            print(f"pool {pool:5d}  open stretches {lanes}  same second {share:6.1%}  up to {peak:5d} samples "
                  f"in memory ({peak * spec.bytes / 1e9:.2f} GB)")
    if a.out:
        a.out.write_text(json.dumps({"samples": count, "true_random": full, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
