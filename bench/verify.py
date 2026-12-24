"""On the real footage, does a sweep return the same pixels as fetching each sample on its own?"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from arenapipe import SeekLoader, Spec, SweepLoader, open_rig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig", type=Path)
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rig, spec = open_rig(a.rig), Spec()
    sweep = SweepLoader([rig], spec, a.count, seed=a.seed)
    samples = sweep.samples()
    start = time.perf_counter()
    swept = {s.index: s.digest() for s in sweep}
    middle = time.perf_counter()
    sought = {s.index: s.digest() for s in SeekLoader([rig], spec, samples)}
    end = time.perf_counter()
    same = sum(swept[i] == sought[i] for i in sought)
    print(f"{rig.name}: {same} of {a.count} samples have identical pixels "
          f"(sweep {middle - start:.0f}s, one by one {end - middle:.0f}s)")
    if a.out:
        a.out.write_text(json.dumps({"rig": rig.name, "samples": a.count, "identical": same}) + "\n")
    sys.exit(0 if same == a.count == len(swept) == len(sought) else 1)


if __name__ == "__main__":
    main()
