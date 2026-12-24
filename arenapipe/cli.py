"""``arenapipe check FOLDER`` says what random reads cost on a folder of camera files."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .plan import Spec, draw, plan_sweep, seek_cost
from .rig import Rig, RigError, common, open_rig


def size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if n >= 100 or unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def keyframes(rig: Rig) -> str:
    cams = [c for c in rig.cameras if c.frames]
    gaps = [np.diff([*c.keyframes, c.frames]) for c in cams]
    usual = int(common(int(np.median(g[:-1] if len(g) > 1 else g)) for g in gaps))
    if all(len(c.keyframes) == 1 for c in cams):
        return "One keyframe per file, at the start."
    lined_up = all(np.array_equal(c.keyframes, cams[0].keyframes) for c in cams)
    where = "at the same moments in every camera" if lined_up else "at different moments in different cameras"
    return f"Keyframes about every {usual} frames, {where}."


def describe(rig: Rig, spec: Spec, pool: int) -> list[str]:
    cams = [c for c in rig.cameras if c.frames]
    look = common(f"{c.width}x{c.height} {c.codec}" for c in cams)
    full = max(1, round(rig.moments * len(cams) / (spec.views * spec.frames)))
    out = [
        f"{len(rig.cameras)} cameras, {look}, {rig.moments} moments at {1 / rig.interval:.4g} fps, {size(rig.bytes)}",
        keyframes(rig),
        "",
        f"Samples of {spec.views} views" + (f" and {spec.frames} frames" if spec.frames > 1 else ""),
        f"{'samples in a pass':>20} {'decoded per frame used':>34} {'video read per sample':>31}",
        f"{'':>20} {'one by one':>17}{'sweep':>17} {'one by one':>16}{'sweep':>15}",
    ]
    for count in sorted({max(1, full // 100), max(1, full // 10), full}):
        samples = draw([rig], spec, count)
        used = count * spec.views * spec.frames
        decoded, read = seek_cost([rig], spec, samples)
        plan = plan_sweep([rig], spec, samples, pool=pool)
        frames = f"{decoded / used:>17.1f}{plan.decoded_per_view:>17.1f}"
        video = f"{size(read / count):>16}{size(plan.bytes_read / count):>15}"
        out.append(f"{count:>20,} {frames} {video}")
    out += ["", f"The largest pass holds up to {plan.peak_samples:,} samples in memory, "
                f"{size(plan.peak_samples * spec.bytes)} at {spec.width}x{spec.height}."]
    out += [f"{name}: {what}" for name, what in rig.problems.items()] or ["No problems found in the files."]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="arenapipe", description="Random samples from many synchronized cameras.")
    sub = ap.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="what random reads cost on a folder of camera files")
    check.add_argument("folder", type=Path)
    check.add_argument("--views", type=int, default=8)
    check.add_argument("--frames", type=int, default=1)
    check.add_argument("--width", type=int, default=512)
    check.add_argument("--height", type=int, default=288)
    check.add_argument("--pool", type=int, default=1024, help="finished samples held back for shuffling")
    a = ap.parse_args(argv)
    try:
        rig = open_rig(a.folder)
        print("\n".join(describe(rig, Spec(a.views, a.frames, 1, a.width, a.height), a.pool)))
    except (RigError, ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
