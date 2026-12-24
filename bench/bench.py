"""Time the loaders on real camera files.

Every measurement runs in a fresh process, and the methods take turns so that a warm or
busy machine doesn't favour one of them. All files are read once before timing starts, so
these are decoding times and not disk times.

    python bench/bench.py data/vru/gzall --name court-1080p --out bench/results/court-1080p.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from arenapipe import Samples, SeekLoader, Spec, SweepLoader, open_rig, plan_sweep, seek_cost  # noqa: E402

MB = 1e6


def peak_memory() -> float:
    unit = 1 if sys.platform == "darwin" else 1024
    return sum(resource.getrusage(w).ru_maxrss for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) * unit


def timed(loader, seconds: float | None) -> dict:
    """Run to the end, or for a fixed time when a full pass would take too long."""
    start = time.perf_counter()
    samples = 0
    for _ in loader:
        samples += 1
        if seconds and time.perf_counter() - start > seconds:
            break
    return {"samples": samples, "seconds": time.perf_counter() - start}


def costs(rig, spec, samples: Samples) -> np.ndarray:
    """Frames that have to be decoded to fetch each sample on its own."""
    one = [slice(i, i + 1) for i in range(len(samples))]
    return np.array([seek_cost([rig], spec, Samples(samples.rig[i], samples.moment[i], samples.views[i]))[0]
                     for i in one])


def balanced(rig, spec, samples: Samples) -> Samples:
    """The same samples in an order where any stretch of them has about the average cost.

    Fetching samples one by one is too slow to time to the end, and a random handful can be
    a cheap or an expensive one. So they are sorted by cost and visited in bit reversed
    order, which spreads every prefix evenly over the whole list.
    """
    ranked = np.argsort(costs(rig, spec, samples), kind="stable")
    bits = int(np.ceil(np.log2(max(2, len(ranked)))))
    order = ranked[[r for k in range(1 << bits) if (r := int(f"{k:0{bits}b}"[::-1], 2)) < len(ranked)]]
    return Samples(samples.rig[order], samples.moment[order], samples.views[order])


def cost_share(rig, spec, count: int, seed: int, skipped: int, timed_samples: int) -> float:
    """Cost of the samples that were timed, relative to the average of the full list.

    It's within a few percent of 1. Rates are multiplied by it, so they hold for the full list.
    """
    cost = costs(rig, spec, balanced(rig, spec, SweepLoader([rig], spec, count, seed=seed).samples()))
    return float(cost[skipped : skipped + timed_samples].mean() / cost.mean())


def one_sweep(rig, spec, count, a) -> dict:
    loader = SweepLoader([rig], spec, count, seed=a.seed, pool=a.pool, lanes=a.lanes, threads=a.threads)
    out = timed(loader, None)
    return {**out, "decoded": loader.stats.decoded, "unreadable": loader.stats.unreadable}


def one_seek(rig, spec, count, a) -> dict:
    samples = balanced(rig, spec, SweepLoader([rig], spec, count, seed=a.seed).samples())
    loader = SeekLoader([rig], spec, samples, threads=a.threads)
    stream = iter(loader)
    # Several samples are always in progress. The clock starts once that's true, so the ones
    # left unfinished at the end are made up for by the ones already begun at the start.
    for _ in range(loader.in_flight):
        next(stream)
    before = loader.stats.decoded
    out = timed(stream, a.seconds)
    return {**out, "skipped": loader.in_flight, "decoded": loader.stats.decoded - before,
            "unreadable": loader.stats.unreadable}


class TorchcodecDataset:
    """What you would write from the docs: a decoder per file, get_frames_at, resize."""

    KEEP = 8  # open decoders per worker, because 36 of them at 4K in every worker would fill the memory

    def __init__(self, paths, samples, spec) -> None:
        self.paths, self.samples, self.spec = paths, samples, spec
        self.decoders = OrderedDict()

    def __len__(self) -> int:
        return len(self.samples)

    def decoder(self, c: int):
        from torchcodec.decoders import VideoDecoder

        if c not in self.decoders:
            if len(self.decoders) >= self.KEEP:
                self.decoders.popitem(last=False)
            self.decoders[c] = VideoDecoder(self.paths[c], num_ffmpeg_threads=1, seek_mode="approximate")
        self.decoders.move_to_end(c)
        return self.decoders[c]

    def __getitem__(self, i: int):
        import torch
        from torchvision.transforms.v2 import functional as F

        moments = [int(self.samples.moment[i]) + k * self.spec.stride for k in range(self.spec.frames)]
        size = [self.spec.height, self.spec.width]
        frames = [self.decoder(int(c)).get_frames_at(moments).data for c in self.samples.views[i]]
        return torch.stack([F.resize(f, size, antialias=True) for f in frames])


def one_torchcodec(rig, spec, count, a) -> dict:
    import torch

    torch.set_num_threads(1)
    samples = balanced(rig, spec, SweepLoader([rig], spec, count, seed=a.seed).samples())
    data = TorchcodecDataset([str(c.path) for c in rig.cameras], samples, spec)
    loader = iter(torch.utils.data.DataLoader(data, batch_size=None, num_workers=a.threads, prefetch_factor=2,
                                              persistent_workers=True))
    # Worker start-up isn't part of the comparison, so the clock starts after every worker has answered once.
    for _ in range(a.threads):
        next(loader)
    out = timed(loader, a.seconds)
    return {**out, "skipped": a.threads, "decoded": None, "unreadable": 0}


def one_jpeg(rig, spec, count, a) -> dict:
    """The footage already split into one JPEG per frame, the common layout for splatting code."""
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from torchvision.io import ImageReadMode, decode_jpeg
    from torchvision.transforms.v2 import functional as F

    torch.set_num_threads(1)
    samples = SweepLoader([rig], spec, count, seed=a.seed).samples()

    def view(c: int, m: int):
        raw = torch.from_numpy(np.fromfile(a.jpegs / rig.cameras[c].name / f"{m:05d}.jpg", np.uint8))
        return F.resize(decode_jpeg(raw, mode=ImageReadMode.RGB), [spec.height, spec.width], antialias=True)

    def stream():
        # A full pass takes a few seconds, so it's timed whole.
        with ThreadPoolExecutor(a.threads) as pool:
            jobs = [[pool.submit(view, int(c), int(samples.moment[i])) for c in samples.views[i]]
                    for i in range(min(a.threads, count))]
            for i in range(count):
                yield torch.stack([j.result() for j in jobs[i]])
                k = i + a.threads
                if k < count:
                    jobs.append([pool.submit(view, int(c), int(samples.moment[k])) for c in samples.views[k]])

    out = timed(stream(), a.seconds)
    return {**out, "decoded": out["samples"] * spec.views, "unreadable": 0}


METHODS = {"seek": one_seek, "sweep": one_sweep, "torchcodec": one_torchcodec, "jpeg": one_jpeg}


def machine() -> dict:
    chip = platform.processor()
    if sys.platform == "darwin":
        asked = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        chip = asked.stdout.strip()
    import av

    return {"chip": chip, "cores": os.cpu_count(), "os": platform.platform(), "python": platform.python_version(),
            "pyav": av.__version__, "ffmpeg_libavcodec": ".".join(map(str, av.library_versions["libavcodec"]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rig", type=Path)
    ap.add_argument("--name", default="")
    ap.add_argument("--methods", nargs="+", default=["seek", "torchcodec", "sweep"])
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--count", type=int, help="samples per pass, by default enough to use every frame once on average")
    ap.add_argument("--pool", type=int, default=1024)
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=20, help="time limit for one-by-one methods")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jpegs", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--one", choices=METHODS, help=argparse.SUPPRESS)
    a = ap.parse_args()

    rig = open_rig(a.rig, a.name or a.rig.name)
    spec = Spec(views=a.views, frames=a.frames)
    count = a.count or round(rig.moments * len(rig.cameras) / (spec.views * spec.frames))

    if a.one:
        result = METHODS[a.one](rig, spec, count, a)
        print(json.dumps({**result, "peak_memory_bytes": peak_memory()}))
        return

    samples = SweepLoader([rig], spec, count, seed=a.seed).samples()
    decoded, read = seek_cost([rig], spec, samples)
    plan = plan_sweep([rig], spec, samples, seed=[a.seed, 0], pool=a.pool, lanes=a.lanes)
    views = count * spec.views * spec.frames
    few = max(1, count // 100)
    some = SweepLoader([rig], spec, few, seed=a.seed).samples()
    report = {
        "name": rig.name, "machine": machine(), "threads": a.threads,
        "rig": {"cameras": len(rig.cameras), "moments": rig.moments, "fps": round(1 / rig.interval, 3),
                "width": rig.cameras[0].width, "height": rig.cameras[0].height, "codec": rig.cameras[0].codec,
                "keyframe_every": round(rig.cameras[0].frames / len(rig.cameras[0].keyframes), 2), "bytes": rig.bytes},
        "sample": {"views": spec.views, "frames": spec.frames, "width": spec.width, "height": spec.height},
        "count": count, "pool": a.pool, "lanes": a.lanes,
        "planned": {"seek": {"decoded_per_view": decoded / views, "bytes_per_sample": read / count},
                    "sweep": {"decoded_per_view": plan.decoded_per_view, "bytes_per_sample": plan.bytes_read / count,
                              "peak_samples": plan.peak_samples, "peak_sample_bytes": plan.peak_samples * spec.bytes}},
        "planned_with_few_samples": {
            "samples": few, "seek": seek_cost([rig], spec, some)[0] / (few * spec.views * spec.frames),
            "sweep": plan_sweep([rig], spec, some, pool=a.pool).decoded_per_view},
        "runs": {m: [] for m in a.methods},
    }
    for c in rig.cameras:
        c.path.read_bytes()
    for r in range(a.repeats):
        for m in a.methods:
            out = subprocess.run([sys.executable, *sys.argv, "--one", m], capture_output=True, text=True)
            if out.returncode:
                sys.exit(f"{m} failed\n{out.stderr[-3000:]}")
            row = json.loads(out.stdout.strip().splitlines()[-1])
            row["samples_per_second"] = row["samples"] / row["seconds"]
            if "skipped" in row:
                row["cost_share"] = cost_share(rig, spec, count, a.seed, row["skipped"], row["samples"])
                row["samples_per_second"] *= row["cost_share"]
            report["runs"][m].append(row)
            per_view = row["decoded"] / (row["samples"] * spec.views * spec.frames) if row["decoded"] else None
            extra = f"  {per_view:7.2f} decoded per view" if per_view else ""
            print(f"{r + 1}/{a.repeats} {m:11s} {row['samples_per_second']:8.2f} samples/s  ({row['samples']} in "
                  f"{row['seconds']:.1f}s){extra}  {row['peak_memory_bytes'] / 1e9:.1f} GB", flush=True)
    report["samples_per_second"] = {m: statistics.median(x["samples_per_second"] for x in runs)
                                    for m, runs in report["runs"].items()}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.exists():  # keep earlier runs of methods that weren't timed again
            old = json.loads(a.out.read_text())
            same = all(old.get(k) == report[k] for k in ("rig", "sample", "count", "pool", "lanes", "threads"))
            if same:
                report["runs"] = {**old["runs"], **report["runs"]}
                report["samples_per_second"] = {**old["samples_per_second"], **report["samples_per_second"]}
        a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["samples_per_second"]))


if __name__ == "__main__":
    main()
