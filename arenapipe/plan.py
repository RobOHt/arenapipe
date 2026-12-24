"""Decide everything before decoding anything.

A sample is a few cameras at one random moment. Fetching samples one at a time decodes the
same frames over and over. This module takes the whole list of random samples, works out one
forward pass that covers them, and fixes the order they come out in. Because the order is
fixed here, it doesn't depend on thread timing, and a restarted job continues where it stopped.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .rig import Camera, Rig


@dataclass(frozen=True)
class Spec:
    """The shape of one training sample."""

    views: int = 8
    frames: int = 1
    stride: int = 1
    width: int = 512
    height: int = 288

    def __post_init__(self) -> None:
        for what in ("views", "frames", "stride", "width", "height"):
            if getattr(self, what) < 1:
                raise ValueError(f"{what} must be at least 1")

    @property
    def span(self) -> int:
        """Moments from the first frame of a sample to its last."""
        return (self.frames - 1) * self.stride + 1

    @property
    def bytes(self) -> int:
        return self.views * self.frames * self.width * self.height * 3


@dataclass(frozen=True)
class Samples:
    """A list of random samples. ``views[i]`` are camera numbers in rig ``rig[i]``."""

    rig: np.ndarray
    moment: np.ndarray
    views: np.ndarray

    def __len__(self) -> int:
        return len(self.rig)


def draw(rigs: Sequence[Rig], spec: Spec, count: int, seed: int | Sequence[int] = 0) -> Samples:
    """Pick samples uniformly at random: any moment, and any set of different cameras.

    A camera with no footage for a moment isn't picked for it, unless too few others are left.
    """
    starts = np.array([max(0, r.moments - spec.span + 1) for r in rigs])
    for r, s in zip(rigs, starts):
        if len(r.cameras) < spec.views:
            raise ValueError(f"{r.name} has {len(r.cameras)} cameras and a sample needs {spec.views}")
        if s == 0:
            raise ValueError(f"{r.name} has {r.moments} moments and a sample spans {spec.span}")
    rng = np.random.default_rng(seed)
    flat = rng.integers(0, starts.sum(), count)
    edges = np.concatenate([[0], np.cumsum(starts)])
    rig = np.searchsorted(edges, flat, side="right") - 1
    moment = flat - edges[rig]
    views = np.empty((count, spec.views), np.int64)
    offsets = np.arange(spec.frames) * spec.stride
    for i, (r, m) in enumerate(zip(rig, moment)):
        shuffled = rng.permutation(len(rigs[r].cameras))
        missing = (rigs[r].frame[shuffled][:, m + offsets] < 0).any(axis=1)
        views[i] = np.concatenate([shuffled[~missing], shuffled[missing]])[: spec.views]
    return Samples(rig=rig, moment=moment, views=views)


@dataclass(frozen=True)
class Run:
    """One uninterrupted stretch of decoding in one camera file, and the frames to keep from it."""

    start_pts: int
    frames: tuple[int, ...]
    decoded: int
    bytes: int


def runs_for(cam: Camera, frames: Sequence[int]) -> list[Run]:
    """The cheapest way to read these frames: carry on decoding, or jump if a keyframe is nearer."""
    out: list[Run] = []
    wanted = sorted({int(f) for f in frames if f >= 0})
    i = 0
    while i < len(wanted):
        first = wanted[i]
        start = int(cam.start[first])
        last = int(cam.position[first])
        j = i + 1
        while j < len(wanted) and int(cam.start[wanted[j]]) <= last:
            last = max(last, int(cam.position[wanted[j]]))
            j += 1
        inside = (cam.position >= start) & (cam.position <= last)
        out.append(Run(int(cam.start_pts[first]), tuple(wanted[i:j]), last - start + 1, int(cam.size[inside].sum())))
        i = j
    return out


@dataclass(frozen=True)
class Task:
    """Read some frames of one camera. ``wanted`` maps a frame to the sample slots it fills."""

    window: int
    camera: int
    wanted: dict[int, list[tuple[int, int, int]]]


@dataclass(frozen=True)
class Plan:
    samples: Samples
    spec: Spec
    order: np.ndarray
    """Sample numbers in the order they come out."""
    ready: np.ndarray
    """``ready[k]`` is the step that has to finish before output ``k`` can come out."""
    first_step: np.ndarray
    """The step in which each sample starts to fill, so memory can be counted."""
    steps: tuple[tuple[Task, ...], ...]
    rig_of_window: tuple[int, ...]
    frames_decoded: int
    bytes_read: int
    lookahead: int

    @property
    def views_delivered(self) -> int:
        return len(self.order) * self.spec.views * self.spec.frames

    @property
    def decoded_per_view(self) -> float:
        return self.frames_decoded / max(1, self.views_delivered)

    @property
    def peak_samples(self) -> int:
        """Most samples that can be in memory at once."""
        begun = np.sort(self.first_step[self.order])
        limit = self.ready + self.lookahead
        # When output k is being waited for, k samples are gone and steps up to `limit` may have begun.
        held = np.searchsorted(begun, limit, side="right") - np.arange(len(self.order))
        return int(held.max(initial=0))


def frames_of(rig: Rig, spec: Spec, moment: int, camera: int) -> list[int]:
    return [int(rig.frame[camera, moment + k * spec.stride]) for k in range(spec.frames)]


def seek_cost(rigs: Sequence[Rig], spec: Spec, samples: Samples) -> tuple[int, int]:
    """Frames decoded and bytes read when every sample is fetched on its own."""
    decoded = read = 0
    seen: dict[tuple[int, int, int], tuple[int, int]] = {}
    for r, m, views in zip(samples.rig, samples.moment, samples.views):
        for c in views:
            key = (int(r), int(c), int(m))
            if key not in seen:
                runs = runs_for(rigs[r].cameras[c], frames_of(rigs[r], spec, int(m), int(c)))
                seen[key] = (sum(x.decoded for x in runs), sum(x.bytes for x in runs))
            decoded += seen[key][0]
            read += seen[key][1]
    return decoded, read


def plan_sweep(
    rigs: Sequence[Rig],
    spec: Spec,
    samples: Samples,
    *,
    seed: int | Sequence[int] = 0,
    pool: int = 1024,
    lanes: int = 1,
    block: int = 10,
    lookahead: int = 2,
    skip: int = 0,
) -> Plan:
    """Turn a list of random samples into one forward pass.

    ``pool`` finished samples are held back so that neighbours in time get mixed. A bigger pool
    shuffles better and takes more memory, see ``near_pairs`` and ``Plan.peak_samples``. ``lanes``
    stretches of footage are open at once, and ``skip`` leaves out samples that an earlier
    run already delivered without changing the order of the rest.
    """
    if pool < 0 or lanes < 1 or block < 1 or lookahead < 0:
        raise ValueError("pool and lookahead can't be negative, lanes and block must be at least 1")
    rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 1])

    windows: list[tuple[int, int, int]] = []
    members: list[list[int]] = []
    for r, rig in enumerate(rigs):
        mine = np.flatnonzero(samples.rig == r)
        for lo, hi in rig.windows():
            inside = mine[(samples.moment[mine] >= lo) & (samples.moment[mine] < hi)]
            if len(inside):
                windows.append((r, lo, hi))
                members.append([int(i) for i in inside])

    # Steps: a few moments of one window at a time, taking turns between the open windows.
    queue = [int(w) for w in rng.permutation(len(windows))]
    open_lanes: list[list[int]] = [[queue.pop(0), 0] for _ in range(min(lanes, len(queue)))]
    blocks = []
    for w, (_, lo, _) in enumerate(windows):
        last = max(int(samples.moment[i]) for i in members[w]) + spec.span - 1
        blocks.append((last - lo) // block + 1)
    sequence: list[tuple[int, int]] = []
    while open_lanes:
        for lane in list(open_lanes):
            sequence.append((lane[0], lane[1]))
            lane[1] += 1
            if lane[1] == blocks[lane[0]]:
                if queue:
                    lane[0], lane[1] = queue.pop(0), 0
                else:
                    open_lanes.remove(lane)
    step_of = {s: k for k, s in enumerate(sequence)}

    count = len(samples)
    first_step = np.zeros(count, np.int64)
    done_step = np.zeros(count, np.int64)
    for w, (_, lo, _) in enumerate(windows):
        for i in members[w]:
            m = int(samples.moment[i])
            first_step[i] = step_of[w, (m - lo) // block]
            done_step[i] = step_of[w, (m + spec.span - 1 - lo) // block]

    # Order: hold finished samples in the pool, and let random ones out when it's over full.
    finished: dict[int, list[int]] = defaultdict(list)
    for i in range(count):
        finished[int(done_step[i])].append(i)
    held: list[int] = []
    order: list[int] = []
    ready: list[int] = []
    for k in range(len(sequence)):
        held.extend(finished.get(k, ()))
        last = k == len(sequence) - 1
        while len(held) > (0 if last else pool):
            j = int(rng.integers(len(held)))
            held[j], held[-1] = held[-1], held[j]
            order.append(held.pop())
            ready.append(k)

    # Work: what each step reads from each camera, leaving out samples already delivered.
    keep = np.ones(count, bool)
    keep[order[:skip]] = False
    wanted: list[dict[int, dict[int, list[tuple[int, int, int]]]]] = [
        defaultdict(lambda: defaultdict(list)) for _ in sequence
    ]
    for w, (r, lo, _) in enumerate(windows):
        for i in members[w]:
            if not keep[i]:
                continue
            for t in range(spec.frames):
                m = int(samples.moment[i]) + t * spec.stride
                k = step_of[w, (m - lo) // block]
                for v, c in enumerate(samples.views[i]):
                    wanted[k][int(c)][int(rigs[r].frame[c, m])].append((i, v, t))
    steps = tuple(
        tuple(Task(w, c, {f: slots for f, slots in sorted(frames.items())}) for c, frames in sorted(by_camera.items()))
        for (w, _), by_camera in zip(sequence, wanted)
    )

    decoded = read = 0
    need: dict[tuple[int, int], set[int]] = defaultdict(set)
    for step in steps:
        for task in step:
            need[task.window, task.camera].update(task.wanted)
    for (w, c), frames in need.items():
        for run in runs_for(rigs[windows[w][0]].cameras[c], sorted(frames)):
            decoded += run.decoded
            read += run.bytes

    return Plan(
        samples=samples, spec=spec, order=np.array(order[skip:], np.int64), ready=np.array(ready[skip:], np.int64),
        first_step=first_step, steps=steps, rig_of_window=tuple(w[0] for w in windows),
        frames_decoded=decoded, bytes_read=read, lookahead=lookahead,
    )


def near_pairs(
    rigs: Sequence[Rig], samples: Samples, order: np.ndarray, batch: int = 16, seconds: float = 1.0
) -> float:
    """Share of pairs in the same batch that show the same second of the same game.

    A full shuffle gives the lowest value this footage allows. Higher means neighbours in
    time are ending up in the same batch.
    """
    near = total = 0
    interval = np.array([r.interval for r in rigs])
    for lo in range(0, len(order) - batch + 1, batch):
        ids = order[lo : lo + batch]
        rig, at = samples.rig[ids], samples.moment[ids] * interval[samples.rig[ids]]
        same = (rig[:, None] == rig[None, :]) & (np.abs(at[:, None] - at[None, :]) < seconds)
        near += int(np.triu(same, 1).sum())
        total += batch * (batch - 1) // 2
    return near / max(1, total)
