"""Two ways to turn a list of random samples into pixels.

``SeekLoader`` fetches every sample on its own. ``SweepLoader`` decodes each camera forward
once and hands the same samples out in a shuffled order. Both use the same decoder and the
same resize, so a sample has identical pixels whichever one it comes from.
"""
from __future__ import annotations

import hashlib
import heapq
import itertools
import math
import os
import threading
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import av
import numpy as np
from av.video.reformatter import Colorspace

from .plan import Plan, Samples, Spec, draw, frames_of, plan_sweep
from .rig import Camera, Rig

UNSPECIFIED = 2


@dataclass
class Sample:
    """``pixels`` is views x frames x height x width x 3. ``valid`` marks the ones that could be read."""

    index: int
    rig: int
    moment: int
    views: np.ndarray
    pixels: np.ndarray
    valid: np.ndarray

    def digest(self) -> str:
        h = hashlib.sha256(np.array([self.index, self.rig, self.moment, *self.views], np.int64).tobytes())
        h.update(self.pixels.tobytes())
        h.update(self.valid.tobytes())
        return h.hexdigest()


@dataclass
class Stats:
    decoded: int = 0
    delivered: int = 0
    unreadable: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, **counts: int) -> None:
        with self.lock:
            for k, v in counts.items():
                setattr(self, k, getattr(self, k) + v)


class Reader:
    """Reads chosen frames of one camera, in order.

    It carries on decoding from where it is, unless a keyframe lies between here and the
    next frame. In that case it jumps.
    """

    def __init__(self, cam: Camera, width: int, height: int, stats: Stats) -> None:
        self.cam, self.width, self.height, self.stats = cam, width, height, stats
        self.container: av.container.InputContainer | None = None
        self.frames: Iterator[av.VideoFrame] | None = None
        self.last = -1
        self.damaged: list[int] = []
        self.index = {int(p): i for i, p in enumerate(cam.pts)}

    def _open(self) -> None:
        self.container = av.open(str(self.cam.path))
        self.stream = self.container.streams.video[0]
        self.stream.codec_context.thread_count = 1

    def _seek(self, frame: int) -> None:
        fresh = self.container is None
        if fresh:
            self._open()
        start = int(self.cam.start_pts[frame])
        if not fresh or start != int(self.cam.pts[0]):
            self.container.seek(start, stream=self.stream, backward=True)
            self.stream.codec_context.flush_buffers()
        packets = self.container.demux(self.stream)
        first = next(packets, None)
        if first is not None and first.pts is not None and first.pts > start:
            # Some files send a seek to a later keyframe. Decoding from the top is slower but right.
            self.container.seek(int(self.cam.pts[0]), stream=self.stream, backward=True)
            self.stream.codec_context.flush_buffers()
            packets = self.container.demux(self.stream)
            first = next(packets, None)
        self.frames = self._decode(first, packets)

    def _decode(self, first: av.Packet | None, rest: Iterator[av.Packet]) -> Iterator[av.VideoFrame]:
        for packet in itertools.chain([first] if first is not None else [], rest):
            try:
                frames = packet.decode()
            except av.error.EOFError:
                return
            except av.error.FFmpegError:
                self._damage(packet.pts)
                continue
            for frame in frames:
                if frame.is_corrupt:
                    self._damage(frame.pts)
                yield frame

    def _damage(self, pts: int | None) -> None:
        at = self.index.get(pts)
        self.damaged.append(int(self.cam.position[at]) if at is not None else 0)

    def _image(self, frame: av.VideoFrame) -> np.ndarray:
        # HD footage is BT.709. Files that don't say so would otherwise be read as BT.601.
        source = Colorspace.ITU709 if frame.colorspace == UNSPECIFIED and frame.height >= 720 else None
        small = frame.reformat(width=self.width, height=self.height, format="rgb24", src_colorspace=source)
        return small.to_ndarray()

    def read(self, wanted: Sequence[int]) -> Iterator[tuple[int, np.ndarray | None]]:
        """Yield every wanted frame with its pixels, or None if the file is damaged there."""
        cam = self.cam
        for target in wanted:
            if target < 0:
                yield target, None
                continue
            image = None
            try:
                if self.frames is None or int(cam.start[target]) > self.last:
                    self._seek(target)
                pts = int(cam.pts[target])
                for frame in self.frames:
                    self.stats.add(decoded=1)
                    if frame.pts is None or frame.pts < pts:
                        continue
                    if frame.pts == pts:
                        first, here = int(cam.start[target]), int(cam.position[target])
                        if not any(first <= bad <= here for bad in self.damaged):
                            image = self._image(frame)
                    break
            except av.error.FFmpegError:
                self.close()
            self.last = max(self.last, int(cam.position[target]))
            yield target, image

    def close(self) -> None:
        self.frames = None
        if self.container is not None:
            self.container.close()
            self.container = None


def default_threads() -> int:
    return os.cpu_count() or 4


class SeekLoader:
    """Every sample on its own: open the file, jump to the keyframe, decode up to the frame."""

    def __init__(self, rigs: Sequence[Rig], spec: Spec, samples: Samples, threads: int | None = None) -> None:
        self.rigs, self.spec, self.samples = rigs, spec, samples
        self.threads = threads or default_threads()
        self.stats = Stats()

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def in_flight(self) -> int:
        """Samples worked on at once, enough to keep every thread busy."""
        return 1 + math.ceil(2 * self.threads / self.spec.views)

    def _view(self, rig: Rig, camera: int, moment: int, out: np.ndarray, valid: np.ndarray) -> None:
        frames = frames_of(rig, self.spec, moment, camera)
        reader = Reader(rig.cameras[camera], self.spec.width, self.spec.height, self.stats)
        got = dict(reader.read(sorted(set(frames))))
        reader.close()
        for t, f in enumerate(frames):
            if got[f] is not None:
                out[t], valid[t] = got[f], True
            else:
                self.stats.add(unreadable=1)

    def __iter__(self) -> Iterator[Sample]:
        spec, s = self.spec, self.samples
        shape = (spec.views, spec.frames, spec.height, spec.width, 3)
        with ThreadPoolExecutor(self.threads) as pool:
            waiting: deque[tuple[Sample, list]] = deque()
            coming = iter(range(len(s)))
            try:
                while True:
                    while len(waiting) < self.in_flight:
                        i = next(coming, None)
                        if i is None:
                            break
                        item = Sample(i, int(s.rig[i]), int(s.moment[i]), s.views[i], np.zeros(shape, np.uint8),
                                      np.zeros(shape[:2], bool))
                        waiting.append((item, [
                            pool.submit(self._view, self.rigs[item.rig], int(c), item.moment, out, valid)
                            for c, out, valid in zip(item.views, item.pixels, item.valid)
                        ]))
                    if not waiting:
                        return
                    item, jobs = waiting.popleft()
                    for job in jobs:
                        job.result()
                    self.stats.add(delivered=1)
                    yield item
            finally:
                for _, jobs in waiting:
                    for job in jobs:
                        job.cancel()


class SweepLoader:
    """One forward pass over the footage, samples out in a planned shuffled order.

    ``state_dict`` is two numbers. Loading it into a new loader continues with exactly the
    samples that hadn't been delivered, in the order they would have come.
    """

    def __init__(
        self,
        rigs: Sequence[Rig],
        spec: Spec,
        count: int,
        *,
        seed: int = 0,
        pool: int = 1024,
        lanes: int = 1,
        block: int = 10,
        lookahead: int = 2,
        threads: int | None = None,
    ) -> None:
        self.rigs, self.spec, self.count, self.seed = list(rigs), spec, count, seed
        self.options = {"pool": pool, "lanes": lanes, "block": block, "lookahead": lookahead}
        self.threads = threads or default_threads()
        self.epoch = 0
        self.delivered = 0
        self.stats = Stats()

    def __len__(self) -> int:
        return self.count

    def samples(self) -> Samples:
        return draw(self.rigs, self.spec, self.count, seed=[self.seed, self.epoch])

    def plan(self, skip: int = 0) -> Plan:
        return plan_sweep(self.rigs, self.spec, self.samples(), seed=[self.seed, self.epoch], skip=skip, **self.options)

    def fingerprint(self) -> str:
        """Changes when the footage or the settings do, because then the order changes too."""
        h = hashlib.sha256(repr((self.spec, self.count, self.seed, sorted(self.options.items()))).encode())
        for rig in self.rigs:
            h.update(repr((rig.name, [(c.name, c.frames, int(c.size.sum())) for c in rig.cameras])).encode())
        return h.hexdigest()[:16]

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "delivered": self.delivered, "fingerprint": self.fingerprint()}

    def load_state_dict(self, state: dict) -> None:
        if state["fingerprint"] != self.fingerprint():
            raise ValueError("this checkpoint was made with different footage or settings, so it can't be continued")
        self.epoch, self.delivered = int(state["epoch"]), int(state["delivered"])

    def __iter__(self) -> Iterator[Sample]:
        plan = self.plan(skip=self.delivered)
        run = _Run(self.rigs, plan, self.threads, self.stats)
        try:
            for sample in run:
                self.delivered += 1
                self.stats.add(delivered=1)
                yield sample
        finally:
            run.stop()
        self.epoch += 1
        self.delivered = 0


class _Run:
    """Worker threads for one pass. Steps finish in order, tasks inside them in any order."""

    def __init__(self, rigs: Sequence[Rig], plan: Plan, threads: int, stats: Stats) -> None:
        self.rigs, self.plan, self.stats = rigs, plan, stats
        spec = plan.spec
        self.shape = (spec.views, spec.frames, spec.height, spec.width, 3)
        self.buffers: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.readers: dict[tuple[int, int], Reader] = {}

        # Tasks on the same file in the same window have to run one after the other.
        self.next: dict[tuple[int, int], tuple[int, int]] = {}
        self.blocked: set[tuple[int, int]] = set()
        latest: dict[tuple[int, int], tuple[int, int]] = {}
        for k, step in enumerate(plan.steps):
            for j, task in enumerate(step):
                file = (task.window, task.camera)
                if file in latest:
                    self.next[latest[file]] = (k, j)
                    self.blocked.add((k, j))
                latest[file] = (k, j)
        self.last_task = set(latest.values())

        self.by_first_step: dict[int, list[int]] = {}
        for i in plan.order:
            self.by_first_step.setdefault(int(plan.first_step[i]), []).append(int(i))

        self.left = [len(step) for step in plan.steps]
        self.through = -1
        self.released = -1
        self.runnable: list[tuple[int, int]] = []
        self.stopping = False
        self.error: BaseException | None = None
        self.changed = threading.Condition()
        self._advance()
        self.workers = [threading.Thread(target=self._work, daemon=True) for _ in range(threads)]
        for w in self.workers:
            w.start()

    def _advance(self) -> None:
        while self.through + 1 < len(self.left) and self.left[self.through + 1] == 0:
            self.through += 1

    def _release(self, upto: int) -> None:
        """Let steps up to this one start, and make room for the samples they begin."""
        with self.changed:
            while self.released < min(upto, len(self.left) - 1):
                self.released += 1
                k = self.released
                for i in self.by_first_step.get(k, ()):
                    self.buffers[i] = (np.zeros(self.shape, np.uint8), np.zeros(self.shape[:2], bool))
                for j in range(len(self.plan.steps[k])):
                    if (k, j) not in self.blocked:
                        heapq.heappush(self.runnable, (k, j))
            self.changed.notify_all()

    def _work(self) -> None:
        while True:
            with self.changed:
                while not self.stopping and not self.runnable:
                    self.changed.wait()
                if self.stopping:
                    return
                k, j = heapq.heappop(self.runnable)
            try:
                self._do(k, j)
            except BaseException as e:  # handed to the consumer, which raises it
                with self.changed:
                    self.error = self.error or e
                    self.stopping = True
                    self.changed.notify_all()
                return
            with self.changed:
                self.left[k] -= 1
                self._advance()
                after = self.next.get((k, j))
                if after:
                    self.blocked.discard(after)
                    if after[0] <= self.released:
                        heapq.heappush(self.runnable, after)
                self.changed.notify_all()

    def _do(self, k: int, j: int) -> None:
        task, spec = self.plan.steps[k][j], self.plan.spec
        file = (task.window, task.camera)
        reader = self.readers.get(file)
        if reader is None:
            cam = self.rigs[self.plan.rig_of_window[task.window]].cameras[task.camera]
            reader = self.readers[file] = Reader(cam, spec.width, spec.height, self.stats)
        for frame, image in reader.read(list(task.wanted)):
            slots = task.wanted[frame]
            if image is None:
                self.stats.add(unreadable=len(slots))
                continue
            for i, v, t in slots:
                pixels, valid = self.buffers[i]
                pixels[v, t], valid[v, t] = image, True
        if (k, j) in self.last_task:
            reader.close()
            del self.readers[file]

    def __iter__(self) -> Iterator[Sample]:
        plan, s = self.plan, self.plan.samples
        for i, step in zip(plan.order, plan.ready):
            i, step = int(i), int(step)
            self._release(step + plan.lookahead)
            with self.changed:
                while self.through < step and self.error is None:
                    self.changed.wait()
                if self.error is not None:
                    raise self.error
            pixels, valid = self.buffers.pop(i)
            yield Sample(i, int(s.rig[i]), int(s.moment[i]), s.views[i], pixels, valid)

    def stop(self) -> None:
        with self.changed:
            self.stopping = True
            self.changed.notify_all()
        for w in self.workers:
            w.join()
        for reader in self.readers.values():
            reader.close()
        self.readers.clear()
