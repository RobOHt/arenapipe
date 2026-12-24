"""What is inside a folder of camera files, read without decoding any video.

Compressed video stores most frames as changes to the frame before, so a decoder can
only start at a keyframe. This module works out, for every frame of every camera, where
decoding has to start and how many frames it takes to get there.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv"}


class RigError(ValueError):
    """The folder can't be used as a rig."""


@dataclass(frozen=True)
class Camera:
    """One camera file. All arrays are in display order, one entry per frame."""

    name: str
    path: Path
    codec: str = ""
    width: int = 0
    height: int = 0
    pts: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    seconds: np.ndarray = field(default_factory=lambda: np.empty(0))
    size: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    position: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    """Place of the frame in the file, which is the order a decoder has to read."""
    start: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    """Place in the file of the keyframe that decoding has to start from."""
    start_pts: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    problem: str = ""

    @property
    def frames(self) -> int:
        return len(self.pts)

    @property
    def keyframes(self) -> np.ndarray:
        return np.flatnonzero(self.position == self.start)

    @property
    def read_cost(self) -> np.ndarray:
        """Frames that go through the decoder to get each frame on its own, itself included."""
        return self.position - self.start + 1


def read_camera(path: Path, name: str | None = None) -> Camera:
    """Index one file from its packet table. A file that can't be read comes back with a problem."""
    path = Path(path)
    name = name or path.stem
    try:
        with av.open(str(path)) as f:
            if not f.streams.video:
                return Camera(name, path, problem="no video in this file")
            stream = f.streams.video[0]
            pts, size, is_key = [], [], []
            for packet in f.demux(stream):
                if packet.pts is None or packet.size == 0:
                    continue
                pts.append(packet.pts)
                size.append(packet.size)
                is_key.append(packet.is_keyframe)
            codec, width, height = stream.codec_context.name, stream.codec_context.width, stream.codec_context.height
            time_base = float(stream.time_base)
    except (av.error.FFmpegError, OSError) as e:
        return Camera(name, path, problem=f"can't be opened ({type(e).__name__})")
    if not pts:
        return Camera(name, path, problem="no frames in this file")
    if not is_key[0]:
        return Camera(name, path, problem="doesn't start with a keyframe")

    file_pts = np.array(pts, np.int64)
    keys = np.flatnonzero(is_key)
    which = np.searchsorted(keys, np.arange(len(pts)), side="right") - 1
    # A frame shown before its keyframe leans on the keyframe before that one as well.
    leading = (file_pts < file_pts[keys[which]]) & (which > 0)
    start_in_file = keys[which - leading]
    order = np.argsort(file_pts, kind="stable")
    return Camera(
        name=name, path=path, codec=codec, width=width, height=height,
        pts=file_pts[order], seconds=file_pts[order] * time_base, size=np.array(size, np.int64)[order],
        position=order.astype(np.int64), start=start_in_file[order].astype(np.int64),
        start_pts=file_pts[start_in_file[order]],
    )


@dataclass(frozen=True)
class Rig:
    """Cameras that filmed the same thing at the same time.

    ``frame[c, m]`` is the frame of camera ``c`` that shows moment ``m``, or -1 when that
    camera has no frame for it.
    """

    name: str
    cameras: tuple[Camera, ...]
    interval: float
    frame: np.ndarray

    @property
    def moments(self) -> int:
        return self.frame.shape[1]

    @property
    def bytes(self) -> int:
        return int(sum(c.size.sum() for c in self.cameras))

    @property
    def problems(self) -> dict[str, str]:
        found = {c.name: c.problem for c in self.cameras if c.problem}
        for c, row in zip(self.cameras, self.frame):
            missing = int((row < 0).sum())
            if not c.problem and missing:
                found[c.name] = f"no frame for {missing} of {self.moments} moments"
        return found

    def windows(self) -> list[tuple[int, int]]:
        """Stretches of time that can be decoded without the footage before them.

        The camera with the fewest keyframes decides, because every other camera can
        start at least as close to any given moment.
        """
        healthy = [c for c in range(len(self.cameras)) if self.cameras[c].frames]
        if not healthy:
            return []
        slowest = min(healthy, key=lambda c: len(self.cameras[c].keyframes))
        is_key = np.isin(self.frame[slowest], self.cameras[slowest].keyframes)
        starts = [0, *(int(m) for m in np.flatnonzero(is_key) if m > 0)]
        return list(zip(starts, [*starts[1:], self.moments]))


def _natural(path: Path) -> list:
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", path.stem)]


def build_rig(cameras: Sequence[Camera], name: str = "rig") -> Rig:
    healthy = [c for c in cameras if c.frames]
    if not healthy:
        raise RigError(f"{name}: none of the {len(cameras)} camera files can be read")
    gaps = np.concatenate([np.diff(c.seconds) for c in healthy if c.frames > 1] or [np.array([1 / 30])])
    interval = float(np.median(gaps))
    if interval <= 0:
        raise RigError(f"{name}: frame times don't move forward")
    first = min(c.seconds[0] for c in healthy)
    moments = max(int(round((c.seconds[-1] - first) / interval)) for c in healthy) + 1

    frame = np.full((len(cameras), moments), -1, np.int64)
    for c, cam in enumerate(cameras):
        if not cam.frames:
            continue
        at = (cam.seconds - first) / interval
        nearest = np.round(at).astype(np.int64)
        close = np.abs(at - nearest) < 0.5
        frame[c, nearest[close]] = np.flatnonzero(close)
    return Rig(name=name, cameras=tuple(cameras), interval=interval, frame=frame)


def open_rig(folder: str | Path, name: str | None = None, threads: int = 8) -> Rig:
    """Read every camera file in a folder. Files are matched up by their frame times."""
    from concurrent.futures import ThreadPoolExecutor

    folder = Path(folder)
    paths = sorted((p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES), key=_natural)
    if not paths:
        raise RigError(f"no camera files in {folder}")
    with ThreadPoolExecutor(threads) as pool:
        cameras = list(pool.map(read_camera, paths))
    return build_rig(cameras, name or folder.name)


def common(values: Iterable) -> object:
    """The most frequent value, for summaries."""
    return Counter(values).most_common(1)[0][0]
