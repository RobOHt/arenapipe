"""Small camera files whose pictures say which camera and which frame they are.

Every frame carries two rows of eight blocks, black or white. The top row is the camera
number in binary and the bottom row is the frame number. A test can read them back from the
pixels a loader hands over, so a wrong frame or a wrong camera can't pass.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

W, H = 256, 144


def picture(camera: int, frame: int, rng: np.random.Generator) -> np.ndarray:
    img = np.empty((H, W, 3), np.uint8)
    for row, number in enumerate((camera, frame)):
        for bit in range(8):
            on = (number >> (7 - bit)) & 1
            img[row * H // 2 : (row + 1) * H // 2, bit * W // 8 : (bit + 1) * W // 8] = 220 if on else 30
    return np.clip(img + rng.integers(-12, 13, img.shape), 0, 255).astype(np.uint8)


def read_picture(img: np.ndarray) -> tuple[int, int]:
    h, w = img.shape[:2]
    numbers = []
    for row in range(2):
        strip = img[row * h // 2 : (row + 1) * h // 2]
        bits = [strip[h // 8 : -h // 8, b * w // 8 + 2 : (b + 1) * w // 8 - 2].mean() > 125 for b in range(8)]
        numbers.append(int("".join("1" if b else "0" for b in bits), 2))
    return numbers[0], numbers[1]


def write_camera(path: Path, camera: int, frames: int, *, gop: int, codec: str = "libx264", bframes: int = 0,
                 skip: tuple[int, ...] = (), first_key_offset: int = 0, options: dict | None = None) -> Path:
    rng = np.random.default_rng(camera)
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as f:
        s = f.add_stream(codec, rate=25)
        ctx = s.codec_context
        ctx.width, ctx.height, ctx.pix_fmt = W, H, "yuv420p"
        ctx.gop_size, ctx.max_b_frames = gop, bframes
        if codec == "libx265":
            params = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes={bframes}:log-level=error"
            ctx.options = {"preset": "ultrafast", "x265-params": params, **(options or {})}
        else:
            ctx.options = {"preset": "ultrafast", "crf": "20", "sc_threshold": "0", **(options or {})}
        for i in range(frames):
            if i in skip:
                continue
            frame = av.VideoFrame.from_ndarray(picture(camera, i, rng), format="rgb24")
            frame.pts = i
            frame.time_base = Fraction(1, 25)
            if first_key_offset and i % gop == first_key_offset:
                frame.pict_type = av.video.frame.PictureType.I
            for packet in s.encode(frame):
                f.mux(packet)
        for packet in s.encode():
            f.mux(packet)
    return path


@pytest.fixture(scope="session")
def make_rig(tmp_path_factory):
    """Build a folder of camera files once per distinct request."""
    cache: dict[tuple, Path] = {}

    def make(cameras: int = 6, frames: int = 60, gop: int = 60, **kw) -> Path:
        key = (cameras, frames, gop, tuple(sorted((k, str(v)) for k, v in kw.items())))
        if key not in cache:
            folder = tmp_path_factory.mktemp("rig")
            for c in range(cameras):
                write_camera(folder / f"{c}.mp4", c, frames, gop=gop, **kw)
            cache[key] = folder
        return cache[key]

    return make
