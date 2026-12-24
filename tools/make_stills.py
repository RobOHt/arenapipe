"""The recording for browsers that can't decode single frames, and the picture for link previews."""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

CAMERA, MOMENT, WIDTH, HEIGHT = 27, 42, 1280, 720


def main() -> None:
    cache, out = Path(sys.argv[1]), Path(sys.argv[2])
    pictures = np.load(cache, mmap_mode="r")
    shape = (HEIGHT * 3 // 2, WIDTH)
    with av.open(str(out / "swing.mp4"), "w", options={"movflags": "+faststart"}) as f:
        s = f.add_stream("libx264", rate=15)
        c = s.codec_context
        c.width, c.height, c.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        c.options = {"crf": "27", "preset": "slow",
                     "x264-params": "colorprim=bt709:transfer=bt709:colormatrix=bt709"}
        for i in range(72):
            frame = av.VideoFrame.from_ndarray(np.array(pictures[(CAMERA + i) % 36, MOMENT]).reshape(shape), "yuv420p")
            frame.pts, frame.time_base = i, Fraction(1, 15)
            for p in s.encode(frame):
                f.mux(p)
        for p in s.encode():
            f.mux(p)
    planes = np.array(pictures[CAMERA, MOMENT]).reshape(shape)
    y, uv = planes[:HEIGHT].astype(np.float32), planes[HEIGHT:].reshape(2, HEIGHT // 2, WIDTH // 2)
    u, v = (cv2.resize(p, (WIDTH, HEIGHT)).astype(np.float32) - 128 for p in uv)
    luma = 1.164 * (y - 16)  # BT.709, studio range
    rgb = np.stack([luma + 1.793 * v, luma - 0.213 * u - 0.533 * v, luma + 2.112 * u], -1)
    picture = np.clip(rgb, 0, 255).astype(np.uint8)
    cv2.imwrite(str(out / "card.jpg"), picture[24:696, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 86])


if __name__ == "__main__":
    main()
