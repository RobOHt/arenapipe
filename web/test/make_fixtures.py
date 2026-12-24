"""Small video files of awkward kinds, with what the Python index says about each.

The page has its own copy of the cost rules in TypeScript. Its tests read these files and
have to reach the same numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import av
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))
from arenapipe import read_camera  # noqa: E402


def write(path: Path, frames: int, gop: int, codec: str = "libx264", bframes: int = 0, movflags: str = "+faststart",
          open_gop: bool = False) -> None:
    rng = np.random.default_rng(1)
    with av.open(str(path), "w", options={"movflags": movflags} if movflags else {}) as f:
        s = f.add_stream(codec, rate=30)
        c = s.codec_context
        c.width, c.height, c.pix_fmt, c.gop_size, c.max_b_frames = 128, 72, "yuv420p", gop, bframes
        if codec == "libx265":
            c.options = {"preset": "ultrafast", "x265-params": f"keyint={gop}:min-keyint={gop}:scenecut=0:"
                         f"bframes={bframes}:open-gop={int(open_gop)}:crf=34:log-level=error"}
        else:
            c.options = {"preset": "ultrafast", "crf": "34", "sc_threshold": "0"}
        for i in range(frames):
            img = np.full((72, 128, 3), 40 + 2 * i % 180, np.uint8)
            img[20:50, (3 * i) % 100 : (3 * i) % 100 + 24] = 230
            noisy = np.clip(img + rng.integers(-5, 6, img.shape), 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(noisy, "rgb24")
            frame.pts = i
            for p in s.encode(frame):
                f.mux(p)
        for p in s.encode():
            f.mux(p)


KINDS = {
    "h264": dict(frames=60, gop=12),
    "h264-one-keyframe": dict(frames=48, gop=250),
    "h264-every-frame-key": dict(frames=20, gop=1),
    "h264-b-frames": dict(frames=70, gop=20, bframes=3),
    "h264-index-at-end": dict(frames=60, gop=15, movflags=""),
    "h264-fragmented": dict(frames=60, gop=15, movflags="+frag_keyframe+empty_moov+default_base_moof"),
    "hevc-open-gop": dict(frames=60, gop=20, codec="libx265", bframes=3, open_gop=True),
}

if __name__ == "__main__":
    expected = {}
    for name, kind in KINDS.items():
        path = HERE / "fixtures" / f"{name}.mp4"
        write(path, **kind)
        cam = read_camera(path)
        first_byte = np.concatenate([[0], np.cumsum(cam.size[np.argsort(cam.position)])])
        read = first_byte[cam.position + 1] - first_byte[cam.start]
        expected[name] = {
            "frames": cam.frames, "keyframes": len(cam.keyframes), "width": cam.width, "height": cam.height,
            "decodedPerRead": float(cam.read_cost.mean()), "worstRead": int(cam.read_cost.max()),
            "bytes": int(cam.size.sum()), "bytesPerRead": float(read.mean()),
        }
        print(f"{name:22s} {path.stat().st_size:6d} bytes  {expected[name]['decodedPerRead']:.2f} decoded per read")
    (HERE / "fixtures" / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
