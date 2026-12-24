"""Cut six seconds of the 36 camera scene for the page, stored two ways.

First every view is re-aimed at the action, levelled, and scaled so the players are the same
size in all of them. Then the same pictures are encoded twice with the same settings:

  cam/      one file per camera and two seconds of play, like the original camera files
  moment/   one file per moment, holding that instant from all 36 cameras in a row
"""
from __future__ import annotations

import argparse
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from court import View, aim, calibrate

FPS, FIRST, COUNT, WINDOW, CAMERAS = 25, 100, 150, 50, 36


def smooth_track(path: Path) -> np.ndarray:
    """The point to look at for every frame, without the jitter of the detector."""
    rows = json.loads(path.read_text())
    at = np.arange(FIRST, FIRST + COUNT)
    out = np.empty((COUNT, 3))
    for k, name in enumerate("xy"):
        value = np.interp(at, [r["frame"] for r in rows], [r[name] for r in rows])
        padded = np.pad(value, 60, mode="edge")
        kernel = np.exp(-0.5 * (np.arange(-60, 61) / 20) ** 2)
        out[:, k] = np.convolve(padded, kernel / kernel.sum(), "valid")
    out[:, 2] = 1.4
    return out


def render(path: Path, view: View, look: np.ndarray, out: np.ndarray, width: int, height: int, across: float) -> None:
    """Decode one camera and write its re-aimed pictures as planar YUV into ``out[frame]``."""
    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        f.seek(int(FIRST / FPS / stream.time_base), stream=stream)
        for frame in f.decode(stream):
            i = round(float(frame.pts * stream.time_base) * FPS) - FIRST
            if i < 0:
                continue
            if i >= COUNT:
                break
            planes = frame.to_ndarray()
            h, w = frame.height, frame.width
            y, u, v = planes[:h], *planes[h:].reshape(2, h // 2, w // 2)
            mx, my = aim(view, look[i], across, width * 2, height * 2)
            big = cv2.remap(y, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            n = width * height
            out[i, :n] = cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA).ravel()
            cx, cy = cv2.resize(mx, (width, height)) / 2 - 0.25, cv2.resize(my, (width, height)) / 2 - 0.25
            for k, plane in enumerate((u, v)):
                half = cv2.remap(plane, cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                out[i, n + k * n // 4 : n + (k + 1) * n // 4] = cv2.resize(
                    half, (width // 2, height // 2), interpolation=cv2.INTER_AREA).ravel()


def encode(pictures: list[np.ndarray], width: int, height: int, crf: int, preset: str) -> tuple[bytes, list[bytes]]:
    """H.264 with one keyframe at the start and no B-frames. Returns the decoder setup and one packet per picture."""
    ctx = av.CodecContext.create("libx264", "w")
    ctx.width, ctx.height, ctx.pix_fmt, ctx.framerate = width, height, "yuv420p", FPS
    ctx.time_base = Fraction(1, FPS)
    ctx.thread_count = 1
    ctx.options = {"preset": preset, "crf": str(crf), "profile": "high", "x264-params":
                   f"keyint={len(pictures)}:min-keyint={len(pictures)}:scenecut=0:bframes=0:ref=1:annexb=0:"
                   "colorprim=bt709:transfer=bt709:colormatrix=bt709:repeat-headers=0:force-cfr=1"}
    ctx.flags |= av.codec.context.Flags.global_header
    packets = []
    for i, picture in enumerate(pictures):
        frame = av.VideoFrame.from_ndarray(picture.reshape(height * 3 // 2, width), format="yuv420p")
        frame.pts = i
        packets += [bytes(p) for p in ctx.encode(frame)]
    packets += [bytes(p) for p in ctx.encode(None)]
    if len(packets) != len(pictures):
        raise RuntimeError(f"{len(pictures)} pictures became {len(packets)} packets")
    return bytes(ctx.extradata), packets


def pack(packets: list[bytes]) -> bytes:
    """Count, sizes, then the packets, so the page doesn't need an MP4 reader."""
    return struct.pack(f"<H{len(packets)}I", len(packets), *map(len, packets)) + b"".join(packets)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, required=True, help="where to keep the rendered pictures between runs")
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=432)
    ap.add_argument("--across", type=float, default=13.0, help="metres of court across the picture at the action")
    ap.add_argument("--crf", type=int, default=27)
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()

    views, error = calibrate(a.scene)
    size = a.width * a.height * 3 // 2
    name = a.cache / f"play_{a.width}x{a.height}_{a.across:g}m.npy"
    if not name.exists():
        look = smooth_track(Path(__file__).with_name("track.json"))
        part = name.with_suffix(".part.npy")
        pictures = np.lib.format.open_memmap(part, "w+", np.uint8, (CAMERAS, COUNT, size))
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda c: render(a.scene / f"view_{c:03d}.mp4", views[c], look, pictures[c], a.width, a.height,
                                         a.across), range(CAMERAS)))
        pictures.flush()
        part.rename(name)
    pictures = np.load(name, mmap_mode="r")

    (a.out / "cam").mkdir(parents=True, exist_ok=True)
    (a.out / "moment").mkdir(parents=True, exist_ok=True)

    def by_camera(job: tuple[int, int]) -> tuple[bytes, list[int]]:
        c, w = job
        shots = [pictures[c, w * WINDOW + i] for i in range(WINDOW)]
        setup, packets = encode(shots, a.width, a.height, a.crf, a.preset)
        data = pack(packets)
        (a.out / "cam" / f"{c}-{w}.bin").write_bytes(data)
        return setup, [len(p) for p in packets]

    def by_moment(m: int) -> tuple[bytes, int]:
        setup, packets = encode([pictures[c, m] for c in range(CAMERAS)], a.width, a.height, a.crf, a.preset)
        data = pack(packets)
        (a.out / "moment" / f"{m}.bin").write_bytes(data)
        return setup, len(data)

    windows = COUNT // WINDOW
    with ThreadPoolExecutor(12) as ex:
        cams = list(ex.map(by_camera, [(c, w) for c in range(CAMERAS) for w in range(windows)]))
        moments = list(ex.map(by_moment, range(COUNT)))
    setups = {s for s, _ in cams}, {s for s, _ in moments}
    if any(len(s) != 1 for s in setups):
        raise RuntimeError("streams need different decoder setups")
    cam_setup, moment_setup = next(iter(setups[0])), next(iter(setups[1]))
    manifest = {
        "width": a.width, "height": a.height, "fps": FPS, "cameras": CAMERAS, "moments": COUNT, "window": WINDOW,
        "firstSecond": FIRST / FPS,
        "codec": {"cam": f"avc1.{cam_setup[1:4].hex()}", "moment": f"avc1.{moment_setup[1:4].hex()}"},
        "setup": {"cam": list(cam_setup), "moment": list(moment_setup)},
        "camSizes": [[cams[c * windows + w][1] for w in range(windows)] for c in range(CAMERAS)],
        "momentBytes": [m[1] for m in moments],
        "rig": [[round(float(x), 2) for x in v.centre] for v in views],
        "laneErrorMetres": round(error, 3),
    }
    (a.out / "play.json").write_text(json.dumps(manifest, separators=(",", ":")))
    total_cam, total_moment = sum(sum(b) for _, b in cams), sum(b for _, b in moments)
    print(f"{a.width}x{a.height} crf {a.crf}: camera files {total_cam / 1e6:.1f} MB, moment files "
          f"{total_moment / 1e6:.1f} MB, {total_moment / COUNT / 1e6:.2f} MB for each moment")


if __name__ == "__main__":
    main()
