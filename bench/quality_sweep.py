"""How much bigger do the camera files get when keyframes are closer together?

Encodes a few cameras at several keyframe spacings and several quality settings,
measures each result against the original, and writes one JSON row per encode.
`pick_crf.py` then reads the size of every spacing at the same quality.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def x265_args(gop: int, crf: float, threads: int) -> list[str]:
    # No B-frames and closed GOPs, the same structure as the original camera files.
    params = (
        f"keyint={gop}:min-keyint={gop}:scenecut=0:open-gop=0:bframes=0:"
        f"pools={threads}:frame-threads=1:log-level=error"
    )
    return ["-c:v", "libx265", "-preset", "fast", "-crf", str(crf), "-tag:v", "hvc1", "-x265-params", params]


def encode(src: Path, dst: Path, gop: int, crf: float, threads: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.mp4")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-an", *x265_args(gop, crf, threads),
         "-fps_mode", "passthrough", "-movflags", "+faststart", str(tmp)],
        check=True,
    )
    tmp.rename(dst)


def quality(src: Path, dst: Path, threads: int) -> dict[str, float]:
    graph = f"[0:v][1:v]libvmaf=n_threads={threads}:feature=name=psnr"
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(dst), "-i", str(src), "-lavfi",
         f"[0:v]split[a][b];[1:v]split[c][d];[a][c]psnr[p];[b][d]libvmaf=n_threads={threads}[v]",
         "-map", "[p]", "-f", "null", "-", "-map", "[v]", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr
    del graph
    return {
        "psnr_y": float(re.search(r"PSNR y:([\d.]+)", out).group(1)),
        "vmaf": float(re.search(r"VMAF score: ([\d.]+)", out).group(1)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rig", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--cameras", nargs="+", default=["3", "15", "27"])
    ap.add_argument("--gops", nargs="+", type=int, default=[250, 50, 25, 10, 5, 2, 1])
    ap.add_argument("--crfs", nargs="+", type=float, default=[14, 18, 22])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()

    def one(job: tuple[str, int, float]) -> dict:
        cam, gop, crf = job
        src = a.rig / f"{cam}.mp4"
        dst = a.work / f"g{gop}_q{crf:g}" / f"{cam}.mp4"
        if not dst.exists():
            encode(src, dst, gop, crf, threads=3)
        row = {"camera": cam, "gop": gop, "crf": crf, "bytes": dst.stat().st_size,
               "source_bytes": src.stat().st_size, **quality(src, dst, 3)}
        print(json.dumps(row), flush=True)
        return row

    jobs = [(c, g, q) for g in a.gops for q in a.crfs for c in a.cameras]
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
