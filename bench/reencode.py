"""Make copies of a rig with keyframes closer together, all at the same quality.

Reads the quality sweep, finds the setting that gives each keyframe spacing the same PSNR,
and encodes every camera with it. Also writes the footage as one JPEG per frame, at the
JPEG quality that matches.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image
from quality_sweep import encode


def crf_for(rows: list[dict], gop: int, target: float) -> tuple[float, float]:
    """The quality setting that reaches the target PSNR, and the size it gives relative to the original."""
    by_crf = defaultdict(list)
    for r in rows:
        if r["gop"] == gop:
            by_crf[r["crf"]].append(r)
    crf = np.array(sorted(by_crf))
    psnr = np.array([np.mean([r["psnr_y"] for r in by_crf[q]]) for q in crf])
    size = np.array([sum(r["bytes"] for r in by_crf[q]) / sum(r["source_bytes"] for r in by_crf[q]) for q in crf])
    fit = np.polyfit(psnr, crf, 1)
    best = float(np.polyval(fit, target))
    return round(best, 1), float(np.exp(np.interp(target, psnr[::-1], np.log(size)[::-1])))


def jpeg_quality(paths: list[Path], target: float) -> tuple[int, float]:
    """Smallest PIL quality whose luma PSNR reaches the target on a few frames of a few cameras."""
    frames = []
    for p in paths:
        with av.open(str(p)) as f:
            frames += [x.to_image() for i, x in enumerate(f.decode(video=0)) if i in (20, 120, 220)]

    def psnr(img: Image.Image, q: int) -> float:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q, subsampling="4:2:0")
        a = np.asarray(img.convert("YCbCr"))[..., 0].astype(float)
        b = np.asarray(Image.open(buf).convert("YCbCr"))[..., 0].astype(float)
        return 10 * np.log10(255**2 / np.mean((a - b) ** 2))

    for q in range(85, 100):
        got = float(np.mean([psnr(x, q) for x in frames]))
        if got >= target:
            return q, got
    return 99, got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rig", type=Path)
    ap.add_argument("--sweep", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", type=float, default=46.5, help="luma PSNR against the original, in dB")
    ap.add_argument("--gops", type=int, nargs="+", default=[50, 25, 10, 5, 2, 1])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    rows = json.loads(a.sweep.read_text())
    sources = sorted(a.rig.glob("*.mp4"), key=lambda p: int(p.stem))
    original = sum(p.stat().st_size for p in sources)
    out = {"target_psnr_y": a.target, "original_bytes": original, "cameras": len(sources), "copies": []}

    for gop in a.gops:
        crf, _ = crf_for(rows, gop, a.target)
        folder = a.work / f"g{gop}"
        folder.mkdir(parents=True, exist_ok=True)
        todo = [p for p in sources if not (folder / p.name).exists()]
        start = time.perf_counter()
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda p, g=gop, q=crf, d=folder: encode(p, d / p.name, g, q, threads=3), todo))
        took = time.perf_counter() - start
        size = sum((folder / p.name).stat().st_size for p in sources)
        out["copies"].append({"kind": "hevc", "gop": gop, "crf": crf, "bytes": size, "encode_seconds": round(took, 1)})
        print(f"keyframe every {gop:3d}: crf {crf}, {size / original:.3f}x the original, {took:.0f}s", flush=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n")

    q, got = jpeg_quality([sources[i] for i in (3, 15, 27)], a.target)
    folder = a.work / "jpeg"

    def split(p: Path) -> int:
        d = folder / p.stem
        d.mkdir(parents=True, exist_ok=True)
        total = 0
        with av.open(str(p)) as f:
            for i, x in enumerate(f.decode(video=0)):
                x.to_image().save(d / f"{i:05d}.jpg", quality=q, subsampling="4:2:0")
                total += (d / f"{i:05d}.jpg").stat().st_size
        return total

    start = time.perf_counter()
    with ThreadPoolExecutor(10) as ex:
        size = sum(ex.map(split, sources))
    out["copies"].append({"kind": "jpeg", "gop": 1, "quality": q, "psnr_y": round(got, 2), "bytes": size,
                          "encode_seconds": round(time.perf_counter() - start, 1)})
    print(f"one JPEG per frame: quality {q} ({got:.1f} dB), {size / original:.3f}x the original", flush=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
