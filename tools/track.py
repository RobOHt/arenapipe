"""Find the centre of the action through the play, so every view can be aimed at it.

People are detected in nine views, their feet are dropped onto the floor, and only spots
that at least three views agree on are kept. The result is saved next to this file because
the detector is slow and its answer doesn't change.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import torch
from court import calibrate
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn

FPS = 25


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--first", type=int, default=100)
    ap.add_argument("--last", type=int, default=250)
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
                                              min_size=1080, max_size=1920, box_score_thresh=0.35).to(device).eval()
    views, _ = calibrate(a.scene)
    times = range(a.first, a.last, a.every)
    seen: dict[int, list[tuple[int, float, float]]] = {i: [] for i in times}
    for c in range(0, 36, 4):
        with av.open(str(a.scene / f"view_{c:03d}.mp4")) as f:
            stream = f.streams.video[0]
            f.seek(int(a.first / FPS / stream.time_base), stream=stream)
            for frame in f.decode(stream):
                i = round(float(frame.pts * stream.time_base) * FPS)
                if i >= a.last:
                    break
                if i not in seen:
                    continue
                pixels = torch.from_numpy(frame.reformat(1920, 1080, "rgb24").to_ndarray()).permute(2, 0, 1)
                with torch.no_grad():
                    found = model([pixels.float().div(255).to(device)])[0]
                boxes = found["boxes"][found["labels"] == 1].cpu().numpy() * 2
                if len(boxes):
                    feet = views[c].on_floor(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
                    seen[i] += [(c, x, y) for x, y in feet if abs(x) < 14.6 and abs(y) < 8.2]
    track = []
    for i in times:
        left, people = np.array(seen[i]), []
        while len(left):
            close = np.hypot(left[:, None, 1] - left[None, :, 1], left[:, None, 2] - left[None, :, 2]) < 0.9
            votes = np.array([len(set(left[row, 0])) for row in close])
            best = votes.argmax()
            if votes[best] < 3:
                break
            people.append(left[close[best], 1:].mean(0))
            left = left[~close[best]]
        spots = np.array(people)
        middle = np.median(spots, 0)
        near = np.argsort(np.hypot(*(spots - middle).T))[: max(5, int(len(spots) * 0.6))]
        track.append({"frame": i, "x": round(float(spots[near, 0].mean()), 2),
                      "y": round(float(spots[near, 1].mean()), 2), "people": len(spots)})
    out = Path(__file__).with_name("track.json")
    out.write_text(json.dumps(track, indent=0) + "\n")
    print(f"{len(track)} moments, {min(t['people'] for t in track)} to {max(t['people'] for t in track)} people found")


if __name__ == "__main__":
    main()
