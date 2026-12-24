"""Turn the dataset's camera calibration into court coordinates.

The calibration has no scale and no idea where the floor is. The painted lanes do: under
international rules they are 4.9 m wide and 5.8 m long, 28 m apart end to end. Their corners
were marked by hand in three views, which is enough to place the other thirty three.

Court coordinates are metres from the centre spot. x runs along the court, z is up.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LANE = {  # name: position on the court. A and B are the free throw corners, a and b the baseline corners.
    "A-": (-8.2, 2.45, 0), "A+": (-8.2, -2.45, 0), "a-": (-14, 2.45, 0), "a+": (-14, -2.45, 0),
    "B-": (8.2, 2.45, 0), "B+": (8.2, -2.45, 0), "b-": (14, 2.45, 0), "b+": (14, -2.45, 0),
}
MARKED = {  # camera: pixels at half resolution
    4: {"A+": (1067, 695), "A-": (730, 688), "B-": (858, 413), "B+": (1115, 420), "b-": (886, 350), "b+": (1125, 352)},
    13: {"A-": (553, 543), "A+": (562, 628), "a-": (258, 563), "a+": (238, 655),
         "B-": (1320, 478), "B+": (1408, 553), "b-": (1562, 460), "b+": (1665, 527)},
    31: {"A+": (1382, 512), "A-": (1408, 598), "a+": (1660, 523), "a-": (1722, 610),
         "B+": (585, 477), "B-": (527, 557), "b+": (322, 465), "b-": (240, 545)},
}


@dataclass
class View:
    """A calibrated camera in court coordinates."""

    matrix: np.ndarray
    distortion: np.ndarray
    rotation: np.ndarray  # court to camera
    centre: np.ndarray

    def project(self, points: np.ndarray) -> np.ndarray:
        """Pixels of points on the court, full resolution."""
        turn, _ = cv2.Rodrigues(self.rotation)
        pixels, _ = cv2.projectPoints(np.asarray(points, float).reshape(-1, 1, 3), turn, -self.rotation @ self.centre,
                                      self.matrix, self.distortion)
        return pixels[:, 0]

    def on_floor(self, pixels: np.ndarray) -> np.ndarray:
        """Where on the floor each pixel lands."""
        flat = cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), self.matrix, self.distortion)[:, 0]
        rays = np.c_[flat, np.ones(len(flat))] @ self.rotation
        return (self.centre - rays * (self.centre[2] / rays[:, 2:]))[:, :2]


def _read_colmap(folder: Path) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    lenses = {}
    with open(folder / "cameras.bin", "rb") as f:
        (count,) = struct.unpack("<Q", f.read(8))
        for _ in range(count):
            number, model, _, _ = struct.unpack("<iiQQ", f.read(24))
            if model != 4:
                raise ValueError("expected the OPENCV camera model")
            fx, fy, cx, cy, *distortion = struct.unpack("<8d", f.read(64))
            lenses[number] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(distortion)
    poses = {}
    with open(folder / "images.bin", "rb") as f:
        (count,) = struct.unpack("<Q", f.read(8))
        for _ in range(count):
            _, w, x, y, z, *t, lens = struct.unpack("<i4d3di", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            (points,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * points, 1)
            turn = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            poses[int(name.decode()[3:5])] = (*lenses[lens], turn, np.array(t))
    return poses


def calibrate(scene: Path) -> tuple[list[View], float]:
    """All 36 views in court coordinates, and the mean error of the lane corners in metres."""
    raw = _read_colmap(scene / "frame000000" / "distorted" / "sparse" / "0")
    found, real = [], []
    for corner, position in LANE.items():
        rows = []
        for camera, marks in MARKED.items():
            if corner in marks:
                matrix, distortion, turn, t = raw[camera]
                pixel = np.array([[marks[corner]]], float) * 2
                u = cv2.undistortPoints(pixel, matrix, distortion)[0, 0]
                p = np.c_[turn, t]
                rows += [u[0] * p[2] - p[0], u[1] * p[2] - p[1]]
        x = np.linalg.svd(np.array(rows))[2][-1]
        found.append(x[:3] / x[3])
        real.append(position)
    a, b = np.array(found), np.array(real, float)
    ma, mb = a.mean(0), b.mean(0)
    u, d, vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    turn = u @ flip @ vt
    scale = np.trace(np.diag(d) @ flip) / ((a - ma) ** 2).sum(1).mean()
    shift = mb - scale * turn @ ma
    error = np.linalg.norm((scale * (turn @ a.T)).T + shift - b, axis=1).mean()
    views = [View(raw[c][0], raw[c][1], raw[c][2] @ turn.T, scale * turn @ (-raw[c][2].T @ raw[c][3]) + shift)
             for c in sorted(raw)]
    return views, float(error)


def aim(view: View, target: np.ndarray, width_m: float, width: int, height: int, step: int = 16):
    """Pixel maps that turn this camera towards a point, level, with the subject at a fixed size.

    Turning a camera about its own centre doesn't change what it can see behind things, so
    this is exact. The maps are computed on a coarse grid because they are very smooth.
    """
    ahead = target - view.centre
    distance = np.linalg.norm(ahead)
    ahead = ahead / distance
    right = np.cross(ahead, (0, 0, 1.0))
    right /= np.linalg.norm(right)
    down = np.cross(ahead, right)
    focal = width * distance / width_m
    xs = np.arange(0, width + step, step, dtype=float)
    ys = np.arange(0, height + step, step, dtype=float)
    gx, gy = np.meshgrid((xs - width / 2) / focal, (ys - height / 2) / focal)
    points = view.centre + (ahead + gx[..., None] * right + gy[..., None] * down) * distance
    pixels = view.project(points.reshape(-1, 3)).reshape(*gx.shape, 2)
    fine = [cv2.resize(pixels[..., k].astype(np.float32), None, fx=step, fy=step, interpolation=cv2.INTER_LINEAR)
            for k in (0, 1)]
    half = step // 2  # cv2.resize puts coarse sample k at step * k + (step - 1) / 2
    return [m[half : half + height, half : half + width] for m in fine]
