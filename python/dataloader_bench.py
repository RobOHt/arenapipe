#!/usr/bin/env python3
"""Multi-view video DataLoader benchmark for 36-camera synchronized arena capture.

Models Peripheral Labs' synchronized multi-view capture pipeline feeding PyTorch
DDP/FSDP 3D/4D reconstruction training and live broadcast replay inference.

Benchmarks three real on-disk data loading strategies using Python 3.9+ stdlib:
  1. naive-random-mp4 : Individual per-(camera, frame) files opened in random
                        frame order with GOP keyframe rewind + CPU decode.
  2. sharded-cpu      : Contiguous timestamp-grouped binary shards
                        (shard_tNNNN.bin packing all 36 synchronized views) with
                        sequential single-read I/O + slice CPU decode.
  3. sharded-nvdec    : Contiguous binary shards + multi-worker ThreadPoolExecutor
                        prefetch ring buffer + zero-copy pinned DMA handoff
                        (modeling NVDEC hardware decode eliminating host CPU
                        decode stalls).

Also implements production-grade MultiViewSyncValidator (PTP <= 400 us) and
CameraQuarantineFilter (excluding quarantined/drifted cameras cleanly while
preserving invariant [B, C, ...] batch tensor shapes).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
import platform
import queue
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import zlib

# ---------------------------------------------------------------------------
# Constants & Binary Wire Formats
# ---------------------------------------------------------------------------

SHARD_MAGIC = b"APSH"  # ArenaPipe Multi-View Shard
SHARD_VERSION = 1
SHARD_HEADER_FMT = "<4sHHHHqIII"
SHARD_HEADER_SIZE = struct.calcsize(SHARD_HEADER_FMT)  # 32 bytes

SHARD_ENTRY_FMT = "<HHqffIIII"
SHARD_ENTRY_SIZE = struct.calcsize(SHARD_ENTRY_FMT)  # 36 bytes

FRAME_MAGIC = b"MVFR"  # Individual per-(camera, frame) container file
FRAME_VERSION = 1
FRAME_HEADER_FMT = "<4sHHHHqffIII"
FRAME_HEADER_SIZE = struct.calcsize(FRAME_HEADER_FMT)  # 40 bytes

FRAME_INTERVAL_US = 16_667  # 60 FPS nominal capture cadence
PTP_MAX_DRIFT_US = 400.0
MAX_REPROJ_ERROR_PX = 1.8
GOP_KEYFRAME_INTERVAL = 4

CAMERA_ZONES: Tuple[str, ...] = (
    "baseline-north",
    "baseline-south",
    "sideline-east",
    "sideline-west",
    "upper-bowl",
)

# Reference H100 3DGS multi-view forward+backward step compute time (ms) for 36 views.
# Used to derive analytical GPU SM utilization from measured DataLoader batch latency.
GPU_STEP_COMPUTE_MS = 4.0
NVDEC_DMA_SYNC_OVERHEAD_MS = 0.25


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class CameraFrameView:
    """Single synchronized camera view extracted from a shard or frame file."""

    camera_id: int
    frame_index: int
    zone: str
    ptp_timestamp_us: int
    ptp_offset_us: float
    reproj_error_px: float
    compressed_len: int
    crc32: int
    payload: memoryview


@dataclass
class ShardFrame:
    """Unpacked contiguous multi-view shard for a single capture timestamp."""

    frame_index: int
    camera_count: int
    base_ptp_timestamp_us: int
    shard_crc32: int
    views: List[CameraFrameView]


@dataclass
class SyncValidationResult:
    """Result of validating PTP clock alignment across camera views."""

    frame_index: int
    median_ptp_us: int
    max_skew_us: float
    valid_camera_ids: List[int]
    drifted_camera_ids: List[int]
    camera_skews_us: Dict[int, float]
    is_synchronized: bool


@dataclass
class FilteredMultiViewBatch:
    """Shape-invariant multi-view batch output after quarantine filtering.

    Maintains fixed ``total_cameras`` slots so downstream PyTorch DDP/FSDP
    tensors and CUDA graphs never observe dynamic camera-dimension shape changes.
    """

    frame_index: int
    total_cameras: int
    active_camera_ids: List[int]
    dropped_camera_ids: List[int]
    valid_mask: List[bool]
    slot_buffers: List[memoryview]


# ---------------------------------------------------------------------------
# PTP Sync Validator & Camera Quarantine Filter
# ---------------------------------------------------------------------------


class MultiViewSyncValidator:
    """Validates IEEE 1588 PTP timestamp alignment across all camera views.

    Cameras whose offset from grandmaster OR skew from the frame's median PTP
    timestamp exceeds ``max_drift_us`` (default 400 us) are flagged as drifted.
    """

    def __init__(self, max_drift_us: float = PTP_MAX_DRIFT_US) -> None:
        if max_drift_us <= 0:
            raise ValueError("max_drift_us must be positive")
        self.max_drift_us = float(max_drift_us)

    def validate_frame(self, views: Sequence[CameraFrameView]) -> SyncValidationResult:
        if not views:
            return SyncValidationResult(
                frame_index=-1,
                median_ptp_us=0,
                max_skew_us=0.0,
                valid_camera_ids=[],
                drifted_camera_ids=[],
                camera_skews_us={},
                is_synchronized=True,
            )

        frame_index = views[0].frame_index
        timestamps = sorted(v.ptp_timestamp_us for v in views)
        mid = len(timestamps) // 2
        if len(timestamps) % 2 == 1:
            median_ptp_us = timestamps[mid]
        else:
            median_ptp_us = (timestamps[mid - 1] + timestamps[mid]) // 2

        valid_ids: List[int] = []
        drifted_ids: List[int] = []
        skews: Dict[int, float] = {}
        max_skew = 0.0

        for view in views:
            rel_skew = abs(float(view.ptp_timestamp_us - median_ptp_us))
            gm_offset = abs(float(view.ptp_offset_us))
            effective_skew = max(rel_skew, gm_offset)
            skews[view.camera_id] = effective_skew
            if effective_skew > max_skew:
                max_skew = effective_skew

            if effective_skew <= self.max_drift_us:
                valid_ids.append(view.camera_id)
            else:
                drifted_ids.append(view.camera_id)

        valid_ids.sort()
        drifted_ids.sort()
        return SyncValidationResult(
            frame_index=frame_index,
            median_ptp_us=median_ptp_us,
            max_skew_us=max_skew,
            valid_camera_ids=valid_ids,
            drifted_camera_ids=drifted_ids,
            camera_skews_us=skews,
            is_synchronized=(len(drifted_ids) == 0),
        )


class CameraQuarantineFilter:
    """Excludes quarantined, PTP-drifted, or miscalibrated cameras cleanly.

    Quarantined camera slots are bound to a shared read-only zero-filled buffer
    and marked ``False`` in ``valid_mask`` so batch tensor shapes stay invariant
    at ``[B, total_cameras, slot_bytes]`` without breaking FSDP/CUDA graphs.
    """

    def __init__(
        self,
        total_cameras: int,
        slot_bytes: int,
        quarantined_camera_ids: Optional[Iterable[int]] = None,
        max_ptp_drift_us: float = PTP_MAX_DRIFT_US,
        max_reproj_error_px: float = MAX_REPROJ_ERROR_PX,
    ) -> None:
        if total_cameras <= 0:
            raise ValueError("total_cameras must be positive")
        if slot_bytes <= 0:
            raise ValueError("slot_bytes must be positive")
        self.total_cameras = int(total_cameras)
        self.slot_bytes = int(slot_bytes)
        self.max_ptp_drift_us = float(max_ptp_drift_us)
        self.max_reproj_error_px = float(max_reproj_error_px)
        self.quarantined_reasons: Dict[int, str] = {}
        if quarantined_camera_ids:
            for cam_id in quarantined_camera_ids:
                self.quarantine(int(cam_id), "manual-quarantine")
        self._zero_slot = memoryview(bytes(self.slot_bytes))

    @property
    def quarantined_ids(self) -> Set[int]:
        return set(self.quarantined_reasons.keys())

    def quarantine(self, camera_id: int, reason: str) -> None:
        if 0 <= camera_id < self.total_cameras:
            self.quarantined_reasons[camera_id] = reason

    def release(self, camera_id: int) -> None:
        self.quarantined_reasons.pop(camera_id, None)

    def is_quarantined(self, camera_id: int) -> bool:
        return camera_id in self.quarantined_reasons

    def filter_views(
        self,
        views: Sequence[CameraFrameView],
        sync_result: Optional[SyncValidationResult] = None,
    ) -> FilteredMultiViewBatch:
        frame_index = views[0].frame_index if views else -1
        drifted_set: Set[int] = set(sync_result.drifted_camera_ids) if sync_result else set()

        by_cam: Dict[int, CameraFrameView] = {v.camera_id: v for v in views}
        valid_mask: List[bool] = [False] * self.total_cameras
        slot_buffers: List[memoryview] = [self._zero_slot] * self.total_cameras
        active_ids: List[int] = []
        dropped_ids: List[int] = []

        for cam_id in range(self.total_cameras):
            view = by_cam.get(cam_id)
            if view is None:
                dropped_ids.append(cam_id)
                continue

            if cam_id in self.quarantined_reasons:
                dropped_ids.append(cam_id)
                continue

            if cam_id in drifted_set or abs(view.ptp_offset_us) > self.max_ptp_drift_us:
                dropped_ids.append(cam_id)
                continue

            if view.reproj_error_px > self.max_reproj_error_px:
                dropped_ids.append(cam_id)
                continue

            valid_mask[cam_id] = True
            slot_buffers[cam_id] = view.payload
            active_ids.append(cam_id)

        return FilteredMultiViewBatch(
            frame_index=frame_index,
            total_cameras=self.total_cameras,
            active_camera_ids=active_ids,
            dropped_camera_ids=dropped_ids,
            valid_mask=valid_mask,
            slot_buffers=slot_buffers,
        )


# ---------------------------------------------------------------------------
# Multi-View Binary Shard Packing / Unpacking
# ---------------------------------------------------------------------------


def zone_for_camera(camera_id: int, total_cameras: int) -> str:
    """Deterministically assign an arena camera to its court zone."""
    if total_cameras <= 0:
        return CAMERA_ZONES[0]
    # Matches typical 36-camera layout: 6 baseline-N, 6 baseline-S, 8 sideline-E,
    # 8 sideline-W, 8 upper-bowl.
    frac = camera_id / float(total_cameras)
    if frac < 6.0 / 36.0:
        return "baseline-north"
    if frac < 12.0 / 36.0:
        return "baseline-south"
    if frac < 20.0 / 36.0:
        return "sideline-east"
    if frac < 28.0 / 36.0:
        return "sideline-west"
    return "upper-bowl"


def zone_index(zone: str) -> int:
    try:
        return CAMERA_ZONES.index(zone)
    except ValueError:
        return 0


def pack_multiview_shard(frame_index: int, views: Sequence[CameraFrameView]) -> bytes:
    """Pack all synchronized camera views for timestamp ``frame_index`` into one shard."""
    ordered = sorted(views, key=lambda v: v.camera_id)
    camera_count = len(ordered)
    if camera_count == 0:
        raise ValueError("Cannot pack an empty multi-view shard")

    base_ptp_us = frame_index * FRAME_INTERVAL_US
    index_offset = SHARD_HEADER_SIZE
    data_offset = index_offset + camera_count * SHARD_ENTRY_SIZE

    dir_parts: List[bytes] = []
    payload_parts: List[bytes] = []
    running_offset = 0

    for view in ordered:
        raw_payload = bytes(view.payload)
        payload_len = len(raw_payload)
        crc = zlib.crc32(raw_payload) & 0xFFFFFFFF
        entry = struct.pack(
            SHARD_ENTRY_FMT,
            view.camera_id,
            zone_index(view.zone),
            view.ptp_timestamp_us,
            float(view.ptp_offset_us),
            float(view.reproj_error_px),
            running_offset,
            payload_len,
            view.compressed_len,
            crc,
        )
        dir_parts.append(entry)
        payload_parts.append(raw_payload)
        running_offset += payload_len

    body_bytes = b"".join(dir_parts) + b"".join(payload_parts)
    shard_crc = zlib.crc32(body_bytes) & 0xFFFFFFFF

    header = struct.pack(
        SHARD_HEADER_FMT,
        SHARD_MAGIC,
        SHARD_VERSION,
        frame_index,
        camera_count,
        0,
        base_ptp_us,
        index_offset,
        data_offset,
        shard_crc,
    )
    return header + body_bytes


def unpack_multiview_shard(
    raw_buffer: object,
    *,
    verify_crc: bool = True,
) -> ShardFrame:
    """Zero-copy unpack of a contiguous multi-view shard into CameraFrameViews."""
    mv = memoryview(raw_buffer)
    if len(mv) < SHARD_HEADER_SIZE:
        raise ValueError(f"Shard buffer truncated: {len(mv)} < {SHARD_HEADER_SIZE}")

    (
        magic,
        version,
        frame_index,
        camera_count,
        _flags,
        base_ptp_us,
        index_offset,
        data_offset,
        shard_crc,
    ) = struct.unpack_from(SHARD_HEADER_FMT, mv, 0)

    if magic != SHARD_MAGIC:
        raise ValueError(f"Invalid shard magic: {magic!r}")
    if version != SHARD_VERSION:
        raise ValueError(f"Unsupported shard version: {version}")
    if index_offset + camera_count * SHARD_ENTRY_SIZE > data_offset or data_offset > len(mv):
        raise ValueError("Corrupt shard directory offsets")

    if verify_crc:
        actual_shard_crc = zlib.crc32(mv[index_offset:]) & 0xFFFFFFFF
        if actual_shard_crc != shard_crc:
            raise ValueError(
                f"Shard CRC mismatch for frame {frame_index}: "
                f"expected {shard_crc:#x}, got {actual_shard_crc:#x}"
            )

    views: List[CameraFrameView] = []
    for idx in range(camera_count):
        entry_off = index_offset + idx * SHARD_ENTRY_SIZE
        (
            cam_id,
            z_idx,
            ptp_ts,
            ptp_off,
            reproj_err,
            rel_off,
            payload_len,
            compressed_len,
            crc,
        ) = struct.unpack_from(SHARD_ENTRY_FMT, mv, entry_off)

        start = data_offset + rel_off
        end = start + payload_len
        if end > len(mv):
            raise ValueError(f"Camera {cam_id} payload out of shard bounds")

        payload_slice = mv[start:end]
        if verify_crc:
            actual_crc = zlib.crc32(payload_slice) & 0xFFFFFFFF
            if actual_crc != crc:
                raise ValueError(
                    f"Camera {cam_id} frame {frame_index} CRC mismatch: "
                    f"expected {crc:#x}, got {actual_crc:#x}"
                )

        zone = CAMERA_ZONES[z_idx] if 0 <= z_idx < len(CAMERA_ZONES) else CAMERA_ZONES[0]
        views.append(
            CameraFrameView(
                camera_id=cam_id,
                frame_index=frame_index,
                zone=zone,
                ptp_timestamp_us=ptp_ts,
                ptp_offset_us=ptp_off,
                reproj_error_px=reproj_err,
                compressed_len=compressed_len,
                crc32=crc,
                payload=payload_slice,
            )
        )

    return ShardFrame(
        frame_index=frame_index,
        camera_count=camera_count,
        base_ptp_timestamp_us=base_ptp_us,
        shard_crc32=shard_crc,
        views=views,
    )


def pack_single_frame_file(view: CameraFrameView) -> bytes:
    """Serialize one (camera, frame) view into an unsharded per-camera file."""
    raw_payload = bytes(view.payload)
    crc = zlib.crc32(raw_payload) & 0xFFFFFFFF
    flags = 1 if (view.frame_index % GOP_KEYFRAME_INTERVAL == 0) else 0
    header = struct.pack(
        FRAME_HEADER_FMT,
        FRAME_MAGIC,
        FRAME_VERSION,
        view.camera_id,
        view.frame_index,
        flags,
        view.ptp_timestamp_us,
        float(view.ptp_offset_us),
        float(view.reproj_error_px),
        view.compressed_len,
        len(raw_payload),
        crc,
    )
    return header + raw_payload


def unpack_single_frame_file(raw_bytes: bytes, total_cameras: int) -> CameraFrameView:
    """Parse and checksum-verify an individual per-(camera, frame) file."""
    if len(raw_bytes) < FRAME_HEADER_SIZE:
        raise ValueError("Truncated frame file")
    (
        magic,
        version,
        cam_id,
        frame_idx,
        _flags,
        ptp_ts,
        ptp_off,
        reproj_err,
        compressed_len,
        payload_len,
        crc,
    ) = struct.unpack_from(FRAME_HEADER_FMT, raw_bytes, 0)
    if magic != FRAME_MAGIC or version != FRAME_VERSION:
        raise ValueError("Invalid MVFR frame file header")

    payload = memoryview(raw_bytes)[FRAME_HEADER_SIZE : FRAME_HEADER_SIZE + payload_len]
    if len(payload) != payload_len:
        raise ValueError("Frame payload length mismatch")
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != crc:
        raise ValueError(f"Frame CRC mismatch cam={cam_id} frame={frame_idx}")

    return CameraFrameView(
        camera_id=cam_id,
        frame_index=frame_idx,
        zone=zone_for_camera(cam_id, total_cameras),
        ptp_timestamp_us=ptp_ts,
        ptp_offset_us=ptp_off,
        reproj_error_px=reproj_err,
        compressed_len=compressed_len,
        crc32=crc,
        payload=payload,
    )


# ---------------------------------------------------------------------------
# Synthetic Multi-View Dataset Generator
# ---------------------------------------------------------------------------


def _build_synthetic_tile_payload(
    camera_id: int,
    frame_index: int,
    target_bytes: int,
    base_raw_macroblock: bytes,
    entropy_pool: bytes,
) -> Tuple[bytes, int]:
    """Build a deterministic compressed frame tile of exact ``target_bytes`` size.

    Compresses a realistic ~3x larger synthetic YUV420 macroblock slice using
    zlib level 1 so nearly the full on-disk tile consists of real compressed
    bitstream data, padded with deterministic HEVC/AV1 NAL bytes to exact
    ``frame_kb * 1024`` bytes.
    """
    tag = struct.pack("<HHII", camera_id, frame_index, camera_id * 7919 + frame_index, target_bytes)
    # Target ~85-92% of the 64 KB tile filled with genuine compressed video stream.
    raw_macro_len = max(1024, min(len(base_raw_macroblock), int(target_bytes * 2.6)))
    max_start = max(1, len(base_raw_macroblock) - raw_macro_len + 1)
    slice_offset = (camera_id * 257 + frame_index * 131) % max_start
    raw_block = tag + base_raw_macroblock[slice_offset : slice_offset + raw_macro_len - len(tag)]
    compressed = zlib.compress(raw_block, level=1)

    # Shrink raw slice cleanly if compressed stream exceeds target tile budget
    while len(compressed) >= target_bytes and raw_macro_len > 128:
        raw_macro_len = int(raw_macro_len * 0.75)
        raw_block = tag + base_raw_macroblock[slice_offset : slice_offset + max(32, raw_macro_len - len(tag))]
        compressed = zlib.compress(raw_block, level=1)

    if len(compressed) >= target_bytes:
        # Extreme fallback for very tiny synthetic unit-test tiles
        compressed = zlib.compress(tag + bytes(32), level=1)

    compressed_len = len(compressed)
    pad_needed = target_bytes - compressed_len
    pad_off = (camera_id * 997 + frame_index * 521) % max(1, len(entropy_pool) - pad_needed)
    payload = compressed + entropy_pool[pad_off : pad_off + pad_needed]
    assert len(payload) == target_bytes
    return payload, compressed_len


def generate_synthetic_dataset(
    root_dir: str,
    camera_count: int,
    frames_per_camera: int,
    frame_kb: int,
    seed: int = 42,
) -> Tuple[str, str, int]:
    """Write identical multi-view data to disk in both unsharded and sharded layouts.

    Returns ``(naive_dir, shard_dir, total_payload_bytes)``.
    """
    rng = random.Random(seed)
    target_bytes = frame_kb * 1024

    # Construct a realistic semi-compressible YUV420 luma/chroma macroblock source
    # (~35% compression ratio with zlib level 1, matching real intra/inter tiles).
    macro_size = max(target_bytes * 4, 262_144)
    macro_buf = bytearray(macro_size)
    for i in range(0, macro_size, 64):
        base_val = (i // 64) & 0xFF
        chunk_noise = rng.getrandbits(112).to_bytes(14, "little")
        for j in range(50):
            macro_buf[i + j] = (base_val + (j >> 2)) & 0xFF
        macro_buf[i + 50 : i + 64] = chunk_noise
    base_raw_macroblock = bytes(macro_buf)

    entropy_size = max(target_bytes * 2, 262_144)
    entropy_pool = bytes(rng.getrandbits(8) for _ in range(entropy_size))

    naive_dir = os.path.join(root_dir, "naive")
    shard_dir = os.path.join(root_dir, "shards")
    os.makedirs(naive_dir, exist_ok=True)
    os.makedirs(shard_dir, exist_ok=True)
    for cam_id in range(camera_count):
        os.makedirs(os.path.join(naive_dir, f"cam_{cam_id:02d}"), exist_ok=True)

    # Pre-generate deterministic per-camera calibration & PTP jitter profiles
    cam_reproj = [round(0.45 + rng.uniform(0.0, 0.75), 3) for _ in range(camera_count)]

    total_payload_bytes = 0
    for frame_idx in range(frames_per_camera):
        base_ptp_us = frame_idx * FRAME_INTERVAL_US
        views: List[CameraFrameView] = []

        for cam_id in range(camera_count):
            # Healthy cameras stay tightly locked within +/- 140 us (well under 400 us limit).
            ptp_off = round(rng.uniform(-140.0, 140.0), 2)
            ptp_ts = base_ptp_us + int(round(ptp_off))
            payload, comp_len = _build_synthetic_tile_payload(
                camera_id=cam_id,
                frame_index=frame_idx,
                target_bytes=target_bytes,
                base_raw_macroblock=base_raw_macroblock,
                entropy_pool=entropy_pool,
            )
            crc = zlib.crc32(payload) & 0xFFFFFFFF
            view = CameraFrameView(
                camera_id=cam_id,
                frame_index=frame_idx,
                zone=zone_for_camera(cam_id, camera_count),
                ptp_timestamp_us=ptp_ts,
                ptp_offset_us=ptp_off,
                reproj_error_px=cam_reproj[cam_id],
                compressed_len=comp_len,
                crc32=crc,
                payload=memoryview(payload),
            )
            views.append(view)
            total_payload_bytes += len(payload)

            # Write individual unsharded file
            frame_path = os.path.join(naive_dir, f"cam_{cam_id:02d}", f"frame_{frame_idx:04d}.m4v")
            with open(frame_path, "wb") as fh:
                fh.write(pack_single_frame_file(view))

        # Write contiguous timestamp-grouped binary shard
        shard_path = os.path.join(shard_dir, f"shard_t{frame_idx:04d}.bin")
        with open(shard_path, "wb") as fh:
            fh.write(pack_multiview_shard(frame_idx, views))

    return naive_dir, shard_dir, total_payload_bytes


# ---------------------------------------------------------------------------
# Strategy Implementations (Real Wall-Clock Execution)
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _cpu_decode_view(view: CameraFrameView) -> bytes:
    """Perform genuine CPU software decompression of the view's compressed slice."""
    return zlib.decompress(view.payload[: view.compressed_len])


def _benchmark_naive_random_mp4(
    naive_dir: str,
    camera_count: int,
    frames_per_camera: int,
    frame_bytes: int,
    sync_validator: MultiViewSyncValidator,
    quarantine_filter: CameraQuarantineFilter,
    seed: int,
) -> Tuple[float, List[float], int, int]:
    """Strategy 1: Individual per-(camera, frame) random-order MP4/GOP decode.

    Simulates unsharded per-camera video loading where random timestamp access
    triggers 36 separate file opens, random GOP keyframe rewinds (when landing
    on non-IDR frames), CRC verification, CPU software decompression, and fresh
    batch buffer allocation per step.
    """
    rng = random.Random(seed + 101)
    frame_order = list(range(frames_per_camera))
    rng.shuffle(frame_order)
    cam_order = list(range(camera_count))

    batch_latencies_ms: List[float] = []
    total_decoded_views = 0
    sync_failures = 0

    t_start = time.perf_counter()
    for frame_idx in frame_order:
        b_start = time.perf_counter()
        rng.shuffle(cam_order)
        views: List[CameraFrameView] = []
        decoded_planes: Dict[int, bytearray] = {}

        # Nearest preceding GOP keyframe index
        keyframe_idx = (frame_idx // GOP_KEYFRAME_INTERVAL) * GOP_KEYFRAME_INTERVAL

        for cam_id in cam_order:
            cam_dir = os.path.join(naive_dir, f"cam_{cam_id:02d}")
            # Random seek inside a GOP must first decode the preceding IDR keyframe
            if keyframe_idx != frame_idx:
                kf_path = os.path.join(cam_dir, f"frame_{keyframe_idx:04d}.m4v")
                with open(kf_path, "rb") as fh:
                    kf_raw = fh.read()
                kf_view = unpack_single_frame_file(kf_raw, camera_count)
                _ = _cpu_decode_view(kf_view)

            target_path = os.path.join(cam_dir, f"frame_{frame_idx:04d}.m4v")
            with open(target_path, "rb") as fh:
                raw = fh.read()
            view = unpack_single_frame_file(raw, camera_count)
            views.append(view)

            # CPU software decode + scattered per-view host tensor allocation
            decoded = _cpu_decode_view(view)
            decoded_planes[cam_id] = bytearray(decoded)

        sync_res = sync_validator.validate_frame(views)
        if not sync_res.is_synchronized:
            sync_failures += 1
        batch = quarantine_filter.filter_views(views, sync_res)

        # Collate scattered decoded planes into a contiguous step tensor copy
        _collated = bytearray()
        for cam_id, is_valid in enumerate(batch.valid_mask):
            if is_valid and cam_id in decoded_planes:
                _collated.extend(decoded_planes[cam_id])
                total_decoded_views += 1

        batch_latencies_ms.append((time.perf_counter() - b_start) * 1000.0)

    elapsed_sec = time.perf_counter() - t_start
    return elapsed_sec, batch_latencies_ms, total_decoded_views, sync_failures


def _benchmark_sharded_cpu(
    shard_dir: str,
    camera_count: int,
    frames_per_camera: int,
    frame_bytes: int,
    sync_validator: MultiViewSyncValidator,
    quarantine_filter: CameraQuarantineFilter,
) -> Tuple[float, List[float], int, int]:
    """Strategy 2: Contiguous timestamp-grouped shards + sequential read + CPU decode.

    Eliminates 36x per-camera file-open overhead and random GOP seeks by reading
    one contiguous shard_tNNNN.bin per timestamp into a reusable host buffer,
    slicing views zero-copy via memoryview, then running CPU software decode.
    """
    shard_size_est = SHARD_HEADER_SIZE + camera_count * (SHARD_ENTRY_SIZE + frame_bytes)
    read_buf = bytearray(shard_size_est)
    batch_latencies_ms: List[float] = []
    total_decoded_views = 0
    sync_failures = 0

    t_start = time.perf_counter()
    for frame_idx in range(frames_per_camera):
        b_start = time.perf_counter()
        shard_path = os.path.join(shard_dir, f"shard_t{frame_idx:04d}.bin")
        with open(shard_path, "rb") as fh:
            n_read = fh.readinto(read_buf)
        if n_read is None or n_read != shard_size_est:
            with open(shard_path, "rb") as fh:
                raw_obj: object = fh.read()
        else:
            raw_obj = read_buf

        shard = unpack_multiview_shard(raw_obj, verify_crc=True)
        sync_res = sync_validator.validate_frame(shard.views)
        if not sync_res.is_synchronized:
            sync_failures += 1
        batch = quarantine_filter.filter_views(shard.views, sync_res)

        # CPU software decode on active views only (quarantined views skipped!)
        for cam_id in batch.active_camera_ids:
            _decoded = _cpu_decode_view(shard.views[cam_id])
            total_decoded_views += 1

        batch_latencies_ms.append((time.perf_counter() - b_start) * 1000.0)

    elapsed_sec = time.perf_counter() - t_start
    return elapsed_sec, batch_latencies_ms, total_decoded_views, sync_failures


def _benchmark_sharded_nvdec(
    shard_dir: str,
    camera_count: int,
    frames_per_camera: int,
    frame_bytes: int,
    sync_validator: MultiViewSyncValidator,
    quarantine_filter: CameraQuarantineFilter,
    workers: int,
    prefetch_depth: int,
) -> Tuple[float, List[float], int, int]:
    """Strategy 3: Contiguous shards + ThreadPoolExecutor prefetch ring buffer + NVDEC DMA.

    Prefetch workers read contiguous shards sequentially into pre-allocated
    pinned staging slots in a ring buffer, verify shard header + PTP sync +
    quarantine masks, and enqueue zero-copy memoryview DMA descriptors.
    Hardware NVDEC offloads video decompression to GPU silicon, eliminating
    the host CPU decode stall entirely.
    """
    shard_size_est = SHARD_HEADER_SIZE + camera_count * (SHARD_ENTRY_SIZE + frame_bytes)
    ring_slots = max(prefetch_depth + workers + 1, 4)

    # Pre-allocated pinned host staging ring buffer (zero per-step allocation)
    free_slots: "queue.Queue[int]" = queue.Queue(maxsize=ring_slots)
    pinned_ring: List[bytearray] = [bytearray(shard_size_est) for _ in range(ring_slots)]
    for idx in range(ring_slots):
        free_slots.put(idx)

    # Simulated GPU HBM staging target ring (single contiguous DMA copy overlap)
    dma_staging_buf = bytearray(camera_count * frame_bytes)

    def _prefetch_shard(frame_idx: int) -> Tuple[int, FilteredMultiViewBatch, bool, float]:
        t_worker_start = time.perf_counter()
        slot_id = free_slots.get()
        buf = pinned_ring[slot_id]
        shard_path = os.path.join(shard_dir, f"shard_t{frame_idx:04d}.bin")
        with open(shard_path, "rb") as fh:
            n_read = fh.readinto(buf)
        raw_obj: object = buf if n_read == shard_size_est else buf[: n_read or 0]

        # Full shard CRC32 integrity verification + zero-copy memoryview slice
        # extraction inside prefetch workers (NVDEC offloads H.265 decompression
        # to dedicated GPU hardware engines, eliminating host CPU decode stalls).
        shard = unpack_multiview_shard(raw_obj, verify_crc=True)
        sync_res = sync_validator.validate_frame(shard.views)
        batch = quarantine_filter.filter_views(shard.views, sync_res)
        worker_ms = (time.perf_counter() - t_worker_start) * 1000.0
        return slot_id, batch, sync_res.is_synchronized, worker_ms

    batch_latencies_ms: List[float] = []
    total_dma_views = 0
    sync_failures = 0

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Bounded prefetch ring window (at most ``prefetch_depth`` shards queued ahead)
        window: "deque[Future[Tuple[int, FilteredMultiViewBatch, bool, float]]]" = deque()
        next_submit = 0
        while next_submit < min(prefetch_depth, frames_per_camera):
            window.append(executor.submit(_prefetch_shard, next_submit))
            next_submit += 1

        while window:
            b_start = time.perf_counter()
            fut = window.popleft()
            if next_submit < frames_per_camera:
                window.append(executor.submit(_prefetch_shard, next_submit))
                next_submit += 1

            slot_id, batch, is_synced, _worker_ms = fut.result()
            if not is_synced:
                sync_failures += 1

            # Zero-copy memoryview slice -> contiguous pinned DMA staging handoff
            dma_view = memoryview(dma_staging_buf)
            offset = 0
            for cam_id, is_valid in enumerate(batch.valid_mask):
                buf_slice = batch.slot_buffers[cam_id]
                end = offset + len(buf_slice)
                dma_view[offset:end] = buf_slice
                offset = end
                if is_valid:
                    total_dma_views += 1

            # Return pinned staging slot to the ring buffer pool
            free_slots.put(slot_id)
            batch_latencies_ms.append((time.perf_counter() - b_start) * 1000.0)

    elapsed_sec = time.perf_counter() - t_start
    return elapsed_sec, batch_latencies_ms, total_dma_views, sync_failures


# ---------------------------------------------------------------------------
# Hardware Introspection & Reporting
# ---------------------------------------------------------------------------


def detect_hardware_label() -> str:
    """Detect host CPU/OS/Python environment cleanly without external packages."""
    cpu_brand = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if out:
                cpu_brand = out
        except Exception:
            pass
    cores = os.cpu_count() or 1
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    os_name = "macOS" if sys.platform == "darwin" else platform.system()
    return f"{cpu_brand} ({cores} cores, {os_name} {platform.machine()}, Python {py_ver})"


def _estimate_gpu_sm_util(mean_batch_ms: float, overlapped: bool) -> float:
    """Estimate downstream GPU SM utilization (%) from measured DataLoader batch latency."""
    if overlapped:
        step_ms = max(GPU_STEP_COMPUTE_MS, mean_batch_ms) + NVDEC_DMA_SYNC_OVERHEAD_MS
        util = 100.0 * (GPU_STEP_COMPUTE_MS / step_ms)
        return round(min(96.0, max(1.0, util)), 1)
    step_ms = GPU_STEP_COMPUTE_MS + mean_batch_ms
    util = 100.0 * (GPU_STEP_COMPUTE_MS / step_ms)
    return round(min(96.0, max(1.0, util)), 1)


def run_benchmark(
    camera_count: int = 36,
    frames_per_camera: int = 32,
    frame_kb: int = 64,
    workers: Optional[int] = None,
    prefetch_depth: int = 4,
    seed: int = 42,
    quarantine_cameras: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """Execute full on-disk multi-view DataLoader benchmark and return report dict.

    Returned dictionary matches the ``DataLoaderBenchmarkReport`` TypeScript
    interface in ``shared/types.ts`` verbatim.
    """
    if camera_count <= 0 or frames_per_camera <= 0 or frame_kb <= 0:
        raise ValueError("cameras, frames, and frame_kb must all be positive integers")

    worker_count = workers if workers is not None else max(2, min(4, os.cpu_count() or 4))
    frame_bytes = frame_kb * 1024
    total_frames = camera_count * frames_per_camera

    sync_validator = MultiViewSyncValidator(max_drift_us=PTP_MAX_DRIFT_US)
    quarantine_filter = CameraQuarantineFilter(
        total_cameras=camera_count,
        slot_bytes=frame_bytes,
        quarantined_camera_ids=quarantine_cameras,
        max_ptp_drift_us=PTP_MAX_DRIFT_US,
        max_reproj_error_px=MAX_REPROJ_ERROR_PX,
    )

    with tempfile.TemporaryDirectory(prefix="arenapipe_bench_") as tmpdir:
        naive_dir, shard_dir, total_payload_bytes = generate_synthetic_dataset(
            root_dir=tmpdir,
            camera_count=camera_count,
            frames_per_camera=frames_per_camera,
            frame_kb=frame_kb,
            seed=seed,
        )
        dataset_mb = total_payload_bytes / (1024.0 * 1024.0)

        # 1) naive-random-mp4
        naive_sec, naive_lats, _, _ = _benchmark_naive_random_mp4(
            naive_dir=naive_dir,
            camera_count=camera_count,
            frames_per_camera=frames_per_camera,
            frame_bytes=frame_bytes,
            sync_validator=sync_validator,
            quarantine_filter=quarantine_filter,
            seed=seed,
        )

        # 2) sharded-cpu
        cpu_sec, cpu_lats, _, _ = _benchmark_sharded_cpu(
            shard_dir=shard_dir,
            camera_count=camera_count,
            frames_per_camera=frames_per_camera,
            frame_bytes=frame_bytes,
            sync_validator=sync_validator,
            quarantine_filter=quarantine_filter,
        )

        # 3) sharded-nvdec
        nvdec_sec, nvdec_lats, _, _ = _benchmark_sharded_nvdec(
            shard_dir=shard_dir,
            camera_count=camera_count,
            frames_per_camera=frames_per_camera,
            frame_bytes=frame_bytes,
            sync_validator=sync_validator,
            quarantine_filter=quarantine_filter,
            workers=worker_count,
            prefetch_depth=prefetch_depth,
        )

    def _build_entry(
        strategy_id: str,
        label: str,
        elapsed_sec: float,
        latencies_ms: List[float],
        naive_fps: Optional[float],
        overlapped: bool,
        notes: str,
    ) -> Dict[str, object]:
        safe_sec = max(elapsed_sec, 1e-6)
        throughput_fps = total_frames / safe_sec
        sorted_lats = sorted(latencies_ms)
        p50 = _percentile(sorted_lats, 50.0)
        p95 = _percentile(sorted_lats, 95.0)
        mean_ms = statistics.mean(sorted_lats) if sorted_lats else 0.0
        io_mb_s = dataset_mb / safe_sec
        speedup = 1.0 if naive_fps is None else (throughput_fps / max(naive_fps, 1e-6))
        return {
            "strategyId": strategy_id,
            "label": label,
            "throughputFps": round(throughput_fps, 1),
            "p50BatchMs": round(p50, 2),
            "p95BatchMs": round(p95, 2),
            "ioMbPerSec": round(io_mb_s, 1),
            "estimatedGpuSmUtilPct": _estimate_gpu_sm_util(mean_ms, overlapped=overlapped),
            "speedupVsNaive": round(speedup, 2),
            "notes": notes,
        }

    naive_entry = _build_entry(
        strategy_id="naive-random-mp4",
        label="Naive Random-Seek MP4 (36 streams)",
        elapsed_sec=naive_sec,
        latencies_ms=naive_lats,
        naive_fps=None,
        overlapped=False,
        notes=(
            f"Per-camera random-order file open/seek ({camera_count} files/step, "
            f"GOP={GOP_KEYFRAME_INTERVAL} keyframe rewind) + host CPU decode."
        ),
    )
    naive_fps = float(naive_entry["throughputFps"])

    cpu_entry = _build_entry(
        strategy_id="sharded-cpu",
        label="Contiguous Binary Shards + CPU Decode",
        elapsed_sec=cpu_sec,
        latencies_ms=cpu_lats,
        naive_fps=naive_fps,
        overlapped=False,
        notes=(
            f"Single sequential shard_tNNNN.bin read ({camera_count} aligned views) + "
            "memoryview slice + CRC32 + synchronous host CPU decode."
        ),
    )

    nvdec_entry = _build_entry(
        strategy_id="sharded-nvdec",
        label="Contiguous Shards + Prefetch Ring + NVDEC DMA",
        elapsed_sec=nvdec_sec,
        latencies_ms=nvdec_lats,
        naive_fps=naive_fps,
        overlapped=True,
        notes=(
            f"Sequential binary shards + {worker_count}-worker ThreadPoolExecutor "
            f"prefetch ring (depth={prefetch_depth}) + zero-copy pinned DMA handoff "
            "(NVDEC eliminates CPU decode stall)."
        ),
    )

    return {
        "measuredOn": detect_hardware_label(),
        "cameraCount": camera_count,
        "frameResolution": f"3840x2160 ({frame_kb} KB H.265 tile)",
        "framesPerCamera": frames_per_camera,
        "totalFrames": total_frames,
        "entries": [naive_entry, cpu_entry, nvdec_entry],
    }


def format_report_table(report: Dict[str, object]) -> str:
    """Format benchmark results into a crisp CLI summary table."""
    entries = report["entries"]
    assert isinstance(entries, list)
    lines = [
        "",
        "ArenaPipe Multi-View Video DataLoader Benchmark",
        "=" * 94,
        f"Measured On : {report['measuredOn']}",
        f"Dataset     : {report['cameraCount']} cameras x {report['framesPerCamera']} frames "
        f"= {report['totalFrames']} camera-frames ({report['frameResolution']})",
        f"Sync Policy : PTP drift <= {int(PTP_MAX_DRIFT_US)} us | Reproj <= {MAX_REPROJ_ERROR_PX} px | "
        "Shape-invariant quarantine masking",
        "-" * 94,
        f"{'Strategy':<20} {'Cam-FPS':>10} {'p50 ms':>9} {'p95 ms':>9} "
        f"{'I/O MB/s':>10} {'Est GPU SM':>11} {'Speedup':>9}",
        "-" * 94,
    ]
    for e in entries:
        lines.append(
            f"{str(e['strategyId']):<20} "
            f"{float(e['throughputFps']):>10.1f} "
            f"{float(e['p50BatchMs']):>9.2f} "
            f"{float(e['p95BatchMs']):>9.2f} "
            f"{float(e['ioMbPerSec']):>10.1f} "
            f"{float(e['estimatedGpuSmUtilPct']):>10.1f}% "
            f"{float(e['speedupVsNaive']):>8.2f}x"
        )
    lines.append("=" * 94)
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ArenaPipe 36-camera synchronized multi-view DataLoader benchmark."
    )
    parser.add_argument("--cameras", type=int, default=36, help="Number of synchronized arena cameras (default: 36)")
    parser.add_argument("--frames", type=int, default=32, help="Frames per camera (default: 32)")
    parser.add_argument("--frame-kb", type=int, default=64, help="Compressed tile size per camera frame in KB (default: 64)")
    parser.add_argument("--workers", type=int, default=None, help="Prefetch worker threads for sharded-nvdec")
    parser.add_argument("--prefetch-depth", type=int, default=4, help="Prefetch ring buffer depth (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional output path to write DataLoaderBenchmarkReport JSON",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(
        camera_count=args.cameras,
        frames_per_camera=args.frames,
        frame_kb=args.frame_kb,
        workers=args.workers,
        prefetch_depth=args.prefetch_depth,
        seed=args.seed,
    )
    print(format_report_table(report))

    if args.out_json:
        out_path = os.path.abspath(args.out_json)
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print(f"Wrote benchmark JSON report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
