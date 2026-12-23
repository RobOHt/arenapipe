#!/usr/bin/env python3
"""Unit and end-to-end tests for ArenaPipe multi-view DataLoader benchmark.

Uses Python 3.9+ standard library ``unittest`` exclusively.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import zlib

import dataloader_bench as bench


def _make_views(
    camera_count: int = 36,
    frame_index: int = 7,
    payload_size: int = 1024,
    ptp_overrides: dict | None = None,
    reproj_overrides: dict | None = None,
) -> list:
    base_ts = frame_index * bench.FRAME_INTERVAL_US
    ptp_overrides = ptp_overrides or {}
    reproj_overrides = reproj_overrides or {}
    views = []
    for cam_id in range(camera_count):
        ptp_off = float(ptp_overrides.get(cam_id, (cam_id % 7) * 15.0 - 45.0))
        reproj = float(reproj_overrides.get(cam_id, 0.72))
        raw = bytes(((cam_id * 37 + frame_index * 13 + (i >> 3)) & 0xFF) for i in range(payload_size))
        comp = zlib.compress(raw[: max(32, payload_size // 4)], level=1)
        payload = comp + raw[len(comp) : payload_size]
        assert len(payload) == payload_size
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        views.append(
            bench.CameraFrameView(
                camera_id=cam_id,
                frame_index=frame_index,
                zone=bench.zone_for_camera(cam_id, camera_count),
                ptp_timestamp_us=base_ts + int(round(ptp_off)),
                ptp_offset_us=ptp_off,
                reproj_error_px=reproj,
                compressed_len=len(comp),
                crc32=crc,
                payload=memoryview(payload),
            )
        )
    return views


class TestMultiViewShardRoundtrip(unittest.TestCase):
    """Verify binary shard packing and exact byte-for-byte roundtrip unpacking."""

    def test_pack_and_unpack_36_cameras_byte_for_byte(self) -> None:
        original_views = _make_views(camera_count=36, frame_index=12, payload_size=2048)
        # Deliberately pass unsorted views to verify canonical camera-index ordering
        shuffled_views = list(reversed(original_views))
        packed = bench.pack_multiview_shard(frame_index=12, views=shuffled_views)

        expected_size = (
            bench.SHARD_HEADER_SIZE
            + 36 * bench.SHARD_ENTRY_SIZE
            + 36 * 2048
        )
        self.assertEqual(len(packed), expected_size)

        unpacked = bench.unpack_multiview_shard(packed, verify_crc=True)
        self.assertEqual(unpacked.frame_index, 12)
        self.assertEqual(unpacked.camera_count, 36)
        self.assertEqual(len(unpacked.views), 36)

        for cam_id, (orig, dec) in enumerate(zip(original_views, unpacked.views)):
            self.assertEqual(dec.camera_id, cam_id)
            self.assertEqual(dec.frame_index, orig.frame_index)
            self.assertEqual(dec.zone, orig.zone)
            self.assertEqual(dec.ptp_timestamp_us, orig.ptp_timestamp_us)
            self.assertAlmostEqual(dec.ptp_offset_us, orig.ptp_offset_us, places=4)
            self.assertAlmostEqual(dec.reproj_error_px, orig.reproj_error_px, places=4)
            self.assertEqual(dec.compressed_len, orig.compressed_len)
            self.assertEqual(dec.crc32, orig.crc32)
            self.assertEqual(bytes(dec.payload), bytes(orig.payload))

    def test_unpack_detects_corrupted_payload_crc(self) -> None:
        views = _make_views(camera_count=6, frame_index=3, payload_size=512)
        packed = bytearray(bench.pack_multiview_shard(frame_index=3, views=views))
        # Flip one bit in the final payload byte
        packed[-1] ^= 0x01
        with self.assertRaises(ValueError):
            bench.unpack_multiview_shard(packed, verify_crc=True)

    def test_unpack_detects_invalid_magic(self) -> None:
        views = _make_views(camera_count=4, frame_index=1, payload_size=256)
        packed = bytearray(bench.pack_multiview_shard(frame_index=1, views=views))
        packed[0:4] = b"NOPE"
        with self.assertRaises(ValueError):
            bench.unpack_multiview_shard(packed, verify_crc=True)

    def test_single_frame_file_roundtrip_and_crc_check(self) -> None:
        views = _make_views(camera_count=4, frame_index=8, payload_size=512)
        blob = bench.pack_single_frame_file(views[2])
        decoded = bench.unpack_single_frame_file(blob, total_cameras=4)
        self.assertEqual(decoded.camera_id, 2)
        self.assertEqual(decoded.frame_index, 8)
        self.assertEqual(bytes(decoded.payload), bytes(views[2].payload))

        corrupted = bytearray(blob)
        corrupted[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            bench.unpack_single_frame_file(bytes(corrupted), total_cameras=4)


class TestMultiViewSyncValidator(unittest.TestCase):
    """Verify PTP clock alignment validation (<= 400 us passes, > 400 us flagged)."""

    def test_synchronized_36_cameras_pass_including_exact_boundary(self) -> None:
        # Camera 10 sits right at +400.0 us boundary, camera 11 at -400.0 us;
        # all others are near 0 us so median is ~0 us.
        views = _make_views(
            camera_count=36,
            frame_index=5,
            ptp_overrides={10: 400.0, 11: -400.0},
        )
        # Ensure all other cameras are at 0 us so median is exact base_ts
        base_ts = 5 * bench.FRAME_INTERVAL_US
        for v in views:
            if v.camera_id not in (10, 11):
                v.ptp_offset_us = 0.0
                v.ptp_timestamp_us = base_ts

        validator = bench.MultiViewSyncValidator(max_drift_us=400.0)
        res = validator.validate_frame(views)

        self.assertTrue(res.is_synchronized)
        self.assertEqual(res.drifted_camera_ids, [])
        self.assertEqual(len(res.valid_camera_ids), 36)
        self.assertLessEqual(res.max_skew_us, 400.0)

    def test_drifted_cameras_flagged_accurately(self) -> None:
        views = _make_views(
            camera_count=36,
            frame_index=9,
            ptp_overrides={3: 485.0, 19: -920.0, 27: 401.0},
        )
        base_ts = 9 * bench.FRAME_INTERVAL_US
        for v in views:
            if v.camera_id not in (3, 19, 27):
                v.ptp_offset_us = 12.0
                v.ptp_timestamp_us = base_ts + 12

        validator = bench.MultiViewSyncValidator(max_drift_us=400.0)
        res = validator.validate_frame(views)

        self.assertFalse(res.is_synchronized)
        self.assertEqual(res.drifted_camera_ids, [3, 19, 27])
        self.assertEqual(len(res.valid_camera_ids), 33)
        self.assertGreater(res.max_skew_us, 900.0)


class TestCameraQuarantineFilter(unittest.TestCase):
    """Verify failed baseline / drifted / miscalibrated cameras are excluded cleanly."""

    def test_quarantine_excludes_baseline_and_preserves_batch_tensor_shape(self) -> None:
        slot_bytes = 1024
        # Drop 3 baseline-north cameras manually, inject 1 PTP drift (cam 14) and
        # 1 high calibration reprojection error (cam 22).
        views = _make_views(
            camera_count=36,
            frame_index=4,
            payload_size=slot_bytes,
            ptp_overrides={14: 650.0},
            reproj_overrides={22: 2.35},
        )
        validator = bench.MultiViewSyncValidator(max_drift_us=400.0)
        sync_res = validator.validate_frame(views)

        qfilter = bench.CameraQuarantineFilter(
            total_cameras=36,
            slot_bytes=slot_bytes,
            quarantined_camera_ids=[0, 1, 2],
            max_ptp_drift_us=400.0,
            max_reproj_error_px=1.8,
        )
        batch = qfilter.filter_views(views, sync_result=sync_res)

        expected_dropped = [0, 1, 2, 14, 22]
        self.assertEqual(batch.total_cameras, 36)
        self.assertEqual(batch.dropped_camera_ids, expected_dropped)
        self.assertEqual(len(batch.active_camera_ids), 31)
        # Invariant batch dimensions for PyTorch DDP/FSDP static shapes
        self.assertEqual(len(batch.valid_mask), 36)
        self.assertEqual(len(batch.slot_buffers), 36)

        zero_payload = bytes(slot_bytes)
        for cam_id in range(36):
            self.assertEqual(len(batch.slot_buffers[cam_id]), slot_bytes)
            if cam_id in expected_dropped:
                self.assertFalse(batch.valid_mask[cam_id])
                self.assertEqual(bytes(batch.slot_buffers[cam_id]), zero_payload)
            else:
                self.assertTrue(batch.valid_mask[cam_id])
                self.assertEqual(bytes(batch.slot_buffers[cam_id]), bytes(views[cam_id].payload))


class TestEndToEndBenchmark(unittest.TestCase):
    """End-to-end benchmark execution, performance ordering, and schema verification."""

    def test_small_e2e_benchmark_ordering_and_schema(self) -> None:
        with tempfile.TemporaryDirectory(prefix="arenapipe_test_out_") as out_dir:
            out_json = os.path.join(out_dir, "bench.json")
            rc = bench.main(
                [
                    "--cameras",
                    "36",
                    "--frames",
                    "8",
                    "--frame-kb",
                    "32",
                    "--workers",
                    "4",
                    "--out-json",
                    out_json,
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out_json))

            with open(out_json, "r", encoding="utf-8") as fh:
                report = json.load(fh)

        # Verify exact DataLoaderBenchmarkReport top-level schema
        expected_top_keys = {
            "measuredOn",
            "cameraCount",
            "frameResolution",
            "framesPerCamera",
            "totalFrames",
            "entries",
        }
        self.assertEqual(set(report.keys()), expected_top_keys)
        self.assertIsInstance(report["measuredOn"], str)
        self.assertTrue(len(report["measuredOn"]) > 0)
        self.assertEqual(report["cameraCount"], 36)
        self.assertEqual(report["framesPerCamera"], 8)
        self.assertEqual(report["totalFrames"], 36 * 8)

        entries = report["entries"]
        self.assertEqual(len(entries), 3)
        by_id = {e["strategyId"]: e for e in entries}
        self.assertEqual(
            set(by_id.keys()),
            {"naive-random-mp4", "sharded-cpu", "sharded-nvdec"},
        )

        expected_entry_keys = {
            "strategyId",
            "label",
            "throughputFps",
            "p50BatchMs",
            "p95BatchMs",
            "ioMbPerSec",
            "estimatedGpuSmUtilPct",
            "speedupVsNaive",
            "notes",
        }
        for entry in entries:
            self.assertEqual(set(entry.keys()), expected_entry_keys)
            self.assertGreater(entry["throughputFps"], 0)
            self.assertGreater(entry["p50BatchMs"], 0)
            self.assertGreaterEqual(entry["p95BatchMs"], entry["p50BatchMs"])
            self.assertGreater(entry["ioMbPerSec"], 0)
            self.assertGreater(entry["estimatedGpuSmUtilPct"], 0)
            self.assertLessEqual(entry["estimatedGpuSmUtilPct"], 100.0)

        self.assertEqual(by_id["naive-random-mp4"]["speedupVsNaive"], 1.0)
        self.assertGreater(
            by_id["sharded-cpu"]["throughputFps"],
            by_id["naive-random-mp4"]["throughputFps"],
        )
        self.assertGreater(
            by_id["sharded-nvdec"]["throughputFps"],
            by_id["naive-random-mp4"]["throughputFps"],
        )
        self.assertGreater(
            by_id["sharded-nvdec"]["throughputFps"],
            by_id["sharded-cpu"]["throughputFps"],
        )
        self.assertGreater(by_id["sharded-nvdec"]["speedupVsNaive"], 1.5)

    def test_temp_shard_files_cleaned_up_automatically(self) -> None:
        tmp_root = tempfile.gettempdir()
        before = {d for d in os.listdir(tmp_root) if d.startswith("arenapipe_bench_")}
        _ = bench.run_benchmark(camera_count=6, frames_per_camera=4, frame_kb=16, workers=2)
        after = {d for d in os.listdir(tmp_root) if d.startswith("arenapipe_bench_")}
        self.assertEqual(after - before, set())


if __name__ == "__main__":
    unittest.main()
