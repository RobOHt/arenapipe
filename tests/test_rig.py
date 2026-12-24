"""The index has to agree with what a decoder really does."""
import av
import numpy as np
import pytest
from conftest import write_camera

from arenapipe import RigError, build_rig, open_rig, read_camera


def test_read_cost_counts_back_to_the_keyframe(make_rig):
    cam = open_rig(make_rig(gop=12)).cameras[0]
    assert cam.frames == 60
    assert list(cam.keyframes) == [0, 12, 24, 36, 48]
    assert list(cam.read_cost[:14]) == [*range(1, 13), 1, 2]


def test_one_keyframe_means_half_the_file_on_average(make_rig):
    cam = open_rig(make_rig(gop=60)).cameras[0]
    assert cam.read_cost.mean() == pytest.approx(30.5)


@pytest.mark.parametrize("codec,options", [("libx264", {}), ("libx265", {}), ("libx265", {"x265-params":
    "keyint=20:min-keyint=20:scenecut=0:bframes=3:open-gop=1:log-level=error"})], ids=["h264", "hevc", "hevc-open-gop"])
def test_cost_with_b_frames_is_what_the_decoder_needs(tmp_path, codec, options):
    """Feed the decoder exactly the packets the index names. The frame has to come out of them."""
    path = write_camera(tmp_path / "0.mp4", 0, 60, gop=20, codec=codec, bframes=3, options=options)
    cam = read_camera(path)
    with av.open(str(path)) as f:
        packets = [p for p in f.demux(f.streams.video[0]) if p.size]
    for frame in (0, 1, 7, 19, 20, 21, 33, 45, 59):
        with av.open(str(path)) as f:
            ctx = f.streams.video[0].codec_context
            ctx.thread_count = 1
            lo, hi = int(cam.start[frame]), int(cam.position[frame])
            out = [x for p in packets[lo : hi + 1] for x in ctx.decode(p)] + list(ctx.decode(None))
        got = {x.pts: x for x in out}
        assert int(cam.pts[frame]) in got, f"frame {frame} didn't come out"
        assert not got[int(cam.pts[frame])].is_corrupt
        assert hi - lo + 1 == cam.read_cost[frame]


def test_windows_follow_the_camera_with_the_fewest_keyframes(tmp_path):
    a = read_camera(write_camera(tmp_path / "a.mp4", 0, 60, gop=10))
    b = read_camera(write_camera(tmp_path / "b.mp4", 1, 60, gop=30))
    assert build_rig([a, b]).windows() == [(0, 30), (30, 60)]


def test_dropped_frames_stay_lined_up_with_the_other_cameras(tmp_path):
    a = read_camera(write_camera(tmp_path / "a.mp4", 0, 40, gop=10))
    b = read_camera(write_camera(tmp_path / "b.mp4", 1, 40, gop=10, skip=(7, 8, 25)))
    rig = build_rig([a, b])
    assert rig.moments == 40
    assert list(np.flatnonzero(rig.frame[1] < 0)) == [7, 8, 25]
    assert rig.frame[1, 9] == 7, "the frame after a gap belongs to moment 9, not 7"
    assert "3 of 40" in rig.problems["b"]


def test_bad_files_are_reported_and_the_rest_still_works(tmp_path):
    write_camera(tmp_path / "0.mp4", 0, 30, gop=10)
    (tmp_path / "1.mp4").write_bytes(b"this is not a video" * 100)
    (tmp_path / "2.mp4").write_bytes(b"")
    rig = open_rig(tmp_path)
    assert set(rig.problems) == {"1", "2"}
    assert rig.moments == 30


def test_cameras_sort_by_number(make_rig):
    assert [c.name for c in open_rig(make_rig(cameras=12, frames=10, gop=10)).cameras] == [str(i) for i in range(12)]


def test_empty_and_unreadable_folders_say_so(tmp_path):
    with pytest.raises(RigError, match="no camera files"):
        open_rig(tmp_path)
    (tmp_path / "0.mp4").write_bytes(b"junk")
    with pytest.raises(RigError, match="none of the 1 camera files"):
        open_rig(tmp_path)
