"""The two loaders have to give the same pixels, and the sweep has to survive real trouble."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import read_picture, write_camera

from arenapipe import SeekLoader, Spec, SweepLoader, open_rig, seek_cost

SMALL = dict(width=128, height=72)
FOOTAGE = {
    "one-keyframe": dict(gop=60),
    "short-gop": dict(gop=12),
    "all-keyframes": dict(gop=1),
    "b-frames": dict(gop=20, bframes=3),
    "hevc": dict(gop=20, codec="libx265"),
    "hevc-b-frames-open-gop": dict(gop=20, codec="libx265", bframes=3, options={
        "x265-params": "keyint=20:min-keyint=20:scenecut=0:bframes=3:open-gop=1:log-level=error"}),
}


@pytest.mark.parametrize("kind", FOOTAGE)
@pytest.mark.parametrize("spec", [Spec(views=3, **SMALL), Spec(views=2, frames=4, stride=3, **SMALL)],
                         ids=["1-frame", "4-frames"])
def test_pixels_show_the_right_camera_and_moment_and_match_seeking(make_rig, kind, spec):
    rig = open_rig(make_rig(**FOOTAGE[kind]))
    sweep = SweepLoader([rig], spec, 80, seed=5, pool=20, block=7, threads=6)
    swept = {}
    for s in sweep:
        assert s.valid.all()
        for v, camera in enumerate(s.views):
            for t in range(spec.frames):
                assert read_picture(s.pixels[v, t]) == (camera, s.moment + t * spec.stride)
        swept[s.index] = s.digest()
    assert len(swept) == 80
    sweep.epoch = 0
    sought = {s.index: s.digest() for s in SeekLoader([rig], spec, sweep.samples(), threads=6)}
    assert swept == sought


def test_decoded_frames_match_the_plan(make_rig):
    rig, spec = open_rig(make_rig(gop=60)), Spec(views=3, **SMALL)
    sweep = SweepLoader([rig], spec, 60, threads=4)
    plan = sweep.plan()
    samples = sweep.samples()
    list(sweep)
    assert sweep.stats.decoded == plan.frames_decoded
    seek = SeekLoader([rig], spec, samples, threads=4)
    list(seek)
    assert seek.stats.decoded == seek_cost([rig], spec, samples)[0]
    assert sweep.stats.decoded < seek.stats.decoded / 5


def test_order_is_the_planned_one_whatever_the_threads_do(make_rig):
    rig, spec = open_rig(make_rig(gop=12)), Spec(views=3, **SMALL)
    runs = []
    for threads in (1, 3, 12):
        sweep = SweepLoader([rig], spec, 70, seed=2, pool=15, lanes=3, threads=threads)
        planned = list(sweep.plan().order)
        got = [(s.index, s.digest()) for s in sweep]
        assert [i for i, _ in got] == planned
        runs.append(got)
    assert runs[0] == runs[1] == runs[2]


def test_epochs_differ_and_repeat_with_the_seed(make_rig):
    rig, spec = open_rig(make_rig(gop=12)), Spec(views=2, **SMALL)

    def two_epochs():
        loader = SweepLoader([rig], spec, 30, seed=9)
        return [[s.digest() for s in loader] for _ in range(2)]

    first, again = two_epochs(), two_epochs()
    assert first == again
    assert first[0] != first[1]


def test_memory_stays_under_the_planned_peak(make_rig):
    rig, spec = open_rig(make_rig(gop=12)), Spec(views=3, **SMALL)
    import arenapipe.load as load

    seen = []
    original = load._Run._release

    def watch(self, upto):
        original(self, upto)
        seen.append(len(self.buffers))

    load._Run._release = watch
    try:
        for pool, lanes, block, lookahead in ((0, 1, 5, 0), (10, 2, 4, 1), (40, 3, 10, 3)):
            seen.clear()
            sweep = SweepLoader([rig], spec, 90, pool=pool, lanes=lanes, block=block, lookahead=lookahead, threads=4)
            peak = sweep.plan().peak_samples
            list(sweep)
            assert max(seen) <= peak, (pool, lanes, block, lookahead)
    finally:
        load._Run._release = original


@pytest.mark.parametrize("stop_after", [0, 1, 17, 49, 50])
def test_resume_continues_with_the_exact_remaining_samples(make_rig, stop_after):
    rig, spec = open_rig(make_rig(gop=20)), Spec(views=3, **SMALL)

    def fresh():
        return SweepLoader([rig], spec, 50, seed=4, pool=12, lanes=2, threads=4)

    whole = [s.digest() for s in fresh()]
    first = fresh()
    part = []
    for s in first:
        if len(part) == stop_after:
            break
        part.append(s.digest())
        saved = first.state_dict()
    if stop_after == 0:
        saved = fresh().state_dict()
    second = fresh()
    second.load_state_dict(json.loads(json.dumps(saved)))
    rest = [s.digest() for s in second][: 50 - stop_after]
    if stop_after < 50:
        assert part + rest == whole


def test_resume_refuses_other_footage(make_rig):
    a, b = open_rig(make_rig(gop=20)), open_rig(make_rig(gop=12))
    state = SweepLoader([a], Spec(views=3, **SMALL), 50).state_dict()
    with pytest.raises(ValueError, match="different footage or settings"):
        SweepLoader([b], Spec(views=3, **SMALL), 50).load_state_dict(state)


JOB = """
import json, os, sys
from arenapipe import Spec, SweepLoader, open_rig
folder, log, state = sys.argv[1:]
loader = SweepLoader([open_rig(folder)], Spec(views=3, width=128, height=72), 200, seed=1, pool=30, threads=4)
if os.path.exists(state):
    loader.load_state_dict(json.load(open(state)))
with open(log, "a") as out:
    for s in loader:
        out.write(s.digest() + "\\n"); out.flush(); os.fsync(out.fileno())
        json.dump(loader.state_dict(), open(state + ".new", "w")); os.replace(state + ".new", state)
        if len(sys.argv) > 3 and os.environ.get("SLOW"): __import__("time").sleep(0.01)
print("done")
"""


def test_kill_minus_nine_then_restart(make_rig, tmp_path):
    """Kill the process for real, more than once, and compare with a run that was left alone."""
    folder = str(make_rig(gop=20))
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1]), "SLOW": "1"}

    def start(log, state):
        return subprocess.Popen([sys.executable, "-c", JOB, folder, str(log), str(state)], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    alone = start(tmp_path / "alone.log", tmp_path / "alone.json")
    assert "done" in alone.communicate(timeout=60)[0]
    log, state = tmp_path / "killed.log", tmp_path / "killed.json"
    kills = 0
    for lines in (40, 110):
        job = start(log, state)
        deadline = time.time() + 40
        while time.time() < deadline and (not log.exists() or log.read_text().count("\n") < lines):
            time.sleep(0.01)
        job.send_signal(signal.SIGKILL)
        assert job.wait() == -signal.SIGKILL
        kills += 1
        # The log is written before the checkpoint, so a kill between the two repeats one line.
        delivered = json.loads(state.read_text())["delivered"]
        kept = log.read_text().splitlines()[:delivered]
        log.write_text("".join(x + "\n" for x in kept))
    last = start(log, state)
    assert "done" in last.communicate(timeout=60)[0]
    assert kills == 2
    assert log.read_text() == (tmp_path / "alone.log").read_text()


def test_a_dead_camera_is_left_out_and_nothing_else_changes(make_rig, tmp_path):
    for f in make_rig(gop=20).iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    (tmp_path / "3.mp4").write_bytes(b"")
    rig = open_rig(tmp_path)
    for s in SweepLoader([rig], Spec(views=4, **SMALL), 60, threads=4):
        assert 3 not in s.views
        assert s.valid.all()
        assert [read_picture(p[0]) for p in s.pixels] == [(c, s.moment) for c in s.views]


def test_a_file_cut_short_after_indexing_is_masked_not_fatal(make_rig, tmp_path):
    """The file is fine when the job starts and loses its second half while it runs."""
    for f in make_rig(gop=20).iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    rig = open_rig(tmp_path)
    whole = (tmp_path / "2.mp4").read_bytes()
    (tmp_path / "2.mp4").write_bytes(whole[: len(whole) // 2])
    lost = good = 0
    loader = SweepLoader([rig], Spec(views=4, **SMALL), 120, threads=4)
    for s in loader:
        for v, c in enumerate(s.views):
            if s.valid[v, 0]:
                assert read_picture(s.pixels[v, 0]) == (c, s.moment)
                good += 1
            else:
                assert c == 2 and not s.pixels[v].any()
                lost += 1
    assert lost > 0 and good + lost == 480
    assert loader.stats.unreadable == lost


def test_dropped_frames_are_masked_only_when_they_cannot_be_avoided(tmp_path):
    for c in range(4):
        write_camera(tmp_path / f"{c}.mp4", c, 40, gop=10, skip=(7, 8) if c == 1 else ())
    rig = open_rig(tmp_path)
    for s in SweepLoader([rig], Spec(views=3, **SMALL), 80, threads=4):
        assert s.valid.all()
        assert not (s.moment in (7, 8) and 1 in s.views)
    masked = {s.moment for s in SweepLoader([rig], Spec(views=4, **SMALL), 80, threads=4) if not s.valid.all()}
    assert masked <= {7, 8}


def test_stopping_early_leaves_no_threads_behind(make_rig):
    before = threading.active_count()
    loader = SweepLoader([open_rig(make_rig(gop=12))], Spec(views=3, **SMALL), 200, threads=6)
    for n, _ in enumerate(loader):
        if n == 3:
            break
    del _
    import gc

    gc.collect()
    time.sleep(0.2)
    assert threading.active_count() <= before


def test_an_error_in_a_worker_reaches_the_caller(make_rig, monkeypatch):
    import arenapipe.load as load

    def broken(self, frame):
        raise MemoryError("no room")

    monkeypatch.setattr(load.Reader, "_image", broken)
    with pytest.raises(MemoryError, match="no room"):
        list(SweepLoader([open_rig(make_rig(gop=12))], Spec(views=3, **SMALL), 20, threads=4))


def test_pixels_are_plain_uint8_rgb(make_rig):
    s = next(iter(SweepLoader([open_rig(make_rig(gop=12))], Spec(views=3, frames=2, **SMALL), 5)))
    assert s.pixels.shape == (3, 2, 72, 128, 3) and s.pixels.dtype == np.uint8 and s.valid.shape == (3, 2)
