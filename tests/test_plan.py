"""Properties the plan must have for any mix of footage and settings."""
import numpy as np
import pytest

from arenapipe import Spec, build_rig, draw, near_pairs, plan_sweep, seek_cost
from arenapipe.plan import runs_for
from arenapipe.rig import Camera


def fake_camera(name: str, frames: int, gop: int, offset: int = 0) -> Camera:
    """A camera with no file behind it. Planning only needs the index."""
    i = np.arange(frames)
    start = np.maximum(0, ((i - offset) // gop) * gop + offset) if offset else (i // gop) * gop
    return Camera(name=name, path=None, pts=i, seconds=i / 25, size=np.where(start == i, 5000, 1000),
                  position=i, start=start, start_pts=start)


def random_case(seed: int):
    rng = np.random.default_rng(seed)
    rigs = []
    for r in range(int(rng.integers(1, 4))):
        frames, gop = int(rng.integers(20, 160)), int(rng.integers(1, 80))
        cams = [fake_camera(f"{r}-{c}", frames, gop if rng.random() < 0.7 else int(rng.integers(1, 80)))
                for c in range(int(rng.integers(8, 20)))]
        rigs.append(build_rig(cams, f"rig{r}"))
    spec = Spec(views=int(rng.integers(1, 9)), frames=int(rng.integers(1, 5)), stride=int(rng.integers(1, 4)))
    samples = draw(rigs, spec, int(rng.integers(1, 400)), seed)
    options = dict(seed=seed, pool=int(rng.integers(0, 200)), lanes=int(rng.integers(1, 5)),
                   block=int(rng.integers(1, 30)), lookahead=int(rng.integers(0, 4)))
    return rigs, spec, samples, options


@pytest.mark.parametrize("seed", range(60))
def test_plan_properties(seed):
    rigs, spec, samples, options = random_case(seed)
    plan = plan_sweep(rigs, spec, samples, **options)

    assert sorted(plan.order) == list(range(len(samples))), "every sample comes out exactly once"
    assert (np.diff(plan.ready) >= 0).all(), "steps are waited for in order"

    slots = sorted(slot for step in plan.steps for task in step for wanted in task.wanted.values() for slot in wanted)
    every = sorted((i, v, t) for i in range(len(samples)) for v in range(spec.views) for t in range(spec.frames))
    assert slots == every, "every picture of every sample is read exactly once"

    finished_at = np.zeros(len(samples), int)
    for k, step in enumerate(plan.steps):
        for task in step:
            for wanted in task.wanted.values():
                for i, _, _ in wanted:
                    finished_at[i] = max(finished_at[i], k)
    assert (finished_at[plan.order] <= plan.ready).all(), "nothing comes out before it has been read"

    decoded, read = seek_cost(rigs, spec, samples)
    assert plan.frames_decoded <= decoded, "a sweep never decodes more than seeking does"
    assert plan.bytes_read <= read
    once_per_window = 0
    for r in rigs:
        for lo, hi in r.windows():
            last = min(r.moments - 1, hi - 1 + spec.span - 1)
            for c, cam in enumerate(r.cameras):
                once_per_window += int(cam.position[r.frame[c, last]] - cam.start[r.frame[c, lo]]) + 1
    assert plan.frames_decoded <= once_per_window, "no camera is read twice for the same window"


@pytest.mark.parametrize("seed", range(60, 80))
def test_skipping_keeps_the_order(seed):
    rigs, spec, samples, options = random_case(seed)
    whole = plan_sweep(rigs, spec, samples, **options)
    for skip in {0, 1, len(samples) // 3, len(samples) - 1, len(samples)}:
        rest = plan_sweep(rigs, spec, samples, skip=skip, **options)
        assert list(rest.order) == list(whole.order[skip:])
        assert rest.frames_decoded <= whole.frames_decoded


def test_runs_jump_only_when_a_keyframe_is_nearer():
    cam = fake_camera("c", 100, 25)
    assert [(r.frames, r.decoded) for r in runs_for(cam, [3, 10, 24])] == [((3, 10, 24), 25)]
    assert [(r.frames, r.decoded) for r in runs_for(cam, [3, 60])] == [((3,), 4), ((60,), 11)]
    assert [(r.frames, r.decoded) for r in runs_for(cam, [24, 25])] == [((24,), 25), ((25,), 1)]


def test_seek_cost_matches_counting_by_hand():
    rig = build_rig([fake_camera(str(c), 250, 250) for c in range(34)])
    samples = draw([rig], Spec(views=8), 500, 0)
    decoded, _ = seek_cost([rig], Spec(views=8), samples)
    assert decoded == int(((samples.moment + 1) * 8).sum())


def test_draw_is_uniform_over_moments_and_never_repeats_a_camera():
    rigs = [build_rig([fake_camera(str(c), n, 25) for c in range(10)], str(n)) for n in (100, 300)]
    s = draw(rigs, Spec(views=4), 40_000, 1)
    assert (s.rig == 1).mean() == pytest.approx(0.75, abs=0.01)
    assert np.histogram(s.moment[s.rig == 1], 10, (0, 300))[0].std() < 150
    assert all(len(set(v)) == 4 for v in s.views[:2000])


def test_draw_avoids_cameras_with_no_footage():
    cams = [fake_camera(str(c), 100, 25) for c in range(6)] + [Camera("dead", None, problem="gone")]
    s = draw([build_rig(cams)], Spec(views=5), 3000, 2)
    assert not (s.views == 6).any()


def test_a_bigger_pool_mixes_better():
    rig = build_rig([fake_camera(str(c), 700, 50) for c in range(36)])
    spec = Spec(views=8)
    samples = draw([rig], spec, 3150, 3)
    full = near_pairs([rig], samples, np.random.default_rng(0).permutation(3150))
    share = [near_pairs([rig], samples, plan_sweep([rig], spec, samples, pool=p).order) for p in (0, 64, 512, 3150)]
    assert share == sorted(share, reverse=True)
    assert share[0] > 5 * full
    assert share[-1] == pytest.approx(full, rel=0.1)
