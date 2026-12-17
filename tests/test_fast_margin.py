"""fast_margin=True must give the same margins as daceypy (fast_margin.py)."""
import copy

import numpy as np
import pytest

from metarl_iccbf.docking.training.train import _make_env as docking_env
from metarl_iccbf.fast_margin import FastDockingICCBF, FastInspectionMargin
from metarl_iccbf.inspection.training.train import _make_env as inspection_env

STEPS = 15


def make(task, fast=False):
    if task == "docking":
        return docking_env(0, 0.5, False, 123, True, 4, 2, fast_margin=fast)()
    return inspection_env(0, 123, 10.0, True, True, True, 10.0, fast_margin=fast)()


def actions(env, n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32) for _ in range(n)]


def close(a, b):
    a, b = float(a), float(b)
    return abs(a - b) <= 1e-9 * max(1.0, abs(a))


def test_docking_margin_matches_daceypy():
    env = make("docking")
    env.reset(seed=3)
    sim = env.unwrapped
    calls = []

    def both(x0, a1, a2, hslack, tstep):
        want = sim.iccbf.getmargin(x0, a1, a2, hslack, tstep)
        fast = copy.copy(sim.iccbf)
        fast.__class__ = FastDockingICCBF
        have = fast.getmargin(x0, a1, a2, hslack, tstep)
        calls.append((want, have))
        return want

    sim.getmargin_docking = both
    for a in actions(env, STEPS):
        if env.step(a)[2]:
            break
    assert calls
    for (nu, vals), (nu2, vals2) in calls:
        assert close(nu, nu2)
        assert len(vals) == len(vals2) and all(close(v, w) for v, w in zip(vals, vals2))


def test_inspection_margins_match_daceypy():
    env = make("inspection")
    env.reset(seed=3)
    sim = env.unwrapped
    slow = sim.iccbf_da
    fast = copy.copy(slow)
    fast.__class__ = FastInspectionMargin
    calls = []

    class Both:
        def __getattr__(self, name):
            if not name.startswith("getmargin_"):
                return getattr(slow, name)

            def call(*args, **kwargs):
                want = getattr(slow, name)(*args, **kwargs)
                calls.append((name, want[0], getattr(fast, name)(*args, **kwargs)[0]))
                return want
            return call

    sim.iccbf_da = Both()
    for a in actions(env, STEPS):
        if env.step(a)[2]:
            break
    assert {c[0] for c in calls} == {"getmargin_koz", "getmargin_kiz", "getmargin_sun"}
    for name, nu, nu2 in calls:
        assert close(nu, nu2), name
    with pytest.raises(ValueError):  # the compiled margin is order 4 only
        fast.getmargin_koz(np.zeros(6), 1.0, 1.0, 0.0, 10.0, np.ones(6), da_order=3)


@pytest.mark.parametrize("task", ["docking", pytest.param("inspection", marks=pytest.mark.slow)])
def test_switch_gives_the_same_episode(task):
    runs = []
    for fast in (False, True):
        env = make(task, fast)
        obs = [env.reset(seed=4)[0]]
        for a in actions(env, STEPS, seed=1):
            obs.append(env.step(a)[0])
        runs.append(np.array(obs, float))
    assert make(task, True).unwrapped.fast_margin
    np.testing.assert_allclose(runs[0], runs[1], rtol=1e-7, atol=1e-9)
