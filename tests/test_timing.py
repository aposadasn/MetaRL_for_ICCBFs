"""Reviewer Q14: the parts of a guidance step are timed completely and only once."""
from types import SimpleNamespace

import numpy as np
import pytest
from test_evaluation import evaluator

from metarl_iccbf.paper import timing


@pytest.mark.parametrize("family, name", [("cc", "cc_mamba2_ppo"), ("docking", "docking_mamba2_ppo"),
                                          ("inspection", "inspection_mamba2_noise"), ("docking", "docking_mamba2_unfiltered")])
def test_every_part_is_timed(family, name, paper, monkeypatch, tmp_path):
    case, clock = paper[name], timing.Clock()
    w = evaluator(family, case, 5, monkeypatch)
    timing.attach(clock, case, w.module._MODEL, monkeypatch.setattr)
    w.run([3], tmp_path / "a.npz")
    ms = timing.table(clock.steps, case)
    assert ms.shape == (5, 5)
    used = [True, case.filter, case.filter, case.filter, True]
    assert ((ms > 0).all(axis=0) == used).all()
    np.testing.assert_allclose(ms[:, :4].sum(axis=1), ms[:, 4])
    with np.load(tmp_path / "a.npz") as d:  # the filter is part of the environment's step
        assert (ms[:, 1:4].sum(axis=1) <= d["comptimes"][0] * 1000).all()


def test_summary():
    ms = np.tile([1.0, 2.0, 3.0, 4.0, 10.0], (100, 1))
    ms[0, 4] = 1000.0
    r = timing.describe(SimpleNamespace(task=SimpleNamespace(dt=0.1)), ms)
    assert r["total"]["median"] == 10 and r["total_over_period"] == pytest.approx(0.1) and r["total"]["max"] == 1000
    assert r["steps"] == 100
