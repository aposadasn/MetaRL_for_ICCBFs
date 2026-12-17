"""Reviewer Q6: switching the inter-sample margin off, and watching the barriers between updates."""
import numpy as np
import pytest
from scipy import integrate
from scipy.io import savemat
from test_evaluation import evaluator

from metarl_iccbf.intersample import FRACTIONS, left_box
from metarl_iccbf.paper.evaluate import _lock_file, result_folder
from metarl_iccbf.paper.margin import compare, describe, per_episode, text

CASES = [("cc", "cc_mamba2_ppo", 1), ("docking", "docking_mamba2_ppo", 1), ("inspection", "inspection_mamba2_noise", 3),
         ("inspection", "inspection_adv_mamba2_noise", 3)]


@pytest.mark.parametrize("family, name, barriers", CASES)
def test_recording_does_not_change_the_episodes(family, name, barriers, paper, monkeypatch, tmp_path):
    results = []
    for record in (False, True):
        w = evaluator(family, paper[name], 5, monkeypatch, record_intersample=record)
        w.run([3, 7], tmp_path / f"{record}.npz")
        with np.load(tmp_path / f"{record}.npz") as d:
            results.append({k: d[k] for k in d.files if k != "comptimes"})
    plain, recorded = results
    assert set(recorded) - set(plain) == {"h_between", "margins", "left_box"}
    for key in plain:
        np.testing.assert_array_equal(plain[key], recorded[key], err_msg=key)
    assert recorded["h_between"].shape == recorded["margins"].shape == (2, 5, barriers)
    if family != "inspection":  # the end of a period counts, so nothing unsafe at an update can be missed
        assert (recorded["h_between"][:, :, 0] <= recorded["hs"].reshape(2, 5) + 1e-9).all()
    for episode, steps in enumerate(recorded["steps_taken"]):
        assert np.isfinite(recorded["h_between"][episode, :steps]).all()
        assert (recorded["margins"][episode, :steps] > 0).all()


@pytest.mark.parametrize("family, name, barriers", CASES)
def test_without_the_margin_the_filter_gets_zero_and_nothing_else_changes(family, name, barriers, paper, monkeypatch, tmp_path):
    calls = []
    for use_margin in (True, False):
        w = evaluator(family, paper[name], 1, monkeypatch, use_margin=use_margin, record_intersample=True)
        w.env.reset(seed=1)
        owner = w.env if family != "docking" else __import__("metarl_iccbf.docking.goal_and_qp", fromlist=["x"]).DockingCase
        real, seen = owner.qp_optimizationICCBF, []

        def spy(*args, _real=real, _seen=seen, **kwargs):
            _seen.append([np.array(a, dtype=float).ravel() for a in (*args, *kwargs.values()) if not hasattr(a, "originalh")])
            return _real(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(owner, "qp_optimizationICCBF", spy)
            w.run([3], tmp_path / "a.npz")
        calls.append(seen[0])
    on, off = calls
    assert len(on) == len(off)
    for a, b in zip(on[:-barriers], off[:-barriers]):
        np.testing.assert_array_equal(a, b)
    assert all(float(x[0]) > 0 for x in on[-barriers:])
    assert all(float(x[0]) == 0 for x in off[-barriers:])


def test_values_between_updates_are_the_real_motion(paper, monkeypatch, tmp_path):
    w = evaluator("cc", paper["cc_mamba2_ppo"], 1, monkeypatch, record_intersample=True)
    w.run([3], tmp_path / "a.npz")
    start = w.bank["ics"][3]
    again = integrate.solve_ivp(lambda t, y: w.env.ccDynamicsV2(t, y, uOpt=w.env.u), (0, 0.1), start, method="DOP853",
                                t_eval=0.1 * np.append(FRACTIONS, 1), rtol=1e-12, atol=1e-12).y
    assert w.env.between.h[0] == pytest.approx(np.min(again[0] - 1.8 * again[1]), abs=1e-6)

    w = evaluator("docking", paper["docking_mamba2_ppo"], 1, monkeypatch, record_intersample=True)
    w.run([3], tmp_path / "b.npz")
    again = integrate.solve_ivp(lambda t, y: w.env.dynamics.ccDynamicsV2(t, y, uOpt=w.env.control), (0, 0.5), w.bank["x0s"][3],
                                method="DOP853", t_eval=0.5 * np.append(FRACTIONS, 1), rtol=1e-12, atol=1e-12).y
    assert w.env.between.h[0] == pytest.approx(min(w.env.dockingCase.originalh(x) for x in again.T), abs=1e-3)


def test_inspection_barriers_agree_with_the_ones_that_end_an_episode(paper, monkeypatch):
    w = evaluator("inspection", paper["inspection_mamba2_noise"], 1, monkeypatch)
    w.env.reset(seed=1)
    for i in range(20):
        w.module._set_episode(w.env, w.bank, i)
        _, _, _, _, info = w.env.step(np.zeros(12))
        koz, kiz, sun = w.env.barriers(w.env.state)
        assert koz == pytest.approx(info["r_norm"] - w.env.R_C - w.env.R_D)
        assert kiz == pytest.approx(w.env.R_MAX - info["r_norm"])
        angle = np.deg2rad(sun) + w.env.alpha_fov / 2
        assert np.cos(w.env.alpha_fov / 2) - np.cos(angle) == pytest.approx(info["h_sun"], abs=1e-9)


def test_left_box():
    path = np.array([[0.0, 1.0], [5.0, 5.5]])
    assert not left_box([0, 5], path, [1.0, 1.0])
    assert left_box([0, 5], path, [1.0, 0.4])


def recorded(tmp_path, name, h, sampled, control, left=None):
    """A cruise control evaluation of 2 steps, small enough to check by hand."""
    n = len(h)
    savemat(tmp_path / name, dict(h_between=np.array(h, float)[:, :, None], left_box=np.zeros((n, 2)) if left is None else left,
                                  steps_taken=[2] * n, states=np.ones((n, 2, 2)), hs=np.array(sampled, float)[:, :, None],
                                  uOpts=np.array(control, float)[:, :, None]))
    return tmp_path / name


def test_comparison_by_hand(paper, tmp_path):
    case, bank = paper["cc_mamba2_ppo"], {"meta_params": np.zeros((4, 4))}
    # The end of each period counts as `between`. Without the margin: 0 is fine, 1 dips between updates only, 2 is also negative at an update, 3 is fine.
    off = per_episode(case, recorded(tmp_path, "off.mat", [[5, 5], [1, -0.5], [-2, 1], [5, 5]], [[5, 5], [1, 1], [-1, 1], [5, 5]],
                                     [[1, 1], [1, 1], [1, 1], [1, 1]]), bank)
    on = per_episode(case, recorded(tmp_path, "on.mat", [[6, 6], [1, 1], [-1, 1], [5, 5]], [[6, 6], [1, 1], [1, 1], [5, 5]],
                                    [[2, 1], [2, 2], [1, 1], [1, 2]], left=[[1, 0], [0, 0], [0, 0], [0, 0]]), bank)
    a, b, c = describe(case, on), describe(case, off), compare(case, on, off)
    assert (a["violated_pct"], a["only_between_pct"], a["min_h"]["distance"]["value"]) == (25, 25, -1)
    assert (b["violated_pct"], b["only_between_pct"], b["min_h"]["distance"]["value"]) == (50, 25, -2)
    assert a["periods_outside_the_box_pct"] == 12.5
    assert (c["only_without_margin"], c["only_with_margin"], c["in_both"], c["never_violated"]) == (1, 0, 1, 2)
    assert c["extra_fuel"]["mean"] == pytest.approx(0.1) and c["extra_fuel"]["percent"] == pytest.approx(50)
    assert "violated only without the margin: 1" in text(case, dict(on=a, off=b, same_episodes=c))


def test_docking_barrier_has_the_papers_scale(paper, tmp_path):
    savemat(tmp_path / "d.mat", dict(h_between=np.array([[[-50.0]]]), left_box=[[0]], steps_taken=[1], states=np.ones((1, 1, 5)),
                                     hs=[[1.0]], uOptmag=[[0.1]], m_vec=[1000.0], docked=[0]))
    assert per_episode(paper["docking_mamba2_ppo"], tmp_path / "d.mat", {})["between"][0, 0] == -0.5


def test_margin_results_are_kept_apart(paper):
    case = paper["cc_mamba2_ppo"]
    folders = [result_folder(case), result_folder(case, True), result_folder(case, False)]
    assert folders[0] == case.result_dir and len(set(folders)) == 3
    assert len({_lock_file(case, m) for m in (None, True, False)}) == 3
