"""The evaluators: each episode really is the bank's episode, starts with empty memory, and is repeatable."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from metarl_iccbf.paper.evaluate import load_bank
from metarl_iccbf.parallel_eval import check_env, run_chunks


class FakeModel:
    """A fixed gentle action. Remembers when it was told that an episode starts."""

    def __init__(self, size):
        self.size, self.starts = size, []

    def predict(self, obs, episode_start=None, **_):
        self.starts.append(None if episode_start is None else bool(np.all(episode_start)))
        return np.full(self.size, 0.1), None


def evaluator(family, case, steps, monkeypatch, legacy=False, **options):
    """An evaluator module set up as one of its worker processes would be, with a fake model."""
    if family == "cc":
        from metarl_iccbf.cruise_control.env import RLCBFcontrol
        from metarl_iccbf.cruise_control.evaluation import eval_parallel as e
        env, size = RLCBFcontrol(dt=0.1, deterministic=True, **options), 4
    elif family == "docking":
        from metarl_iccbf.docking.env import RLCBFcontrol
        from metarl_iccbf.docking.evaluation import eval_parallel as e
        env = RLCBFcontrol(dt=0.5, deterministic=True, tof=case.task.tof, adversarial=case.task.adversarial, use_filter=case.filter,
                           **options)
        size = case.action_size
    else:
        from metarl_iccbf.inspection.env import InspectionEnv
        from metarl_iccbf.inspection.evaluation import eval_parallel as e
        env = InspectionEnv(enable_param_randomisation=True, enableNoise=case.noise, adversarial=case.task.adversarial,
                            enableCBFtunning=case.filter, use_filter=case.filter, **options)
        size = case.action_size
    cfg = e.EvalConfig(ics_path=str(case.task.bank), model_path="", policy_type="LSTM", dt=case.task.dt,
                       TOF=steps * case.task.dt, legacy=legacy, **options)
    for name, value in dict(_MODEL=FakeModel(size), _ENV=env, _CFG=cfg, _SPEC=None, _PROGRESS_Q=None).items():
        monkeypatch.setattr(e, name, value, raising=False)
    bank = e._load_episode_bank(str(case.task.bank))
    if family != "cc":
        monkeypatch.setattr(e, "_SPEC", bank)
    return SimpleNamespace(module=e, env=env, bank=bank, run=lambda idxs, out: e._evaluate_chunk(
        (np.array(idxs), bank, str(out)) if family == "cc" else (np.array(idxs), str(out))))


CASES = [("cc", "cc_lstm_ppo"), ("docking", "docking_lstm_ppo"), ("docking", "docking_adv_lstm_ppo"),
         ("docking", "docking_adv_lstm_unfiltered"), ("inspection", "inspection_lstm_noise"),
         ("inspection", "inspection_lstm_unfiltered"), ("inspection", "inspection_adv_lstm_noise")]


@pytest.mark.parametrize("family, name", CASES)
def test_episodes_repeat_exactly_in_any_order_and_start_with_empty_memory(family, name, paper, monkeypatch, tmp_path):
    results = []
    for k, idxs in enumerate([[3, 7], [7, 3]]):
        w = evaluator(family, paper[name], 4, monkeypatch)
        w.run(idxs, tmp_path / f"{k}.npz")
        assert w.module._MODEL.starts == [True, False, False, False] * 2
        with np.load(tmp_path / f"{k}.npz") as d:
            results.append({key: d[key] for key in d.files if key not in ("idxs", "comptimes")})
    for key in results[0]:
        np.testing.assert_array_equal(results[0][key], results[1][key][::-1], err_msg=key)
    assert not np.array_equal(results[0]["states"][0], results[0]["states"][1])


def test_old_evaluation_kept_the_lstm_memory(paper, monkeypatch, tmp_path):
    w = evaluator("inspection", paper["inspection_lstm_ppo"], 2, monkeypatch, legacy=True)
    w.run([0, 1], tmp_path / "a.npz")
    assert w.module._MODEL.starts == [None] * 4


@pytest.mark.parametrize("adversarial", [False, True])
def test_docking_uses_the_episode_and_the_scaling_of_training(adversarial, paper, monkeypatch):
    from metarl_iccbf.docking.env import RLCBFcontrol
    case = paper["docking_adv_mamba2_ppo" if adversarial else "docking_mamba2_ppo"]
    w, full = evaluator("docking", case, 2, monkeypatch), load_bank(case, 5000)
    trained_in = RLCBFcontrol(dt=0.5, tof=case.task.tof, adversarial=adversarial)
    trained_in.reset()
    w.env.reset()
    w.module._set_episode(w.env, w.bank, 11)
    for name in ("m", "rho", "om", "umax", "gamma", "r"):
        assert getattr(w.env, name) == full[f"{name}_vec"][11]
    assert w.env.om_true == w.env.om_iccbf == w.env.dynamics.om == full["om_vec"][11]
    np.testing.assert_array_equal(w.env.obshigh, trained_in.obshigh)
    w.module._set_episode(w.env, w.bank, 11, legacy=True)
    assert w.env.obshigh[4] == pytest.approx(1.2 * full["om_vec"][11] * (case.task.tof + 0.5))


def test_cruise_control_uses_the_episode(paper, monkeypatch):
    w = evaluator("cc", paper["cc_mamba2_ppo"], 2, monkeypatch)
    w.env.reset()
    w.module._set_episode(w.env, w.bank, 5, legacy=True)
    assert w.env.m == w.env.base_m
    w.module._set_episode(w.env, w.bank, 5)
    full = load_bank(paper["cc_mamba2_ppo"], 5000)
    np.testing.assert_array_equal([w.env.m, w.env.v0, w.env.vmax, w.env.ulim], full["meta_params"][5])
    np.testing.assert_array_equal(w.env.x0, full["init_states"][5])


def test_inspection_uses_the_episode(paper, monkeypatch):
    case = paper["inspection_mamba2_noise"]
    w, full = evaluator("inspection", case, 2, monkeypatch), load_bank(case, 5000)
    w.env.reset(seed=1)
    w.module._set_episode(w.env, w.bank, 9)
    for name in ("m", "R_D", "R_C", "U_MAX", "R_MAX", "r", "n"):
        assert getattr(w.env, name) == full[f"{name}_vec"][9]
    np.testing.assert_array_equal(w.env.state, full["x0s"][9])


def test_environment_that_differs_from_the_yaml_is_refused():
    env = SimpleNamespace(use_filter=True, sigma=0.05)
    check_env(env, {"use_filter": True, "sigma": 0.05})
    for wrong in ({"use_filter": False}, {"sigma": 0.02}):
        with pytest.raises(ValueError, match="doesn't match paper.yaml"):
            check_env(env, wrong)


def no_setup(progress, cfg):
    pass


def bad_setup(progress, cfg):
    raise ValueError("can't load the model")


def double(x):
    if x == 13:
        raise ValueError("unlucky")
    if x == 99:
        os._exit(1)
    return 2 * x


def test_parallel_runs_stop_on_errors_and_on_workers_that_die():
    assert run_chunks(double, [1, 2, 3], no_setup, None, 2, 3, "t") == [2, 4, 6]
    with pytest.raises(ValueError, match="unlucky"):
        run_chunks(double, [1, 13], no_setup, None, 1, 2, "t")
    for items, setup in (([1, 99], no_setup), ([1], bad_setup)):
        with pytest.raises(Exception, match="terminated abruptly|process pool"):
            run_chunks(double, items, setup, None, 1, 2, "t")
