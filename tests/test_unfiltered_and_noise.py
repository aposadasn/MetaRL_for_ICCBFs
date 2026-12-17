"""Policies without the filter (reviewer Q2), and the thrust noise of Eq. 27."""
import numpy as np
import pytest


def refuse(*_, **__):
    raise AssertionError("the filter was used")


@pytest.mark.parametrize("adversarial", [False, True])
def test_docking_without_filter(adversarial, monkeypatch):
    from metarl_iccbf.docking.env import RLCBFcontrol
    env = RLCBFcontrol(dt=0.5, use_filter=False, adversarial=adversarial)
    assert env.action_space.shape == (2,)
    env.reset(seed=1)
    monkeypatch.setattr(env.dockingCase, "qp_optimizationICCBF", refuse)
    monkeypatch.setattr(env, "getmargin_docking", refuse)
    env.use_noise = False
    obs, reward, *_ = env.step(np.array([0.3, -0.4]))
    np.testing.assert_allclose(env.control, np.array([0.3, -0.4]) * env.umax)
    assert obs.shape == (5,) and np.isfinite(reward)
    env.step(np.array([5.0, 5.0]))  # the limit is on the thrust's size, not on each axis
    np.testing.assert_allclose(env.control, np.full(2, env.umax / np.sqrt(2)))


def test_docking_without_filter_can_become_unsafe():
    from metarl_iccbf.docking.env import RLCBFcontrol
    env = RLCBFcontrol(dt=0.5, use_filter=False)
    env.reset(seed=1)
    for _ in range(100):
        _, reward, done, _, _ = env.step(np.array([0.0, 1.0]))
        if done:
            break
    assert not env.safe_so_far and reward == -10.0


def test_inspection_without_filter(monkeypatch):
    from metarl_iccbf.inspection.env import InspectionEnv
    env = InspectionEnv(enable_param_randomisation=True, use_filter=False)
    assert env.action_space.shape == (3,)
    monkeypatch.setattr(env, "getControl", refuse)
    env.reset(seed=1)
    _, reward, _, _, info = env.step(np.array([0.5, -2.0, 0.1]))
    np.testing.assert_allclose(info["u_safe"], np.array([0.5, -1.0, 0.1]) * env.U_MAX)
    assert np.isfinite(reward)
    with pytest.raises(ValueError, match="no filter gains"):
        InspectionEnv(enableCBFtunning=True, use_filter=False)


@pytest.mark.parametrize("size", [0.05, 0.6])
def test_thrust_noise_is_relative(size):
    from metarl_iccbf.inspection.env import InspectionEnv
    env = InspectionEnv(enableNoise=True)
    rng = np.random.default_rng(0)
    u = size * np.array([2.0, -1.0, 2.0]) / 3
    noisy = np.array([env._apply_execution_noise(u, rng) for _ in range(20000)])
    ratio = np.linalg.norm(noisy, axis=1) / size
    assert ratio.mean() == pytest.approx(1.0, abs=0.002)
    assert ratio.std() == pytest.approx(0.05, rel=0.03)
    angle = np.degrees(np.arccos(np.clip(noisy @ u / np.linalg.norm(noisy, axis=1) / size, -1, 1)))
    assert 0.05 < angle.mean() < 0.2  # 0.1 degrees in each direction
