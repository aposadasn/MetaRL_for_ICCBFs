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


def crash(penalty):
    """Thrust straight at the chief until a limit is broken. Returns the last reward and the steps taken."""
    from metarl_iccbf.inspection.env import InspectionEnv
    kwargs = {} if penalty is None else {"violation_penalty": penalty}
    env = InspectionEnv(enable_param_randomisation=True, use_filter=False, **kwargs)
    env.reset(seed=1)
    for step in range(1, env.MAX_STEPS + 1):
        u = -env.state[:3] / np.linalg.norm(env.state[:3])
        _, reward, terminated, truncated, info = env.step(u)
        if terminated or truncated:
            return reward, step, info
    raise AssertionError("never ended")


def test_inspection_violation_penalty():
    default, steps, _ = crash(None)
    assert steps < 1224  # it broke a limit; the 200 case below fails if that wasn't what ended it
    for penalty in (1.0, 200.0):
        reward, same_steps, _ = crash(penalty)
        assert same_steps == steps  # the penalty only changes the reward
        assert reward == pytest.approx(default - (penalty - 1.0))


def test_docking_progress_shaping():
    """Same motion; each step's reward changes by k * (gamma * phi' - phi), phi = -V / V(start)."""
    from metarl_iccbf.docking.env import RLCBFcontrol
    k, gamma = 10.0, 0.995
    plain = RLCBFcontrol(dt=0.5, use_filter=False)
    shaped = RLCBFcontrol(dt=0.5, use_filter=False, progress_shaping=k, shaping_gamma=gamma)
    from metarl_iccbf.recurrent_cleanrl.seeding import Seeded
    for env in (plain, shaped):
        Seeded(env).reset(seed=3)
        env.use_noise = False
    np.testing.assert_allclose(shaped.x0, plain.x0)
    v0 = plain.dockingCase.calculate_V_and_dV(plain.x0)[0]
    phi = -1.0
    for _ in range(20):
        a = np.array([-0.5, 0.1])
        _, r_plain, done, _, _ = plain.step(a)
        _, r_shaped, done2, _, _ = shaped.step(a)
        np.testing.assert_allclose(shaped.x0, plain.x0)
        assert done == done2
        new = -plain.dockingCase.calculate_V_and_dV(plain.x0)[0] / v0
        if r_plain != -10.0:  # a crash keeps its -10
            assert r_shaped == pytest.approx(r_plain + k * (gamma * new - phi))
        phi = new
        if done:
            break
