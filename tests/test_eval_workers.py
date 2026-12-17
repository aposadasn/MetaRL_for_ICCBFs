"""Side-by-side evaluation (eval_workers > 0) must run the same episodes as one after another."""
import numpy as np
import pytest

from metarl_iccbf.recurrent_cleanrl.eval_workers import EvalWorkers, noise_seeds
from metarl_iccbf.recurrent_cleanrl.seeding import seed_generators


def make(task):
    if task == "cruise_control":
        from metarl_iccbf.cruise_control.training.train import _resolve_env_cls
        return _resolve_env_cls("iccbf")(dt=0.1, deterministic=True)
    from metarl_iccbf.docking.env import RLCBFcontrol
    return RLCBFcontrol(dt=0.5, deterministic=True, tof=50.0, fast_margin=True)


def policy(env):
    """A fixed policy that depends on what it sees, so different starts give different episodes."""
    low, high = env.action_space.low, env.action_space.high
    w = np.random.default_rng(0).normal(size=(env.observation_space.shape[0], low.size))

    def act(obs, state, start):
        a = np.tanh(np.asarray(obs, float) @ w * 1e-2)
        return (low + (a + 1) / 2 * (high - low)).astype(np.float32), state
    return act


def one_by_one(env, seeds, act):
    """The old loop, with each episode given its own noise as the workers do."""
    out = []
    for s in seeds:
        seed_generators(env, s)
        obs, total, n, done = env.reset()[0], 0.0, 0, False
        while not done:
            action, _ = act(obs[None], None, None)
            obs, r, terminated, truncated, _ = env.step(action[0])
            total, n, done = total + np.float32(r), n + 1, terminated or truncated
        out.append((float(total), n))
    env.reset()
    return out


def counters(env):
    return {k: getattr(env.unwrapped, k) for k in ("sigmaCounter", "pointno") if hasattr(env.unwrapped, k)}


@pytest.mark.parametrize("task", ["cruise_control", pytest.param("docking", marks=pytest.mark.slow)])
def test_same_episodes_and_random_numbers(task):
    seeds = noise_seeds(7, 1000, 3)
    np.random.seed(0)
    old_env = make(task)
    old = one_by_one(old_env, seeds, policy(old_env))
    old_state, old_counters = np.random.get_state(), counters(old_env)

    np.random.seed(0)
    env = make(task)
    pool = EvalWorkers(env, 2)  # fewer workers than episodes: one waits for a free worker
    try:
        new = pool.evaluate(env, seeds, policy(env), lambda: None)
    finally:
        pool.close()
    assert new == old
    assert len({n for _, n in old}) > 1 or len({r for r, _ in old}) > 1  # the episodes differ
    state = np.random.get_state()
    assert state[0] == old_state[0] and np.array_equal(state[1], old_state[1]) and state[2:] == old_state[2:]
    assert counters(env) == old_counters


def test_noise_seeds():
    assert noise_seeds(1, 50, 4) == noise_seeds(1, 50, 4)
    assert noise_seeds(1, 50, 4) != noise_seeds(1, 60, 4)
    assert len(set(noise_seeds(1, 50, 4))) == 4
