"""The same seed must give the same training."""
import importlib

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from metarl_iccbf.recurrent_cleanrl.ppo import RecurrentPPO
from metarl_iccbf.recurrent_cleanrl.sac import RecurrentSAC
from metarl_iccbf.recurrent_cleanrl.seeding import seed_run


def maker(task, rank=0):
    """The trainers' own function that creates one simulation."""
    trainer = importlib.import_module(f"metarl_iccbf.{task}.training.train")
    if task == "cruise_control":
        return trainer._make_env(rank, 0.1, False, 123, trainer._resolve_env_cls("iccbf"))
    if task == "docking":
        return trainer._make_env(rank, 0.5, False, 123, True, 4, 2)
    return trainer._make_env(rank, 123, 10.0, True, True, True, 10.0)


def steps(env, seed):
    observations = [env.reset(seed=seed)[0]]
    for _ in range(4):
        observations.append(env.step(np.zeros(env.action_space.shape, np.float32))[0])
    observations.append(env.reset()[0])  # the next episode isn't given a seed
    observations.append(env.step(np.zeros(env.action_space.shape, np.float32))[0])
    return np.array(observations, float)


@pytest.mark.parametrize("task", ["cruise_control", "docking", "inspection"])
def test_simulation_repeats_with_the_same_seed(task):
    first, again, other = steps(maker(task)(), 5), steps(maker(task)(), 5), steps(maker(task)(), 6)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    assert not np.array_equal(first[0], first[-2])  # reset() without a seed goes on to a new episode


class Workers:
    """Remembers the seeds it was given."""
    num_envs = 64

    def __init__(self):
        self.unwrapped = self
        self.action_space = self

    def seed(self, seed):
        self.given = seed


def test_seeds_differ_between_runs_and_after_continuing():
    given = []
    for seed, at in ((0, 0), (1, 0), (123, 0), (123, 5000), (123, 10000)):
        w = Workers()
        seed_run(seed, at, w, None)
        assert 0 <= w.given < 2**32 - w.num_envs
        given.append(w.given)
    assert len(set(given)) == len(given)


def train(algorithm, envs, eval_env, folder, n):
    common = dict(model_type="lstm", hidden_size=8, burn_in=2, learning_rate=1e-3, seed=3, device="cpu", verbose=0)
    if algorithm == "ppo":
        model = RecurrentPPO(envs, net_arch=dict(pi=[8], vf=[8]), n_steps=8, n_epochs=1, batch_size=2, **common)
    else:
        model = RecurrentSAC(VecNormalize(envs, norm_obs=False, norm_reward=True), net_arch=dict(pi=[8], qf=[8]), chunk_len=4,
                             batch_size=2, buffer_size=40, learning_starts=32, train_freq=8, gradient_steps=1, **common)
    history = []
    evaluate = model._evaluate
    model._evaluate = lambda *a, **k: history.append(r := evaluate(*a, **k)) or r
    model.learn(n, eval_env=eval_env, eval_freq=n // 2, n_eval_episodes=1, best_model_save_path=str(folder), progress_bar=False)
    envs.close()
    return model.agent.state_dict(), history


@pytest.mark.slow
@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
@pytest.mark.parametrize("task", ["cruise_control", "docking", "inspection"])
def test_training_repeats_exactly(task, algorithm, tmp_path):
    """LSTM on the CPU. On the GPU, Mamba2 rounds slightly differently each time."""
    results = []
    for k in range(2):
        envs = SubprocVecEnv([maker(task, rank) for rank in range(2)], start_method="spawn")
        results.append(train(algorithm, envs, maker(task)().unwrapped, tmp_path / str(k), 96))
    (first, scores), (again, scores_again) = results
    assert scores and scores == scores_again
    assert all(torch.equal(first[k], again[k]) for k in first)


def test_single_simulation_is_seeded_too(tmp_path):
    results = [train("ppo", DummyVecEnv([maker("cruise_control")]), None, tmp_path / str(k), 16)[0] for k in range(2)]
    assert all(torch.equal(results[0][k], results[1][k]) for k in results[0])
