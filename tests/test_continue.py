"""An interrupted training must carry on where it stopped."""
import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from metarl_iccbf.recurrent_cleanrl.ppo import RecurrentPPO
from metarl_iccbf.recurrent_cleanrl.progress import Progress
from metarl_iccbf.recurrent_cleanrl.sac import RecurrentSAC


class Toy(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (3,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.k = 0
        return np.full(3, 0.1, np.float32), {}

    def step(self, action):
        self.k += 1
        return np.full(3, self.k / 10, np.float32), -float(np.square(action).sum()), self.k >= 8, False, {}


class Killed(Exception):
    pass


def model(gamma=0.9):
    return RecurrentPPO(Toy(), model_type="lstm", hidden_size=8, net_arch=dict(pi=[8], vf=[8]), n_steps=16, n_epochs=2,
                        batch_size=1, burn_in=4, gamma=gamma, learning_rate=lambda left: 1e-3 * left, seed=0, device="cpu",
                        verbose=0)


def learn(m, folder, steps=160):
    return m.learn(steps, eval_env=Toy(), eval_freq=16, n_eval_episodes=1, best_model_save_path=str(folder),
                   progress_bar=False, progress_minutes=0)


@pytest.fixture
def die_after(monkeypatch):
    """Make training crash right after its Nth save."""
    def arrange(saves):
        original, count = Progress.save, 0

        def save(self, *a):
            nonlocal count
            original(self, *a)
            count += 1
            if count == saves:
                monkeypatch.setattr(Progress, "save", original)
                raise Killed
        monkeypatch.setattr(Progress, "save", save)
    return arrange


def same(a, b):
    """Equal tensors, all the way down."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return torch.equal(a, b) if torch.is_tensor(a) else a == b


def interrupt(m, folder, die_after, saves=4, **kwargs):
    die_after(saves)
    with pytest.raises(Killed):
        learn(m, folder, **kwargs)
    assert (folder / "latest_model.zip").exists() and not (folder / "latest_model.tmp").exists()
    return m


def test_ppo_continues_from_the_last_save(tmp_path, die_after):
    first = interrupt(model(), tmp_path, die_after)
    assert first.num_timesteps == 64

    restored = model()
    best, history = Progress(restored, str(tmp_path), 160, 0).restore()
    assert (restored.num_timesteps, restored._n_updates) == (64, 4)
    assert len(history["results"]) == 4 and best == max(history["results"])
    assert same(first.agent.state_dict(), restored.agent.state_dict())
    assert first.optimizer.state_dict()["state"] and same(first.optimizer.state_dict(), restored.optimizer.state_dict())

    rates = []
    second = model()
    second._lr_schedule = lambda left: rates.append(left) or 1e-3 * left
    learn(second, tmp_path)
    assert second.num_timesteps == 160 and second._n_updates == 10
    assert rates == pytest.approx([1 - k / 10 for k in range(4, 10)])
    assert not (tmp_path / "latest_model.zip").exists() and (tmp_path / "final_model.zip").exists()


def test_a_new_run_starts_from_zero(tmp_path):
    m = learn(model(), tmp_path, steps=32)
    assert m._n_updates == 2


def test_changed_settings_are_refused(tmp_path, die_after):
    interrupt(model(), tmp_path, die_after)
    with pytest.raises(ValueError, match="gamma"):
        learn(model(gamma=0.5), tmp_path)
    with pytest.raises(ValueError, match="total_timesteps"):
        learn(model(), tmp_path, steps=320)


def test_saved_model_still_loads_for_evaluation(tmp_path, die_after):
    interrupt(model(), tmp_path, die_after)
    assert RecurrentPPO.load(tmp_path / "latest_model.zip", device="cpu").num_timesteps == 64


def sac():
    env = VecNormalize(DummyVecEnv([Toy, Toy]), norm_obs=False, norm_reward=True)
    return RecurrentSAC(env, model_type="lstm", hidden_size=8, net_arch=dict(pi=[8], qf=[8]), chunk_len=8, burn_in=4,
                        batch_size=2, buffer_size=10, learning_starts=32, train_freq=8, gradient_steps=2,
                        learning_rate=lambda left: 1e-3 * left, seed=0, device="cpu", verbose=0)


def test_sac_continues_from_the_last_save(tmp_path, die_after):
    first = interrupt(sac(), tmp_path, die_after, saves=60, steps=320)
    assert first.num_timesteps == 120 and first._n_updates > 0 and first.replay_buffer.size == 10

    restored = sac()
    Progress(restored, str(tmp_path), 320, 0).restore()
    assert (restored.num_timesteps, restored._n_updates) == (120, first._n_updates)
    assert same(first.agent.state_dict(), restored.agent.state_dict())
    assert same(first.target_critic.state_dict(), restored.target_critic.state_dict())
    assert same(first._extra_state(), restored._extra_state())
    assert torch.equal(first.log_ent_coef, restored.log_ent_coef)

    second = learn(sac(), tmp_path, steps=320)
    assert second.num_timesteps == 320 and second._n_updates > first._n_updates
    assert not (tmp_path / "latest_model.zip").exists() and (tmp_path / "final_model.zip").exists()
