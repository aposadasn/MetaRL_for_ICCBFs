"""Make a training's simulations repeatable.

The environments draw from numpy's global generator and from generators of their own, and their
reset() doesn't seed all of them. They are left as they are, and seeded from here.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv


def seed_generators(env: gym.Env, seed: int) -> None:
    """Seed the generators that belong to the environment itself (sensor and thrust noise)."""
    env = env.unwrapped
    env.np_random = np.random.default_rng(seed)
    if isinstance(getattr(env, "_rng", None), np.random.Generator):  # cruise control
        env._rng = env.np_random


class Seeded(gym.Wrapper):
    """For an environment in a process of its own: reset(seed=...) seeds everything it draws from."""

    def reset(self, *, seed=None, **kwargs):
        if seed is not None:
            np.random.seed(seed)
            seed_generators(self.env, seed)
        return self.env.reset(seed=None, **kwargs)


def seed_run(seed: int | None, steps: int, env: VecEnv, eval_env: gym.Env | VecEnv | None) -> None:
    """Seed the simulations at the start of a run, or when it continues after `steps` steps.

    The steps are part of the seed so that a continued run doesn't repeat its first episodes.
    """
    if seed is None:
        return
    # Each environment adds its number to the seed, so leave room below numpy's limit of 2**32.
    first, for_eval = (int(s) >> 1 for s in np.random.SeedSequence([seed, steps]).generate_state(2))
    env.seed(first)
    env.action_space.seed(first)  # SAC's first actions
    for k, e in enumerate(getattr(env.unwrapped, "envs", [])):  # environments in this process
        seed_generators(e, first + k)
    if isinstance(eval_env, VecEnv):
        eval_env.seed(for_eval)
    elif eval_env is not None:
        seed_generators(eval_env, for_eval)
