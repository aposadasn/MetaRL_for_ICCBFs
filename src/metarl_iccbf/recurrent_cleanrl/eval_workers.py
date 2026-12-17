"""The evaluation during training, with its episodes side by side in worker processes.

Today's `_evaluate` runs its episodes one after another in the training process. Here the training
process still does every reset itself, in the same order, so its random numbers and the
environment's count of fixed starting points move exactly as before. For each episode it notes
what the reset depends on and a worker repeats the reset and runs the episode. The policy is asked
for one episode at a time, as before: batching changes the GPU's rounding, and that can change an
episode of a sensitive model.

The only difference from before is the sensor and thrust noise. Before, all the episodes of an
evaluation drew from one stream, so each episode's noise depended on how long the earlier ones
were. Now each episode has its own stream, seeded from the run's seed and step. With the same
noise, the episodes are identical (tests/test_eval_workers.py).
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable

import cloudpickle
import gymnasium as gym
import numpy as np

from metarl_iccbf.recurrent_cleanrl.seeding import seed_generators

# Environment attributes that say which fixed starting point comes next (docking, cruise control).
COUNTERS = ("sigmaCounter", "pointno")


def noise_seeds(seed: int | None, steps: int, n: int) -> list[int]:
    """One noise seed per episode. They depend on the step, so a continued run gets the same ones."""
    if seed is None:
        return [int(s) for s in np.random.SeedSequence().generate_state(n)]
    return [int(s) for s in np.random.SeedSequence([seed, steps, 77]).generate_state(n)]


def start_episode(env: gym.Env, spec: dict):
    """Repeat a reset the training process did, then give the episode its own noise."""
    np.random.set_state(spec["global"])
    for name, value in spec["counters"].items():
        setattr(env, name, value)
    seed_generators(env, spec["noise"])
    return env.reset()[0]


def _worker(pipe, env_bytes: bytes, da: tuple[int, int] | None) -> None:
    try:
        if da is not None:  # daceypy's setup is per process, and unpickling doesn't run __init__
            from daceypy import DA
            DA.init(*da)
        env = cloudpickle.loads(env_bytes)
        pipe.send("ready")
        while True:
            what, x = pipe.recv()
            if what == "start":
                pipe.send(start_episode(env, x))
            elif what == "step":
                obs, reward, terminated, truncated, _ = env.step(x)
                pipe.send((obs, np.float32(reward), bool(terminated or truncated)))  # float32, as DummyVecEnv
            else:
                return
    except (EOFError, KeyboardInterrupt):
        return
    except Exception as e:  # noqa: BLE001 - sent to the training process, which stops
        pipe.send(e)


def _da_setup() -> tuple[int, int] | None:
    """daceypy's order and number of variables in this process, if it was set up."""
    try:
        from daceypy import DA
    except ImportError:
        return None
    return (DA.getMaxOrder(), DA.getMaxVariables()) if DA.isInitialized() else None


class EvalWorkers:
    """Worker processes, each with a copy of the evaluation environment. Made once per training."""

    def __init__(self, env: gym.Env, workers: int):
        if not isinstance(env, gym.Env) or getattr(env.unwrapped, "morl", False):
            raise ValueError("eval_workers needs a single, non-MORL evaluation environment")
        ctx = mp.get_context("forkserver")
        copy = cloudpickle.dumps(env)
        da = _da_setup()
        self.pipes, self.processes = [], []
        for _ in range(workers):
            mine, theirs = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(theirs, copy, da), daemon=True)
            p.start()
            theirs.close()
            self.pipes.append(mine)
            self.processes.append(p)
        for pipe in self.pipes:
            self._get(pipe)

    @staticmethod
    def _get(pipe):
        try:
            answer = pipe.recv()
        except EOFError:
            raise RuntimeError("an evaluation worker stopped unexpectedly") from None
        if isinstance(answer, Exception):
            raise RuntimeError("an evaluation worker failed") from answer
        return answer

    def close(self) -> None:
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.processes:
            p.join(5)
            if p.is_alive():
                p.kill()

    @staticmethod
    def plan(env: gym.Env, seeds: list[int]) -> list[dict]:
        """Do the resets the old loop did, one more than episodes (its last automatic reset)."""
        env = env.unwrapped
        specs = []
        for s in seeds:
            specs.append({"global": np.random.get_state(), "noise": s,
                          "counters": {k: getattr(env, k) for k in COUNTERS if hasattr(env, k)}})
            env.reset()
        env.reset()
        return specs

    def evaluate(self, env: gym.Env, seeds: list[int], act: Callable, new_state: Callable) -> list[tuple[float, int]]:
        """Run len(seeds) episodes. act(obs (1, d), state, start (1,)) -> (action (1, a), state).
        Returns each episode's total reward and length, in order."""
        todo = list(enumerate(self.plan(env, seeds)))
        n = len(todo)
        slots = min(n, len(self.pipes))
        episode = [None] * slots
        obs, states = [None] * slots, [None] * slots
        start = np.zeros(slots, dtype=np.float32)
        results = [[0.0, 0] for _ in range(n)]

        def begin(slot_list):
            started = []
            for i in slot_list:
                episode[i] = None
                if todo:
                    episode[i], spec = todo.pop(0)
                    self.pipes[i].send(("start", spec))
                    started.append(i)
            for i in started:
                obs[i] = np.asarray(self._get(self.pipes[i]))
                states[i] = new_state()
                start[i] = 1.0

        begin(range(slots))
        while True:
            live = [i for i in range(slots) if episode[i] is not None]
            if not live:
                return [(float(r), int(k)) for r, k in results]
            for i in live:
                action, states[i] = act(obs[i][None], states[i], start[i:i + 1])
                self.pipes[i].send(("step", action[0]))
                start[i] = 0.0
            finished = []
            for i in live:
                obs[i], reward, done = self._get(self.pipes[i])
                results[episode[i]][0] += reward
                results[episode[i]][1] += 1
                if done:
                    finished.append(i)
            begin(finished)
