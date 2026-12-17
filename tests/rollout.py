"""Fixed-seed run of one environment: python tests/rollout.py <case> <output.npz>

The files in tests/reference/ came from the code as it was before the clean-up. If you change
an environment on purpose, make a new reference with this script and commit it with the change.
"""
import sys
import warnings

import numpy as np

# Some random sources aren't seeded by reset(). Make those repeatable too, before anything is imported.
_rng, _seq = np.random.default_rng, np.random.SeedSequence
np.random.default_rng = lambda seed=None: _rng(0 if seed is None else seed)
np.random.SeedSequence = lambda entropy=None, **k: _seq(0 if entropy is None else entropy, **k)
np.random.seed(0)
warnings.filterwarnings("ignore")


def build(case):
    """The environment as the trainers create it, and how many steps to run."""
    if case == "cc":
        from metarl_iccbf.cruise_control.env import RLCBFcontrol
        return RLCBFcontrol(dt=0.1, deterministic=False), 400
    if case.startswith("docking"):
        from daceypy import DA
        DA.init(4, 2)
        from metarl_iccbf.docking.env import RLCBFcontrol
        adversarial = case == "docking_adv"
        return RLCBFcontrol(dt=0.5, deterministic=False, tof=100.0 if adversarial else 50.0, adversarial=adversarial), 250
    from metarl_iccbf.inspection.env import InspectionEnv
    return InspectionEnv(dt=10.0, enable_param_randomisation=True, enableCBFtunning=True,
                         enableNoise=case == "inspection_noise", adversarial=case == "inspection_adv"), 250


def rollout(case):
    env, steps = build(case)
    rng = np.random.default_rng(11)
    observations, rewards, ended, actions = [env.reset(seed=1)[0]], [], [], []
    for k in range(steps):
        action = rng.uniform(env.action_space.low, env.action_space.high)
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(np.asarray(obs, float))
        rewards.append(float(reward))
        ended.append(bool(terminated or truncated))
        actions.append(action)
        if ended[-1]:
            observations.append(np.asarray(env.reset(seed=2 + k)[0], float))
    return dict(O=np.array(observations, float), R=np.array(rewards), D=np.array(ended), A=np.array(actions))


if __name__ == "__main__":
    np.savez_compressed(sys.argv[2], **rollout(sys.argv[1]))
