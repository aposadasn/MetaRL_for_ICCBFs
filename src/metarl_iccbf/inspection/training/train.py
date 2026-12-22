"""Unified training script for the inspection problem.

Supports three policy architectures (MLP, RNN, MAMBA) and two environment
modes (``iccbf`` for CBF-tuning, ``rl_only`` for thrust-only).

Usage::

    from metarl_iccbf.inspection.training.train import train_inspection

    model, log_dir = train_inspection(
        policy_type="MAMBA",
        env_type="iccbf",
        num_env=28,
        total_episodes=100_000,
    )
"""

from __future__ import annotations

import gc
import multiprocessing
import warnings
from datetime import datetime
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
from sb3_contrib import RecurrentPPO
from sb3_contrib.ppo_recurrent import MlpLstmPolicy
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from torch import nn
from torch.nn.modules import activation
from torch.optim import Adam

try:
    from metarl_iccbf.recurrent_cleanrl.configs import inspection_config
    _CFG = inspection_config()
except Exception:
    import math
    import types
    _CFG = types.SimpleNamespace(
        mamba_d_model=64, mamba_d_state=32, mamba_d_conv=4, mamba_expand=2,
        mamba_headdim=64, layers=3, nodes=256, learning_rate=5e-5, gamma=0.99,
        gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, target_kl=0.02,
        n_epochs=10, batch_size=64, n_steps=612, burn_in=100,
        approx_episode_len=400, log_std_init=math.log(0.2),
    )
    inspection_config = None  # type: ignore

from metarl_iccbf.recurrent_cleanrl.configs import (
    inspection_gru_config,
    inspection_gru_sac_config,
    inspection_lstm_ppo_config,
    inspection_lstm_sac_config,
    inspection_sac_config,
)
from metarl_iccbf.recurrent_cleanrl.seeding import Seeded

try:
    from wandb.integration.sb3 import WandbCallback
except Exception:
    WandbCallback = None  # type: ignore
_GRU_CFG = inspection_gru_config()
_LSTM_PPO_CFG = inspection_lstm_ppo_config()


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

class ConstantSchedule:
    def __init__(self, value: float):
        self.value = value

    def __call__(self, progress_remaining: float) -> float:
        return self.value


class LinearSchedule:
    def __init__(self, initial: float, min_value: float):
        self.initial = initial
        self.min_value = min_value

    def __call__(self, progress_remaining: float) -> float:
        return max(self.initial * progress_remaining, self.min_value)


def _make_env(
    rank: int,
    seed: int,
    dt: float,
    enable_param_randomisation: bool,
    enableNoise: bool,
    enableCBFtunning: bool,
    dvWeight: float,

    morl: bool = False,
    morl_arch: str = "concat",
    morl_objective_set: str = "fuel",
    fixed_ic: np.ndarray | None = None,
    mdmm_entropy: bool = False,
    mdmm_H_target: float = 1.0,
    mdmm_H_decay: float = 0.0,
    popart: bool = False,
    popart_beta: float = 3e-4,
    adversarial: bool = False,
    dv_budget_range: tuple = (0.5, 5.0),
    use_filter: bool = True,
    fast_margin: bool = False,
    violation_penalty: float = 1.0,
):
    """Factory that creates one Monitor-wrapped InspectionEnv per subprocess."""
    def _init():
        from metarl_iccbf.inspection.env import InspectionEnv
        env = InspectionEnv(
            dt=dt,
            enable_param_randomisation=enable_param_randomisation,
            enableNoise=enableNoise,
            enableCBFtunning=enableCBFtunning,
            dvWeight=dvWeight,
            adversarial=adversarial,
            dv_budget_range=dv_budget_range,
            morl=morl,
            morl_objective_set=morl_objective_set,
            fixed_ic=fixed_ic,
            use_filter=use_filter,
            fast_margin=fast_margin,
            violation_penalty=violation_penalty,
        )
        env.action_space.seed(seed + rank)
        if morl:
            class MORLMonitor(gym.Wrapper):
                def __init__(self, env):
                    super().__init__(env)
                    self.rewards = []
                    self.lengths = 0
                def step(self, action):
                    obs, rew, term, trunc, info = self.env.step(action)
                    self.rewards.append(rew)
                    self.lengths += 1
                    if term or trunc:
                        ep_rew = np.sum(self.rewards, axis=0) # vector
                        # Store vector return for custom logging if needed
                        info["morl_episode_return"] = ep_rew
                        # Provide a scalar for SB3's generic logger to avoid crashes (using sum of components as proxy)
                        info["episode"] = {"r": float(np.sum(ep_rew)), "l": self.lengths, "t": 0.0}
                        self.rewards = []
                        self.lengths = 0
                    return obs, rew, term, trunc, info
            return MORLMonitor(Seeded(env))
        else:
            return Monitor(Seeded(env))
    return _init


# ---------------------------------------------------------------------
# Unified training function
# ---------------------------------------------------------------------

def train_inspection(
    *,
    # ---- Policy / environment selection ----
    policy_type: Literal["MLP", "RNN", "GRU", "MAMBA", "LSTM", "TRANSFORMER"] = "RNN",
    algo: Literal["ppo", "sac"] = "ppo",
    env_type: Literal["iccbf", "rl_only", "unfiltered"] = "iccbf",  # rl_only still filters, with fixed gains

    dt: float = 10.0,
    seed: int = 0,

    # ---- Inspection-specific environment parameters ----
    enable_param_randomisation: bool = True,
    enableNoise: bool = False,
    dvWeight: float = 10.0,

    morl: bool = False,
    morl_arch: str = "concat",
    morl_n_objectives: int = 2,
    morl_fixed_obj: int = 0,
    morl_w_fixed: float = 0.6,
    morl_objective_set: str = "fuel",
    fixed_ic: np.ndarray | None = None,
    mdmm_entropy: bool = False,
    mdmm_H_target: float = 1.0,
    mdmm_H_decay: float = 0.0,
    popart: bool = False,
    popart_beta: float = 3e-4,
    adversarial: bool = False,
    dv_budget_range: tuple = (0.5, 5.0),
    fast_margin: bool = False,  # compiled margin (fast_margin.py), same results
    violation_penalty: float = 1.0,  # reward lost when a limit is broken; the paper's models used 1
    eval_workers: int = 0,  # >0: run the evaluation episodes side by side in this many processes

    # ---- Network architecture ----
    layers: int | None = None,
    nodes: int | None = None,
    activation_fn=activation.Tanh,

    # ---- LSTM parameters (ignored when policy_type != "RNN") ----
    lstm_hidden_size: int = 256,
    n_lstm_layers: int = 1,
    shared_lstm: bool = False,
    enable_critic_lstm: bool = True,

    # ---- GRU / LSTM size (policy_type "GRU" or "LSTM") ----
    hidden_size: int | None = None,

    # ---- Mamba2 parameters (only used when policy_type="MAMBA") ----
    mamba_d_model: int = _CFG.mamba_d_model,
    mamba_d_state: int = _CFG.mamba_d_state,
    mamba_d_conv: int = _CFG.mamba_d_conv,
    mamba_expand: int = _CFG.mamba_expand,
    mamba_headdim: int = _CFG.mamba_headdim,

    # ---- Transformer parameters (only used when policy_type="TRANSFORMER"; trained like MAMBA) ----
    tf_d_model: int = 64,
    tf_layers: int = 1,
    tf_heads: int = 4,
    tf_ffn: int = 128,
    tf_window: int = 100,

    # ---- Burn-in ----
    burn_in: int | None = None,

    # ---- RL hyperparameters ----
    total_episodes: int = 400_000,
    approx_episode_len: int | None = None,
    learning_rate: float | None = None,
    lr_type: Literal["C", "D"] = "D",
    gamma: float | None = None,
    gae_lambda: float | None = None,
    clip_range: float | None = None,
    ent_coef: float | None = None,
    target_kl: float | None = None,
    n_epochs: int | None = None,
    batch_size: int | None = None,
    n_steps: int | None = None,
    use_sde: bool = False,

    # ---- Parallelism ----
    num_env: int = 64,

    # ---- SAC-specific (ignored for PPO) ----
    tau: float | None = None,
    target_entropy: str | None = None,
    ent_coef_min: float | None = None,
    learning_starts: int | None = None,
    gradient_steps: int | None = None,
    buffer_size: int | None = None,
    chunk_len: int | None = None,
    train_freq: int | None = None,

    # ---- Control ----
    eval_freq: int | None = None,  # env steps between evaluations (default: 612 for PPO, 10 chunks for SAC)
    trainON: bool = True,
    trainLoad: bool | str = False,

    # ---- Logging ----
    root_log_dir: str = "outputs/inspection",
    training_name: str | None = None,
    wandb_project: str | None = None,
    wandb_resume_id: str | None = None,
) -> tuple[PPO | RecurrentPPO, Path]:
    """Train an inspection policy.

    Configurations:

    - **MLP + iccbf**: PPO with MLP that tunes ICCBF parameters (12D action).
    - **RNN + iccbf**: RecurrentPPO (LSTM) that tunes ICCBF parameters.
    - **GRU + iccbf**: GRU PPO (CleanRL) that tunes ICCBF parameters.
    - **MAMBA + iccbf**: Mamba2PPO (CleanRL) that tunes ICCBF parameters.
    - **MLP + rl_only**: PPO with 3D thrust-only output (no CBF tuning).

    Returns
    -------
    model : PPO | RecurrentPPO | Mamba2PPO
    log_dir : Path
    """
    multiprocessing.freeze_support()
    warnings.filterwarnings("ignore", category=UserWarning)
    gc.collect()

    if env_type not in ("iccbf", "rl_only", "unfiltered"):
        raise ValueError(f"Unknown env_type: {env_type!r}")
    enableCBFtunning = (env_type == "iccbf")

    # --------------------------------------------------
    # Anything not passed in comes from the chosen network's preset
    # --------------------------------------------------
    if algo == "sac":
        if policy_type not in ("MAMBA", "GRU", "LSTM"):
            raise ValueError("SAC only supports MAMBA, GRU, and LSTM policy types")
        _cfg = {"MAMBA": inspection_sac_config, "GRU": inspection_gru_sac_config, "LSTM": inspection_lstm_sac_config}[policy_type]()
    else:
        _cfg = {"GRU": _GRU_CFG, "LSTM": _LSTM_PPO_CFG}.get(policy_type, _CFG)

    def _pick(value, name):
        return value if value is not None else getattr(_cfg, name, getattr(_CFG, name, None))

    layers = _pick(layers, "layers")
    nodes = _pick(nodes, "nodes")
    hidden_size = _pick(hidden_size, "hidden_size")
    burn_in = _pick(burn_in, "burn_in")
    approx_episode_len = _pick(approx_episode_len, "approx_episode_len")
    learning_rate = _pick(learning_rate, "learning_rate")
    gamma = _pick(gamma, "gamma")
    gae_lambda = _pick(gae_lambda, "gae_lambda")
    clip_range = _pick(clip_range, "clip_range")
    ent_coef = _pick(ent_coef, "ent_coef")
    target_kl = _pick(target_kl, "target_kl")
    n_epochs = _pick(n_epochs, "n_epochs")
    batch_size = _pick(batch_size, "batch_size")
    n_steps = _pick(n_steps, "n_steps")
    if algo == "sac":
        tau = _pick(tau, "tau")
        target_entropy = _pick(target_entropy, "target_entropy")
        ent_coef_min = _pick(ent_coef_min, "ent_coef_min")
        learning_starts = _pick(learning_starts, "learning_starts")
        gradient_steps = _pick(gradient_steps, "gradient_steps")
        buffer_size = _pick(buffer_size, "buffer_size")
        chunk_len = _pick(chunk_len, "chunk_len")
        train_freq = _pick(train_freq, "train_freq")
    if eval_freq is None:
        eval_freq = 10 * chunk_len if algo == "sac" else _CFG.n_steps

    # --------------------------------------------------
    # Learning-rate schedule
    # --------------------------------------------------
    if lr_type == "D" and algo != "sac":
        lr_schedule = LinearSchedule(learning_rate, learning_rate / 100)
    else:
        lr_schedule = ConstantSchedule(learning_rate)

    # --------------------------------------------------
    # Environments
    # --------------------------------------------------
    env_kwargs = {
        "dt": dt,
        "enable_param_randomisation": enable_param_randomisation,
        "enableNoise": enableNoise,
        "enableCBFtunning": enableCBFtunning,
        "dvWeight": dvWeight,
        "adversarial": adversarial,
        "dv_budget_range": dv_budget_range,
        "morl": morl,
        "morl_objective_set": morl_objective_set,
        "fixed_ic": fixed_ic,
        "use_filter": env_type != "unfiltered",
        "fast_margin": fast_margin,
        "violation_penalty": violation_penalty,
    }

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Creating {num_env} environments...", flush=True)
    if num_env > 1:
        train_env = SubprocVecEnv([
            _make_env(i, seed, **env_kwargs)
            for i in range(num_env)
        ])
    else:
        from metarl_iccbf.inspection.env import InspectionEnv
        train_env = InspectionEnv(**env_kwargs)

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Environments created. Initialising {policy_type} policy...", flush=True)

    if morl:
        eval_env = SubprocVecEnv([_make_env(0, seed, **env_kwargs)])
    else:
        from metarl_iccbf.inspection.env import InspectionEnv
        eval_env = InspectionEnv(**env_kwargs)

    # Wrap training env with reward normalisation for SAC only
    # (eval_env left raw so episode returns remain interpretable)
    if algo == "sac":
        train_env = VecNormalize(train_env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    # --------------------------------------------------
    # Policy kwargs (SB3 models)
    # --------------------------------------------------
    std_log = float(_CFG.log_std_init)

    base_policy_kwargs = dict(
        activation_fn=activation_fn,
        ortho_init=True,
        log_std_init=std_log,
        share_features_extractor=False,
        optimizer_class=Adam,
        net_arch=[dict(pi=[nodes] * layers, vf=[nodes] * layers)],
    )

    # --------------------------------------------------
    # Naming + logging
    # --------------------------------------------------
    if training_name is None:
        time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        if algo == "sac":
            if policy_type == "MAMBA":
                method_tag = "Mamba2SAC"
            elif policy_type == "LSTM":
                method_tag = "LSTMSAC"
            else:
                method_tag = "GRUSAC"
        elif env_type == "rl_only":
            method_tag = "Baseline"
        elif policy_type == "MAMBA":
            method_tag = "Mamba2TunedICCBF"
        elif policy_type == "GRU":
            method_tag = "GRUTunedICCBF"
        elif policy_type == "TRANSFORMER":
            method_tag = "TransformerTunedICCBF"
        elif policy_type == "RNN":
            method_tag = "RNNTunedICCBF"
        elif policy_type == "LSTM":
            method_tag = "LSTMTunedICCBF"
        else:
            method_tag = "MLPTunedICCBF"
        training_name = f"{method_tag}_Inspection_{time_str}"
        if adversarial:
            training_name += "_Adversarial"

    log_dir = Path(root_log_dir) / training_name
    log_dir.mkdir(parents=True, exist_ok=True)

    total_timesteps = int(total_episodes * approx_episode_len)

    # --------------------------------------------------
    # Model
    # --------------------------------------------------
    if algo == "sac":
        from metarl_iccbf.recurrent_cleanrl.sac import RecurrentSAC

        sac_kwargs = {
            "env": train_env,
            "model_type": {"MAMBA": "mamba2", "GRU": "gru", "LSTM": "lstm"}[policy_type],
            "net_arch": {"pi": [nodes] * layers, "qf": [nodes] * layers},
            "activation_fn": nn.ReLU,
            "learning_rate": lr_schedule,
            "gamma": gamma,
            "tau": tau,
            "ent_coef": ent_coef,
            "target_entropy": target_entropy,
            "ent_coef_min": ent_coef_min,
            "buffer_size": buffer_size,
            "chunk_len": chunk_len,
            "burn_in": burn_in,
            "batch_size": batch_size,
            "learning_starts": learning_starts,
            "train_freq": train_freq,
            "gradient_steps": gradient_steps,
            "seed": seed,
            "verbose": 1,
        }

        if policy_type in ("GRU", "LSTM"):
            sac_kwargs["hidden_size"] = hidden_size
        else:
            sac_kwargs["mamba_d_model"] = mamba_d_model
            sac_kwargs["mamba_d_state"] = mamba_d_state
            sac_kwargs["mamba_d_conv"] = mamba_d_conv
            sac_kwargs["mamba_expand"] = mamba_expand
            sac_kwargs["mamba_headdim"] = mamba_headdim

        model = RecurrentSAC(**sac_kwargs)

    elif policy_type == "MAMBA":
        from metarl_iccbf.recurrent_cleanrl.ppo import Mamba2PPO

        model = Mamba2PPO(
            train_env,
            mamba_d_model=mamba_d_model,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
            mamba_headdim=mamba_headdim,
            net_arch=dict(pi=[nodes] * layers, vf=[nodes] * layers),
            activation_fn=nn.Tanh,
            learning_rate=lr_schedule,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            target_kl=target_kl,
            n_steps=n_steps,
            n_epochs=n_epochs,
            batch_size=batch_size,
            morl=morl,
            morl_arch=morl_arch,
            morl_n_objectives=morl_n_objectives,
            morl_fixed_obj=morl_fixed_obj,
            morl_w_fixed=morl_w_fixed,
            mdmm_entropy=mdmm_entropy,
            mdmm_H_target=mdmm_H_target,
            mdmm_H_decay=mdmm_H_decay,
            popart=popart,
            popart_beta=popart_beta,
            normalize_advantage=True,
            burn_in=burn_in,
            seed=seed,
            ortho_init=True,
            log_std_init=std_log,
            verbose=1,
        )

    elif policy_type == "TRANSFORMER":
        from metarl_iccbf.recurrent_cleanrl.ppo import RecurrentPPO as CleanRLRecurrentPPO

        # Everything but the network is as in the MAMBA branch above, so the two can be compared.
        model = CleanRLRecurrentPPO(
            train_env,
            model_type="transformer",
            tf_d_model=tf_d_model,
            tf_layers=tf_layers,
            tf_heads=tf_heads,
            tf_ffn=tf_ffn,
            tf_window=tf_window,
            net_arch={"pi": [nodes] * layers, "vf": [nodes] * layers},
            activation_fn=nn.Tanh,
            learning_rate=lr_schedule,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            target_kl=target_kl,
            n_steps=n_steps,
            n_epochs=n_epochs,
            batch_size=batch_size,
            normalize_advantage=True,
            burn_in=burn_in,
            seed=seed,
            ortho_init=True,
            log_std_init=std_log,
            verbose=1,
        )

    elif policy_type == "GRU":
        from metarl_iccbf.recurrent_cleanrl.ppo import RecurrentPPO as GRUPPO

        _gru_std = float(_GRU_CFG.log_std_init)
        model = GRUPPO(
            train_env,
            model_type="gru",
            hidden_size=hidden_size,
            net_arch=dict(pi=[nodes] * layers, vf=[nodes] * layers),
            activation_fn=nn.Tanh,
            learning_rate=lr_schedule,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            target_kl=target_kl,
            n_steps=n_steps,
            n_epochs=n_epochs,
            batch_size=batch_size,
            morl=morl,
            morl_arch=morl_arch,
            morl_n_objectives=morl_n_objectives,
            morl_fixed_obj=morl_fixed_obj,
            morl_w_fixed=morl_w_fixed,
            mdmm_entropy=mdmm_entropy,
            mdmm_H_target=mdmm_H_target,
            mdmm_H_decay=mdmm_H_decay,
            popart=popart,
            popart_beta=popart_beta,
            normalize_advantage=True,
            burn_in=burn_in,
            seed=seed,
            ortho_init=True,
            log_std_init=_gru_std,
            verbose=1,
        )

    elif policy_type == "RNN":
        lstm_kwargs = {
            "lstm_hidden_size": lstm_hidden_size,
            "n_lstm_layers": n_lstm_layers,
            "shared_lstm": shared_lstm,
            "enable_critic_lstm": enable_critic_lstm,
        }
        policy_kwargs = {**base_policy_kwargs, **lstm_kwargs}

        model = RecurrentPPO(
            MlpLstmPolicy,
            train_env,
            verbose=1,
            learning_rate=lr_schedule,
            tensorboard_log=str(root_log_dir),
            normalize_advantage=True,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            target_kl=target_kl,
            policy_kwargs=policy_kwargs,
            seed=seed,
        )

    elif policy_type == "LSTM":
        from metarl_iccbf.recurrent_cleanrl.ppo import RecurrentPPO as CleanRLRecurrentPPO

        model = CleanRLRecurrentPPO(
            train_env,
            model_type="lstm",
            hidden_size=hidden_size,
            net_arch=dict(pi=[nodes] * layers, vf=[nodes] * layers),
            activation_fn=nn.Tanh,
            learning_rate=lr_schedule,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            target_kl=target_kl,
            n_steps=n_steps,
            n_epochs=n_epochs,
            batch_size=batch_size,
            morl=morl,
            morl_arch=morl_arch,
            morl_n_objectives=morl_n_objectives,
            morl_fixed_obj=morl_fixed_obj,
            morl_w_fixed=morl_w_fixed,
            mdmm_entropy=mdmm_entropy,
            mdmm_H_target=mdmm_H_target,
            mdmm_H_decay=mdmm_H_decay,
            popart=popart,
            popart_beta=popart_beta,
            normalize_advantage=True,
            burn_in=burn_in,
            seed=seed,
            ortho_init=True,
            log_std_init=float(_LSTM_PPO_CFG.log_std_init),
            verbose=1,
        )

    else:  # MLP
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            learning_rate=lr_schedule,
            tensorboard_log=str(root_log_dir),
            normalize_advantage=True,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            target_kl=target_kl,
            use_sde=use_sde,
            policy_kwargs=base_policy_kwargs,
            seed=seed,
        )

    # --------------------------------------------------
    # Optionally load from checkpoint
    # --------------------------------------------------
    if trainLoad:
        # trainLoad can be True (use default path) or a string (custom path)
        model_path = Path(trainLoad) if isinstance(trainLoad, str) else log_dir / "best_model.zip"

        if algo == "sac":
            from metarl_iccbf.recurrent_cleanrl.sac import RecurrentSAC
            model = RecurrentSAC.load(model_path, env=train_env)
            model.gradient_steps = gradient_steps
            model.train_freq = train_freq
        elif policy_type == "MAMBA":
            from metarl_iccbf.recurrent_cleanrl.ppo import Mamba2PPO
            model = Mamba2PPO.load(
                model_path, env=train_env,
            )
        elif policy_type in ("GRU", "LSTM", "TRANSFORMER"):
            from metarl_iccbf.recurrent_cleanrl.ppo import RecurrentPPO as CleanRLRecurrentPPO
            model = CleanRLRecurrentPPO.load(
                model_path, env=train_env,
            )
        elif policy_type == "RNN":
            model = RecurrentPPO.load(
                model_path, env=train_env,
                tensorboard_log=str(root_log_dir),
            )
        else:
            model = PPO.load(
                model_path, env=train_env,
                tensorboard_log=str(root_log_dir),
            )

    # --------------------------------------------------
    # wandb
    # --------------------------------------------------
    if wandb_project is not None:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Initialising Weights & Biases (project={wandb_project})...", flush=True)
        import wandb

        wandb_config = dict(
            algo=algo,
            policy_type=policy_type,
            env_type=env_type,
            dt=dt,
            seed=seed,
            layers=layers,
            nodes=nodes,
            total_episodes=total_episodes,
            learning_rate=learning_rate,
            lr_type=lr_type if algo != "sac" else "C",  # the SAC branch always uses a constant rate
            hidden_size=hidden_size,
            burn_in=burn_in,
            num_env=num_env,
            enable_param_randomisation=enable_param_randomisation,
            enableNoise=enableNoise,
            dvWeight=dvWeight,
        )
        wandb_config.update(
            morl=morl,
            morl_arch=morl_arch,
            mdmm_entropy=mdmm_entropy,
            popart=popart,
        )

        if algo == "sac":
            wandb_config.update(
                ent_coef=ent_coef,
                target_entropy=target_entropy,
                ent_coef_min=ent_coef_min,
                gamma=gamma,
                tau=tau,
                buffer_size=buffer_size,
                chunk_len=chunk_len,
                burn_in=burn_in,
                batch_size=batch_size,
                learning_starts=learning_starts,
                train_freq=train_freq,
                gradient_steps=gradient_steps,
            )
        else:
            wandb_config.update(
                gamma=gamma,
                gae_lambda=gae_lambda,
                clip_range=clip_range,
                ent_coef=ent_coef,
                target_kl=target_kl,
                n_epochs=n_epochs,
                batch_size=batch_size,
                n_steps=n_steps,
            )

        if wandb_resume_id is not None:
            wandb.init(
                project=wandb_project,
                name=training_name,
                config=wandb_config,
                sync_tensorboard=True,
                resume="allow",
                id=wandb_resume_id,
            )
        else:
            wandb.init(
                project=wandb_project,
                name=training_name,
                config=wandb_config,
                sync_tensorboard=True,
            )

    # --------------------------------------------------
    # Train
    # --------------------------------------------------
    if trainON:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting {algo.upper()} training loop...", flush=True)
        if algo == "sac":
            wandb_run = None
            if wandb_project is not None:
                import wandb
                wandb_run = wandb.run

            model.learn(
                total_timesteps=total_timesteps,
                eval_env=eval_env,
                eval_freq=eval_freq,
                n_eval_episodes=5,
                eval_workers=eval_workers,
                best_model_save_path=str(log_dir),
                log_path=str(log_dir),
                wandb_run=wandb_run,
                tb_log_dir=str(root_log_dir),
                tb_log_name=training_name,
                progress_bar=True,
            )
        elif policy_type in ("MAMBA", "GRU", "LSTM", "TRANSFORMER"):
            # Mamba2PPO / GRU / LSTM RecurrentPPO (CleanRL) have their own learn() with built-in eval
            wandb_run = None
            if wandb_project is not None:
                import wandb
                wandb_run = wandb.run

            model.learn(
                total_timesteps=total_timesteps,
                eval_env=eval_env,
                eval_freq=eval_freq,
                n_eval_episodes=5,
                eval_workers=eval_workers,
                best_model_save_path=str(log_dir),
                log_path=str(log_dir),
                wandb_run=wandb_run,
                tb_log_dir=str(root_log_dir),
                tb_log_name=training_name,
                progress_bar=True,
            )
        else:
            # SB3 PPO / RecurrentPPO
            callbacks: list[BaseCallback] = [
                EvalCallback(
                    eval_env,
                    n_eval_episodes=5,
                    eval_freq=5 * n_steps,
                    best_model_save_path=str(log_dir),
                    log_path=str(log_dir),
                    deterministic=True,
                    verbose=1,
                ),
            ]

            if wandb_project is not None and WandbCallback is not None:
                callbacks.append(WandbCallback(
                    model_save_path=str(log_dir),
                    verbose=1,
                ))

            model.learn(
                total_timesteps=total_timesteps,
                callback=callbacks,
                tb_log_name=training_name,
                progress_bar=True,
            )

        model.save(log_dir / "final_model.zip")

    if wandb_project is not None:
        import wandb
        wandb.finish()

    return model, log_dir
