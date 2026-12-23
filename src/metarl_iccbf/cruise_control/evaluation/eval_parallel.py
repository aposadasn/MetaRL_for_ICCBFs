import glob
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
from scipy.io import savemat

from metarl_iccbf.parallel_eval import (
    check_env,
    merge_between,
    new_between,
    run_chunks,
    save_between,
)

# --- Avoid oversubscription when running multiple processes ---
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# stable_baselines3 imports deferred to _init_worker()


def _allow_numpy2_models():
    """Let numpy 1.x load SB3 models saved with numpy 2.x, which refer to numpy._core.

    Only for SB3's pickled models: doing this before scipy is imported breaks that import.
    """
    if not hasattr(np, "_core"):
        import numpy.core as _numpy_core
        np._core = _numpy_core
        sys.modules.setdefault("numpy._core", _numpy_core)
        sys.modules.setdefault("numpy._core.numeric", _numpy_core.numeric)
        sys.modules.setdefault("numpy._core.multiarray", _numpy_core.multiarray)


# ------------------- Globals in each worker -------------------
_MODEL = None
_ENV = None
_CFG = None
_PROGRESS_Q = None

def _init_worker(progress_q, cfg):
    """Runs once per worker process: load model + create env once."""
    global _MODEL, _ENV, _CFG, _PROGRESS_Q
    _PROGRESS_Q = progress_q
    _CFG = cfg

    # Resolve env class
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import PPO

    if cfg.env_type == "iccbf":
        from metarl_iccbf.cruise_control.env import RLCBFcontrol as EnvCls
    elif cfg.env_type == "rl_only":
        from metarl_iccbf.cruise_control.env_rl_only import RLCBFcontrol as EnvCls
    else:
        raise ValueError(f"Unknown env_type: {cfg.env_type!r}")

    # Resolve policy class
    if cfg.algo == "sac":
        from metarl_iccbf.recurrent_cleanrl.sac import RecurrentSAC
        _MODEL = RecurrentSAC.load(cfg.model_path, device=cfg.device)
    elif cfg.policy_type in ("MAMBA", "TRANSFORMER"):  # the checkpoint says which network
        from metarl_iccbf.recurrent_cleanrl.ppo import Mamba2PPO
        _MODEL = Mamba2PPO.load(cfg.model_path, device=cfg.device)
    elif cfg.policy_type in ("GRU", "LSTM"):
        from metarl_iccbf.recurrent_cleanrl.ppo import RecurrentPPO as CleanRLRecurrentPPO
        _MODEL = CleanRLRecurrentPPO.load(cfg.model_path, device=cfg.device)
    elif cfg.policy_type == "RNN":
        _allow_numpy2_models()
        _MODEL = RecurrentPPO.load(cfg.model_path, device=cfg.device)
    else:
        _allow_numpy2_models()
        _MODEL = PPO.load(cfg.model_path, device=cfg.device)
    extra = {"use_margin": cfg.use_margin, "record_intersample": cfg.record_intersample} if cfg.env_type == "iccbf" else {}
    _ENV = EnvCls(dt=cfg.dt, deterministic=True, **extra)
    check_env(_ENV, cfg.expected)


@dataclass
class EvalConfig:
    ics_path: str
    model_path: str
    dt: float = 0.1
    TOF: float = 40.0
    policy_type: str = "MLP"
    env_type: str = "iccbf"
    algo: str = "ppo"  # "ppo" or "sac"
    device: str = "cuda"  # "cuda" or "cpu"
    expected: dict | None = None  # values the environment must have, from configs/paper.yaml
    legacy: bool = False          # as the paper's first draft was evaluated, with nominal parameters in every episode
    use_margin: bool = True
    record_intersample: bool = False  # also save what happens between the control updates (h_between, margins, left_box)

    n_workers: int = 8
    n_chunks: int = 32
    base_seed: int = 12345
    deterministic_policy: bool = True

    progress_update_every: int = 1

    out_dir: str = "outputs/eval"
    out_mat: str = "NoiseMetaICCBFMargin_NN_fixedICs_parallel.mat"


def _load_episode_bank(path: str) -> dict:
    """Starting states, and per-episode parameters and seeds if the file has them (.npz)."""
    if not path.endswith(".npz"):
        return {"ics": np.load(path)}
    with np.load(path, allow_pickle=True) as d:
        bank = {"ics": d["ics"] if "ics" in d.files else d["init_states"]}
        if "meta_params" in d.files:
            names = [str(x) for x in d["meta_param_names"]]
            if names != ["m", "v0", "vmax", "umax"]:
                raise ValueError(f"unexpected parameters in {path}: {names}")
            bank.update(params=d["meta_params"], seeds=d["seed_vec"])
    return bank


def _set_episode(env, bank: dict, i: int, legacy: bool = False):
    """Force episode i into the env (state + parameters), as the env's reset() would.

    legacy: nominal parameters instead of the episode's own, and noise that isn't repeatable.
    """
    env.x0 = np.array(bank["ics"][i], dtype=float)
    if legacy or "params" not in bank:
        return
    from metarl_iccbf.cruise_control.barriers import ICCBF
    env.m, env.v0, env.vmax, env.ulim = (float(x) for x in bank["params"][i])
    env.ICCBFs = ICCBF(env.f0, env.f1, env.f2, env.m, env.g0, env.vmax, env.v0)
    env._rng = np.random.default_rng(int(bank["seeds"][i]))  # sensor and thrust noise


def _evaluate_chunk(args: tuple[np.ndarray, dict, str]) -> str:
    """
    Evaluate a chunk of indices, save chunk arrays to disk, return the filename.
    We do NOT return big arrays over IPC.
    """
    idxs, bank, chunk_path = args
    cfg = _CFG
    env = _ENV
    model = _MODEL

    lenvec = int(cfg.TOF / cfg.dt)
    K = idxs.shape[0]

    uOpts = np.zeros((K, lenvec, 1), dtype=np.float64)
    states = np.zeros((K, lenvec, 2), dtype=np.float64)
    uOptmag = np.zeros((K, lenvec), dtype=np.float64)
    uTotal = np.zeros((K, 1), dtype=np.float64)
    actionStore = np.zeros((K, lenvec, 4), dtype=np.float64)
    hs = np.zeros((K, lenvec, 1), dtype=np.float64)
    Vs = np.zeros((K, lenvec, 1), dtype=np.float64)
    comptimes = np.zeros((K, lenvec), dtype=np.float64)
    steps_taken = np.zeros((K,), dtype=np.int32)
    between = new_between(cfg, K, lenvec, 1)

    local_done = 0
    batch = max(1, int(cfg.progress_update_every))

    for j, global_i in enumerate(idxs):
        ep_seed = int(cfg.base_seed + int(global_i))

        obs, _ = env.reset(seed=ep_seed, postProcess=False)

        _set_episode(env, bank, int(global_i), cfg.legacy)
        obs = env.scaleObservation(env.x0)

        t = 0.0
        step = 0
        episode_start = True

        while t <= cfg.TOF and step < lenvec:
            step += 1

            action, _ = model.predict(obs, deterministic=cfg.deterministic_policy, episode_start=episode_start)
            episode_start = False  # Only first step of episode resets state

            t0 = time.perf_counter()
            obs, reward_temp, done, _, _ = env.step(action)
            comptimes[j, step - 1] = time.perf_counter() - t0
            save_between(between, env, j, step - 1)

            states[j, step - 1, :] = env.x0
            actionStore[j, step - 1, :] = action

            # env.u might be scalar or vector; store robustly
            u_arr = np.atleast_1d(env.u).astype(float)
            uOpts[j, step - 1, 0] = float(u_arr[0])
            uOptmag[j, step - 1] = float(np.linalg.norm(u_arr))

            hs[j, step - 1, 0] = float(env.x0[0] - 1.8 * env.x0[1])
            Vs[j, step - 1, 0] = float((env.x0[1] - env.vmax) ** 2)

            t += cfg.dt
            if done:
                break

        steps_taken[j] = step
        uTotal[j, 0] = float(np.sum(uOptmag[j, :step]) * cfg.dt)

        local_done += 1
        if _PROGRESS_Q is not None and (local_done % batch == 0):
            _PROGRESS_Q.put(batch)

    rem = local_done % batch
    if _PROGRESS_Q is not None and rem != 0:
        _PROGRESS_Q.put(rem)

    np.savez_compressed(
        chunk_path,
        idxs=idxs,
        **between,
        uOpts=uOpts,
        states=states,
        uOptmag=uOptmag,
        uTotal=uTotal,
        actionStore=actionStore,
        hs=hs,
        Vs=Vs,
        comptimes=comptimes,
        steps_taken=steps_taken,
    )
    return chunk_path


def evaluate_parallel(cfg: EvalConfig):
    os.makedirs(cfg.out_dir, exist_ok=True)

    bank = _load_episode_bank(cfg.ics_path)
    ics = bank["ics"]

    if not (ics.ndim == 2 and ics.shape[1] == 2):
        raise ValueError(f"IC file must be shape (N,2). Got {ics.shape}")

    N = ics.shape[0]
    lenvec = int(cfg.TOF / cfg.dt)
    tvec_full = np.arange(0, cfg.TOF, cfg.dt)

    print(f"Loaded ICs: {N} from {cfg.ics_path}")
    print(f"Model: {cfg.model_path}")
    print(f"Workers: {cfg.n_workers}, chunks: {cfg.n_chunks}")

    all_idxs = np.arange(N, dtype=np.int64)
    chunks = np.array_split(all_idxs, max(cfg.n_chunks, cfg.n_workers))

    chunk_dir = os.path.join(cfg.out_dir, "_chunks_tmp")
    os.makedirs(chunk_dir, exist_ok=True)
    for f in glob.glob(os.path.join(chunk_dir, "chunk_*.npz")):
        try:
            os.remove(f)
        except OSError:
            pass

    work_items = []
    for k, c in enumerate(chunks):
        if c.size == 0:
            continue
        chunk_path = os.path.join(chunk_dir, f"chunk_{k:04d}.npz")
        work_items.append((c, bank, chunk_path))

    chunk_files = run_chunks(_evaluate_chunk, work_items, _init_worker, cfg, cfg.n_workers, N, "Cruise control eval episodes")

    uOpts = np.zeros((N, lenvec, 1), dtype=np.float64)
    states = np.zeros((N, lenvec, 2), dtype=np.float64)
    uTotal = np.zeros((N, 1), dtype=np.float64)
    actionStore = np.zeros((N, lenvec, 4), dtype=np.float64)
    hs = np.zeros((N, lenvec, 1), dtype=np.float64)
    Vs = np.zeros((N, lenvec, 1), dtype=np.float64)
    comptimes = np.zeros((N, lenvec), dtype=np.float64)
    steps_taken = np.zeros((N,), dtype=np.int32)

    for cf in chunk_files:
        data = np.load(cf, allow_pickle=False)
        idxs = data["idxs"]

        uOpts[idxs, :, :] = data["uOpts"]
        states[idxs, :, :] = data["states"]
        uTotal[idxs, :] = data["uTotal"]
        actionStore[idxs, :, :] = data["actionStore"]
        hs[idxs, :, :] = data["hs"]
        Vs[idxs, :, :] = data["Vs"]
        comptimes[idxs, :] = data["comptimes"]
        steps_taken[idxs] = data["steps_taken"]

    print("Completed:", N, "episodes")
    print("uTotal mean:", float(np.mean(uTotal)))
    print("uTotal q25/q50/q75:", np.percentile(uTotal, [25, 50, 75]).tolist())

    out_path = os.path.join(cfg.out_dir, cfg.out_mat)
    savemat(out_path, {
        **merge_between(chunk_files, N),
        "uOpts": uOpts,
        "states": states,
        "hs": hs,
        "Vs": Vs,
        "actionStore": actionStore,
        "uTotal": uTotal,
        "comptimes": comptimes,
        "tvec_full": tvec_full,
        "steps_taken": steps_taken,
        "ics": ics,
        **({"meta_params": bank["params"]} if "params" in bank and not cfg.legacy else {}),
        "model_path": np.array([cfg.model_path], dtype=object),
    }, do_compression=True)
    print("Saved:", out_path)
    return out_path
