"""Train one case from a frozen copy of the committed code."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from metarl_iccbf.paper.cases import ROOT, Case, Paper, PaperError, check_model, git, uncommitted


def trainer(case: Case):
    """The training function for a case, with every setting passed explicitly."""
    s = dict(case.settings)
    kwargs = {**s, "approx_episode_len": s.pop("episode_len"), "dt": case.task.dt}
    kwargs.pop("episode_len", None)
    family = case.task.family
    if family == "cc":
        from metarl_iccbf.cruise_control.training import train as t
        fn = t.train_recurrent if case.algo == "ppo" else t.train_mamba2_sac
        kwargs["model_type"] = case.network
    elif family == "docking":
        from metarl_iccbf.docking.training import train as t
        kwargs["adversarial"] = case.task.adversarial
        if case.algo == "ppo":
            fn = {"mamba2": t.train_docking_mamba2, "lstm": t.train_docking_lstm, "gru": t.train_docking_gru}[case.network]
        else:
            fn = t.train_docking_sac
            kwargs["model_type"] = case.network
    else:
        from metarl_iccbf.inspection.training.train import train_inspection as fn
        kwargs.update(policy_type={"mamba2": "MAMBA", "lstm": "LSTM", "gru": "GRU"}[case.network],
                      algo=case.algo, adversarial=case.task.adversarial, enableNoise=case.noise)
    return fn, kwargs


def run_trainer(case: Case, folder: Path, wandb_project: Optional[str], **change):
    """Train into `folder`, then check the model really used the case's settings."""
    fn, kwargs = trainer(case)
    kwargs.update(change)
    model, _ = fn(**kwargs, root_log_dir=str(folder.parent), training_name=folder.name, wandb_project=wandb_project)
    config = json.loads(json.dumps(model._config))
    for key in change:  # a quick test changes these on purpose
        config[key] = case.settings.get(key)
    check_model(case, config)
    lr, start = case.settings["learning_rate"], model._lr_schedule(1.0)
    half = lr if case.settings["lr_type"] == "C" else lr / 2
    if abs(start - lr) > 1e-12 or abs(model._lr_schedule(0.5) - half) > 1e-12:
        raise PaperError(f"{case.name}: the model's learning rate doesn't match paper.yaml")
    return model


def check_ready(case: Case) -> None:
    if case.waiting_for:
        raise PaperError(f"{case.name} can't run yet: it needs {case.waiting_for}")
    if case.unknown:
        raise PaperError(f"{case.name} can't be trained: nobody recorded {', '.join(case.unknown)}")
    if case.original:
        raise PaperError(f"{case.name} is one of the paper's original models. To train it again, add a new "
                         f"case to configs/paper.yaml so the original folder isn't replaced.")


def state(case: Case) -> str:
    """trained, training, stopped early, or not trained."""
    if (case.run_dir / "final_model.zip").exists() or (case.original and case.checkpoint.exists()):
        return "trained"
    info = case.run_dir / "run.json"
    if not info.exists():
        return "not trained"
    d = json.loads(info.read_text())
    if d["host"] != socket.gethostname():
        return f"started on {d['host']}"
    return "training" if any(is_running(p, case) for p in d["pids"]) else "stopped early"


def is_running(pid: int, case: Case) -> bool:
    """Is this process still one of ours? Process numbers get reused."""
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return False
    return "metarl_iccbf.paper" in " ".join(command) and case.name in command


def environment(gpu: Optional[str], code: Path) -> dict[str, str]:
    env = dict(os.environ, METARL_ROOT=str(ROOT), PYTHONPATH=str(code / "src"), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def worker(env: dict, *args: str, log: Path, info: Optional[Path] = None) -> int:
    with log.open("a") as f:
        process = subprocess.Popen([sys.executable, "-m", "metarl_iccbf.paper.train", *args], cwd=ROOT, env=env,
                                   stdout=f, stderr=subprocess.STDOUT)
        if info:  # remember the training process: it can outlive this one
            d = json.loads(info.read_text())
            info.write_text(json.dumps({**d, "pids": [os.getpid(), process.pid]}, indent=2))
        return process.wait()


def last_lines(log: Path, n: int = 6) -> str:
    lines = [x.split("\r")[-1] for x in log.read_text(errors="replace").splitlines()]
    return "\n  ".join(lines[-n:])


def train_quick(case: Case, gpu: Optional[str]) -> None:
    """A minute-long test of a case: no W&B, two environments, one learning step."""
    if case.waiting_for or case.unknown:
        check_ready(case)
    folder = ROOT / "outputs" / "paper_quick" / case.name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    log = folder / "train.log"
    print(f"{case.name}: quick test (log: {log.relative_to(ROOT)})", flush=True)
    if worker(environment(gpu, ROOT), "quick", case.name, "--folder", str(folder), log=log):
        raise PaperError(f"{case.name}: the quick test failed:\n  {last_lines(log)}")
    print(f"{case.name}: quick test passed")


def train(case: Case, gpu: Optional[str] = None, wandb: bool = True, restart: bool = False,
          commit: Optional[str] = None) -> None:
    check_ready(case)
    now = state(case)
    if now == "trained":
        raise PaperError(f"{case.name} is already trained: {case.run_dir.relative_to(ROOT)}")
    if now == "training" or now.startswith("started on"):
        raise PaperError(f"{case.name}: {now}")
    if uncommitted():
        raise PaperError("commit your changes to src/ and configs/ first, so the run can be traced to a commit")
    folder = case.run_dir
    if folder.exists():
        if not restart:
            raise PaperError(f"{case.name} {now}: {folder.relative_to(ROOT)} exists. "
                             f"Use --restart to set it aside and start again.")
        folder.rename(folder.with_name(f"{folder.name}_old_{datetime.now():%Y%m%d_%H%M%S}"))
    folder.mkdir(parents=True)

    commit = commit or git("rev-parse", "HEAD")
    code, log = folder / "code", folder / "train.log"
    code.mkdir()
    archive = subprocess.Popen(["git", "-C", str(ROOT), "archive", commit, "src", "configs"], stdout=subprocess.PIPE)
    unpacked = subprocess.run(["tar", "-x", "-C", str(code)], stdin=archive.stdout)
    if archive.wait() or unpacked.returncode:
        raise PaperError("couldn't copy the code into the run folder")

    env = environment(gpu, code)
    (folder / "run.json").write_text(json.dumps(dict(
        case=case.name, commit=commit, started=f"{datetime.now():%Y-%m-%d %H:%M:%S}", host=socket.gethostname(),
        pids=[os.getpid()], gpu=env.get("CUDA_VISIBLE_DEVICES"), wandb=wandb), indent=2))
    (folder / "settings.yaml").write_text(yaml.safe_dump(dict(
        task=case.task.id, network=case.network, algo=case.algo, noise=case.noise, filter=case.filter,
        **case.settings), sort_keys=False))
    if wandb:
        env["WANDB_RUN_ID"] = f"{case.name}-{datetime.now():%Y%m%d%H%M}"
        env["WANDB_DIR"] = str(folder)

    print(f"{case.name}: checking that the settings reach the model...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        if worker(env, "check", case.name, "--folder", str(Path(tmp) / "check"), log=log):
            raise PaperError(f"{case.name}: the check failed:\n  {last_lines(log)}")
    print(f"{case.name}: training on commit {commit[:7]}\n  follow it: tail -f {log.relative_to(ROOT)}", flush=True)
    if worker(env, "train", case.name, "--folder", str(folder), *(["--wandb"] if wandb else []),
              log=log, info=folder / "run.json"):
        raise PaperError(f"{case.name}: training failed:\n  {last_lines(log)}")
    print(f"{case.name}: trained")


def main() -> None:
    """Runs inside the frozen copy of the code; started by train() above."""
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "quick", "train"])
    p.add_argument("case")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    paper = Paper()
    case = paper[a.case]
    if a.mode == "check":
        run_trainer(case, a.folder, None, num_env=2, total_episodes=0)
    elif a.mode == "quick":
        s, change = case.settings, {}
        if case.algo == "sac":
            change = dict(learning_starts=s["chunk_len"], gradient_steps=1, batch_size=2)
            steps = 4 * s["chunk_len"]
        else:
            steps = 2 * s["n_steps"]  # one rollout from each of the two environments
        model = run_trainer(case, a.folder, None, num_env=2, total_episodes=-(-steps // s["episode_len"]), **change)
        if model._n_updates < 1:
            raise PaperError(f"{case.name}: the quick test never reached a learning step")
        if not (a.folder / "best_model.zip").exists():  # SAC stops before its first evaluation
            model.save(a.folder / "best_model.zip")
        print(f"{model.num_timesteps} steps, {model._n_updates} updates")
    else:
        run_trainer(case, a.folder, paper.wandb_project if a.wandb else None)


if __name__ == "__main__":
    main()
