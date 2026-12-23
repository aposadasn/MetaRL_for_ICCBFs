"""Train one case from a frozen copy of the committed code."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

import yaml

from metarl_iccbf.paper.cases import (
    ROOT,
    Case,
    Paper,
    PaperError,
    check_model,
    compare_model,
    git,
    read_checkpoint,
    uncommitted,
)


def trainer(case: Case):
    """The training function for a case, with every setting passed explicitly."""
    s = dict(case.settings)
    kwargs = {**s, "approx_episode_len": s.pop("episode_len"), "dt": case.task.dt}
    kwargs.pop("episode_len", None)
    family = case.task.family
    if case.network == "transformer" and case.algo != "ppo":
        raise PaperError(f"{case.name}: the transformer is only built for PPO")
    if family == "cc":
        if not case.filter:
            raise PaperError(f"{case.name}: cruise control can't be trained without the filter")
        from metarl_iccbf.cruise_control.training import train as t
        fn = t.train_recurrent if case.algo == "ppo" else t.train_mamba2_sac
        kwargs["model_type"] = case.network
    elif family == "docking":
        from metarl_iccbf.docking.training import train as t
        kwargs.update(adversarial=case.task.adversarial, use_filter=case.filter)
        if case.progress_shaping is not None:
            kwargs["progress_shaping"] = case.progress_shaping
        if case.algo == "ppo":
            fn = {"mamba2": t.train_docking_mamba2, "transformer": t.train_docking_mamba2,
                  "lstm": t.train_docking_lstm, "gru": t.train_docking_gru}[case.network]
            if case.network == "transformer":
                kwargs["model_type"] = "transformer"
        else:
            fn = t.train_docking_sac
            kwargs["model_type"] = case.network
    else:
        from metarl_iccbf.inspection.training.train import train_inspection as fn
        kwargs.update(policy_type={"mamba2": "MAMBA", "lstm": "LSTM", "gru": "GRU", "transformer": "TRANSFORMER"}[case.network],
                      algo=case.algo, adversarial=case.task.adversarial, enableNoise=case.noise,
                      env_type="iccbf" if case.filter else "unfiltered")
        if case.violation_penalty is not None:
            kwargs["violation_penalty"] = case.violation_penalty
    kwargs.update(case.speed or {})
    return fn, kwargs


def run_trainer(case: Case, folder: Path, wandb_project: str | None, **change):
    """Train into `folder`, then check the model really used the case's settings."""
    fn, kwargs = trainer(case)
    kwargs.update(change)
    model, _ = fn(**kwargs, root_log_dir=str(folder.parent), training_name=folder.name, wandb_project=wandb_project)
    config = json.loads(json.dumps(model._config))
    for key in change:  # a quick test changes these on purpose
        config[key] = case.settings.get(key)
    check_model(case, config)
    check_environment(case, model.env)
    lr, start = case.settings["learning_rate"], model._lr_schedule(1.0)
    half = lr if case.settings["lr_type"] == "C" else lr / 2
    if abs(start - lr) > 1e-12 or abs(model._lr_schedule(0.5) - half) > 1e-12:
        raise PaperError(f"{case.name}: the model's learning rate doesn't match paper.yaml")
    return model


def check_environment(case: Case, env) -> None:
    """Stop unless the environments the model really trains in have the case's noise levels and filter."""
    wrong = []
    for name, want in case.environment.items():
        for have in set(env.get_attr(name)):
            same = have == want if isinstance(want, bool) else abs(have - want) <= 1e-3 * abs(want)
            if not same:
                wrong.append(f"{name}: paper.yaml says {want}, the environment has {have}")
    want = (case.speed or {}).get("fast_margin", False)  # not in case.environment: evaluation doesn't use it
    for have in set(env.get_attr("fast_margin")) if case.task.family != "cc" else ():
        if have != want:
            wrong.append(f"fast_margin: paper.yaml says {want}, the environment has {have}")
    if case.task.family == "inspection":  # not in case.environment either, for the same reason
        want = 1.0 if case.violation_penalty is None else case.violation_penalty
        for have in set(env.get_attr("violation_penalty")):
            if have != want:
                wrong.append(f"violation_penalty: paper.yaml says {want}, the environment has {have}")
    if case.task.family == "docking":  # the same
        want = 0.0 if case.progress_shaping is None else case.progress_shaping
        for have in set(env.get_attr("progress_shaping")):
            if have != want:
                wrong.append(f"progress_shaping: paper.yaml says {want}, the environment has {have}")
        if want:
            for have in set(env.get_attr("shaping_gamma")):
                if have != case.settings["gamma"]:
                    wrong.append(f"shaping_gamma: should be the training's gamma {case.settings['gamma']}, it is {have}")
    if wrong:
        raise PaperError(f"{case.name}: the environment doesn't match paper.yaml:\n  " + "\n  ".join(wrong))


def record(case: Case) -> dict:
    """Everything that defines a training. Saved as settings.yaml when it starts."""
    return dict(task=case.task.id, network=case.network, algo=case.algo, noise=case.noise, filter=case.filter,
                environment=case.environment, **({"speed": case.speed} if case.speed else {}),
                **({"violation_penalty": case.violation_penalty} if case.violation_penalty is not None else {}),
                **({"progress_shaping": case.progress_shaping} if case.progress_shaping is not None else {}),
                **case.settings)


def problems(case: Case) -> list[str]:
    """Why a finished or interrupted run isn't the one paper.yaml describes. Empty if all is well."""
    folder, found = case.run_dir, []
    final, best = folder / "final_model.zip", case.checkpoint
    if not case.original:
        if not folder.exists():
            return []
        settings = folder / "settings.yaml"
        if not settings.exists():
            return ["no settings.yaml, so nobody knows how it was trained"]
        saved, now = yaml.safe_load(settings.read_text()), record(case)
        for key in sorted(saved.keys() | now.keys()):
            if saved.get(key) != now.get(key):
                found.append(f"{key}: paper.yaml says {now.get(key)}, it was trained with {saved.get(key)}")
        if final.exists() and not best.exists():
            found.append("best_model.zip is missing")
    for path in (best, final, case.progress_file):
        if not path.exists():
            continue
        try:
            config, progress = read_checkpoint(path)
        except (zipfile.BadZipFile, KeyError, ValueError):
            found.append(f"{path.name} is damaged")
            continue
        found += [f"{path.name}: {w}" for w in compare_model(case, config)[0]]
        if path == final and case.planned_steps and progress["num_timesteps"] != case.planned_steps:
            found.append(f"trained for {progress['num_timesteps']:,} steps, not {case.planned_steps:,}")
    return found


def require_match(case: Case) -> None:
    if wrong := problems(case):
        raise PaperError(f"{case.name}: {case.run_dir.relative_to(ROOT)} doesn't match paper.yaml:\n  "
                         + "\n  ".join(wrong) + "\n  Correct paper.yaml, or train it again with --restart.")


def require_committed(case: Case, commit: str) -> None:
    """The training reads paper.yaml from the commit, so what we record must be the same."""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        f.write(git("show", f"{commit}:configs/paper.yaml"))
        f.flush()
        committed = Paper(Path(f.name)).cases.get(case.name)
    if committed is None or record(committed) != record(case):
        raise PaperError(f"{case.name} in configs/paper.yaml changed since commit {commit[:7]}. "
                         f"Commit it and start again.")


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


def progress(case: Case) -> float:
    """How much of the training is done, from 0 to 1, according to the last save."""
    if state(case) == "trained":
        return 1.0
    if not case.progress_file.exists():
        return 0.0
    steps = read_checkpoint(case.progress_file)[1]["num_timesteps"]
    return steps / (case.settings["total_episodes"] * case.settings["episode_len"])


def is_running(pid: int, case: Case) -> bool:
    """Is this process still one of ours? Process numbers get reused."""
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return False
    return "metarl_iccbf.paper" in " ".join(command) and case.name in command


def stop(case: Case) -> None:
    if state(case) != "training":
        raise PaperError(f"{case.name} isn't training on this machine")
    info = case.run_dir / "run.json"
    d = json.loads(info.read_text())
    info.write_text(json.dumps({**d, "stopped": time.time()}, indent=2))  # so a running `auto` leaves it alone
    for pid in d["pids"]:
        if is_running(pid, case):
            os.kill(pid, signal.SIGTERM)
    print(f"{case.name}: stopped at about {progress(case):.0%}")


def environment(gpu: str | None, code: Path) -> dict[str, str]:
    env = dict(os.environ, METARL_ROOT=str(ROOT), PYTHONPATH=str(code / "src"), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def worker(env: dict, *args: str, log: Path, info: Path | None = None) -> int:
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


def train_quick(case: Case, gpu: str | None) -> None:
    """A minute-long test of a case: W&B offline, two environments, one learning step."""
    if case.waiting_for or case.unknown:
        check_ready(case)
    folder = ROOT / "outputs" / "paper_quick" / case.name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    log = folder / "train.log"
    print(f"{case.name}: quick test (log: {log.relative_to(ROOT)})", flush=True)
    env = environment(gpu, ROOT)
    env.update(WANDB_MODE="offline", WANDB_DIR=str(folder))  # tests the logging, uploads nothing
    if worker(env, "quick", case.name, "--folder", str(folder), log=log):
        raise PaperError(f"{case.name}: the quick test failed:\n  {last_lines(log)}")
    print(f"{case.name}: quick test passed")


def continue_training(case: Case, gpu: str | None = None) -> None:
    """Continue an interrupted run with its own copy of the code, in the same folder and W&B run."""
    now = state(case)
    if now != "stopped early":
        raise PaperError(f"{case.name} can't be continued: {now}")
    require_match(case)
    if not case.progress_file.exists():
        raise PaperError(f"{case.name} stopped before its first save. Use --restart to start again.")
    info = case.run_dir / "run.json"
    d = json.loads(info.read_text())
    env = environment(gpu, case.run_dir / "code")
    if d["wandb"]:
        env.update(WANDB_RUN_ID=d["wandb_id"], WANDB_RESUME="allow", WANDB_DIR=str(case.run_dir))
    d.update(pids=[os.getpid()], gpu=env.get("CUDA_VISIBLE_DEVICES"),
             continued=d.get("continued", []) + [f"{datetime.now():%Y-%m-%d %H:%M:%S}"])
    info.write_text(json.dumps(d, indent=2))
    print(f"{case.name}: continuing from {progress(case):.0%}", flush=True)
    run_training(case, case.run_dir, env, d["wandb"])


def run_training(case: Case, folder: Path, env: dict, wandb: bool) -> None:
    log = folder / "train.log"
    print(f"  follow it: tail -f {log.relative_to(ROOT)}", flush=True)
    if worker(env, "train", case.name, "--folder", str(folder), *(["--wandb"] if wandb else []),
              log=log, info=folder / "run.json"):
        raise PaperError(f"{case.name}: training failed:\n  {last_lines(log)}")
    print(f"{case.name}: trained")


def copy_code(commit: str, folder: Path) -> None:
    """Put src/ and configs/ as they were at a commit in a new folder."""
    folder.mkdir()
    archive = subprocess.Popen(["git", "-C", str(ROOT), "archive", commit, "src", "configs"], stdout=subprocess.PIPE)
    unpacked = subprocess.run(["tar", "-x", "-C", str(folder)], check=False, stdin=archive.stdout)
    if archive.wait() or unpacked.returncode:
        raise PaperError(f"couldn't copy the code into {folder}")


def train(case: Case, gpu: str | None = None, wandb: bool = True, restart: bool = False,
          commit: str | None = None) -> None:
    check_ready(case)
    now = state(case)
    if now == "trained":
        if not problems(case):
            raise PaperError(f"{case.name} is already trained, and matches paper.yaml: {case.run_dir.relative_to(ROOT)}")
        if not restart:
            require_match(case)
    if now == "training" or now.startswith("started on"):
        raise PaperError(f"{case.name}: {now}")
    if commit is None and uncommitted():  # with a commit given, later edits don't matter
        raise PaperError("commit your changes to src/ and configs/ first, so the run can be traced to a commit")
    commit = commit or git("rev-parse", "HEAD")
    require_committed(case, commit)
    folder = case.run_dir
    if folder.exists():
        if not restart:
            raise PaperError(f"{case.name} {now}: {folder.relative_to(ROOT)} exists. "
                             f"Use --continue to carry on, or --restart to set it aside and start again.")
        folder.rename(folder.with_name(f"{folder.name}_old_{datetime.now():%Y%m%d_%H%M%S}"))
    folder.mkdir(parents=True)

    code, log = folder / "code", folder / "train.log"
    copy_code(commit, code)

    env = environment(gpu, code)
    (folder / "run.json").write_text(json.dumps({
        "case": case.name, "commit": commit, "started": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "host": socket.gethostname(),
        "pids": [os.getpid()], "gpu": env.get("CUDA_VISIBLE_DEVICES"), "wandb": wandb,
        "wandb_id": f"{case.name}-{datetime.now():%Y%m%d%H%M}"}, indent=2))
    (folder / "settings.yaml").write_text(yaml.safe_dump(record(case), sort_keys=False))
    if wandb:
        env["WANDB_RUN_ID"] = json.loads((folder / "run.json").read_text())["wandb_id"]
        env["WANDB_DIR"] = str(folder)

    print(f"{case.name}: checking that the settings reach the model...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        if worker(env, "check", case.name, "--folder", str(Path(tmp) / "check"), log=log):
            raise PaperError(f"{case.name}: the check failed:\n  {last_lines(log)}")
    print(f"{case.name}: training on commit {commit[:7]}", flush=True)
    run_training(case, folder, env, wandb)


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
            change = {"learning_starts": s["chunk_len"], "gradient_steps": 1, "batch_size": 2}
            steps = 4 * s["chunk_len"]
        else:
            steps = 2 * s["n_steps"]  # one rollout from each of the two environments
        model = run_trainer(case, a.folder, paper.wandb_project, num_env=2,
                            total_episodes=-(-steps // s["episode_len"]), **change)
        if model._n_updates < 1:
            raise PaperError(f"{case.name}: the quick test never reached a learning step")
        if not (a.folder / "best_model.zip").exists():  # SAC stops before its first evaluation
            model.save(a.folder / "best_model.zip")
        print(f"{model.num_timesteps} steps, {model._n_updates} updates")
    else:
        run_trainer(case, a.folder, paper.wandb_project if a.wandb else None)


if __name__ == "__main__":
    main()
