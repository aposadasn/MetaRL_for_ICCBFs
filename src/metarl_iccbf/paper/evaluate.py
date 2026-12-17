"""Evaluate one case on the paper's episode bank."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

from metarl_iccbf.paper.cases import (
    ROOT,
    Case,
    Paper,
    PaperError,
    check_model,
    git,
    read_checkpoint,
    uncommitted,
)
from metarl_iccbf.paper.metrics import summarize
from metarl_iccbf.paper.train import require_match, state

# Length of the bank's per-episode arrays comes from its initial states.
STATES = {"cc": "init_states", "docking": "x0s", "inspection": "x0s"}


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_bank(case: Case, expected: int) -> dict[str, np.ndarray]:
    path = case.task.bank
    if not path.exists():
        raise PaperError(f"the episode bank is missing: {path.relative_to(ROOT)}")
    with np.load(path, allow_pickle=True) as d:
        bank = {k: d[k] for k in d.files}
    n = len(bank[STATES[case.task.family]])
    if n != expected:
        raise PaperError(f"{path.relative_to(ROOT)} has {n} episodes, the paper uses {expected}")
    return bank


def is_evaluated(case: Case) -> bool:
    """Is there a full evaluation of the model that is in the run folder now?"""
    path = case.result_dir / "summary.json"
    return (path.exists() and case.checkpoint.exists()
            and json.loads(path.read_text())["model_sha256"] == file_hash(case.checkpoint))


def _lock_file(case: Case) -> Path:
    return case.result_dir.with_name(f"{case.name}.lock")


def is_being_evaluated(case: Case) -> bool:
    if not _lock_file(case).exists():
        return False
    with _lock_file(case).open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return True
    return False


@contextmanager
def only_one(case: Case):
    """Two evaluations of a case would overwrite each other. The lock goes away with the process."""
    _lock_file(case).parent.mkdir(parents=True, exist_ok=True)
    with _lock_file(case).open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise PaperError(f"{case.name} is already being evaluated")
        yield


def run_evaluator(case: Case, model: Path, bank: Path, out: Path, workers: int, legacy: bool = False) -> None:
    """Run every episode of a bank and save episodes.mat in `out`.

    The evaluation stops if its environment doesn't have the noise and filter that paper.yaml says.
    """
    policy = {"mamba2": "MAMBA", "lstm": "LSTM", "gru": "GRU"}[case.network]
    device = "cuda" if case.network == "mamba2" else "cpu"
    common = {"ics_path": str(bank), "model_path": str(model), "policy_type": policy, "algo": case.algo, "device": device,
                  "dt": case.task.dt, "TOF": case.task.tof, "n_workers": workers, "n_chunks": max(32, workers),
                  "out_dir": str(out), "out_mat": "episodes.mat", "expected": case.environment, "legacy": legacy}
    if case.task.family == "cc":
        from metarl_iccbf.cruise_control.evaluation import eval_parallel as e
        cfg = e.EvalConfig(**common)
    elif case.task.family == "docking":
        from metarl_iccbf.docking.evaluation import eval_parallel as e
        cfg = e.EvalConfig(**common, adversarial=case.task.adversarial, use_filter=case.filter)
    else:
        from metarl_iccbf.inspection.evaluation import eval_parallel as e
        cfg = e.EvalConfig(**common, enable_param_randomisation=True, enableNoise=case.noise,
                           adversarial=case.task.adversarial, use_filter=case.filter)
    e.evaluate_parallel(cfg)


def evaluate(paper: Paper, case: Case, *args, **kwargs) -> dict:
    with only_one(case):
        return _evaluate(paper, case, *args, **kwargs)


def _evaluate(paper: Paper, case: Case, workers: int = 8, episodes: int | None = None, force: bool = False,
              quick_model: bool = False) -> dict:
    """Evaluate a case and save episodes.mat and summary.json.

    `episodes` runs only the first N episodes. That goes in a separate folder the report never reads.
    """
    if case.waiting_for:
        raise PaperError(f"{case.name} can't run yet: it needs {case.waiting_for}")
    if quick_model:
        if not episodes:
            raise PaperError("--quick-model only works together with --episodes")
        case = Case(**{**case.__dict__, "original": False,
                       "task": case.task.__class__(**{**case.task.__dict__, "runs": ROOT / "outputs" / "paper_quick"}),
                       "run": case.name})
    if not case.checkpoint.exists():
        raise PaperError(f"{case.name} has no model: expected {case.checkpoint.relative_to(ROOT)}")
    if not quick_model and (now := state(case)) != "trained":
        raise PaperError(f"{case.name} hasn't finished training: {now}")
    if not quick_model:
        require_match(case)
    out = ROOT / "outputs" / "paper_quick" / f"{case.name}_eval" if episodes else case.result_dir
    if not episodes and is_evaluated(case) and not force:
        raise PaperError(f"{case.name} is already evaluated. Use --force to replace the result.")

    config, progress = read_checkpoint(case.checkpoint)
    if not quick_model:  # a quick test model changes a few settings on purpose
        for line in check_model(case, config):
            print(f"  not recorded in paper.yaml, from the model: {line}")
    bank = load_bank(case, paper.episodes_per_bank)

    # Work in a temporary folder, so a stopped evaluation never looks finished.
    work = out.with_name(out.name + "_unfinished")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    bank_path = case.task.bank
    if episodes:
        bank_path = work / "bank.npz"
        full = paper.episodes_per_bank
        np.savez(bank_path, **{k: v[:episodes] if v.shape[:1] == (full,) else v for k, v in bank.items()})

    # `auto` evaluates with a frozen copy of the code, and says which commit that is.
    frozen = os.environ.get("METARL_COMMIT")
    commit, changed = (frozen, False) if frozen else (git("rev-parse", "HEAD"), bool(uncommitted()))
    print(f"{case.name}: evaluating {episodes or paper.episodes_per_bank} episodes", flush=True)
    run_evaluator(case, case.checkpoint, bank_path, work, workers)
    shutil.rmtree(work / "_chunks_tmp", ignore_errors=True)
    summary = dict(case=case.name, **summarize(case.task, work / "episodes.mat"),
                   noise=case.noise, filter=case.filter,
                   model=str(case.checkpoint.relative_to(ROOT)), model_sha256=file_hash(case.checkpoint),
                   model_steps=progress.get("num_timesteps"), model_settings={k: v for k, v in config.items() if not k.endswith("_space")},
                   bank=str(case.task.bank.relative_to(ROOT)), bank_sha256=file_hash(case.task.bank),
                   commit=commit, uncommitted_changes=changed, evaluated=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
    expected = episodes or paper.episodes_per_bank
    if summary["episodes"] != expected:
        raise PaperError(f"{case.name}: got {summary['episodes']} episodes, expected {expected}")
    (work / "summary.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(out, ignore_errors=True)
    work.rename(out)
    print(one_line(summary))
    print(f"  saved in {out.relative_to(ROOT)}")
    return summary


def result_of(case: Case) -> str:
    return one_line(json.loads((case.result_dir / "summary.json").read_text()))


def one_line(s: dict) -> str:
    f = s["fuel"]
    done = "" if s["completion_pct"] is None else f", completion {s['completion_pct']:.1f}%"
    return f"{s['case']}: fuel {f['mean']:.3g} ± {f['std']:.3g} {f['unit']}, safe {s['safe_pct']:.1f}%{done}"
