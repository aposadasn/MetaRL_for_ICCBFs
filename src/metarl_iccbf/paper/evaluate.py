"""Evaluate one case on the paper's episode bank."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import shutil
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


def run_evaluator(case: Case, bank: Path, out: Path, workers: int) -> None:
    if not case.filter:
        raise PaperError(f"{case.name}: the evaluators can't run a model without the filter yet")
    policy = {"mamba2": "MAMBA", "lstm": "LSTM", "gru": "GRU"}[case.network]
    device = "cuda" if case.network == "mamba2" else "cpu"
    common = dict(ics_path=str(bank), model_path=str(case.checkpoint), policy_type=policy, algo=case.algo,
                  dt=case.task.dt, TOF=case.task.tof, n_workers=workers, n_chunks=max(32, workers),
                  out_dir=str(out), out_mat="episodes.mat")
    if case.task.family == "cc":
        from metarl_iccbf.cruise_control.evaluation import eval_parallel as e
        cfg = e.EvalConfig(**common, device=device)
    elif case.task.family == "docking":
        from metarl_iccbf.docking.evaluation import eval_parallel as e
        cfg = e.EvalConfig(**common, adversarial=case.task.adversarial)  # always uses the GPU
    else:
        from metarl_iccbf.inspection.evaluation import eval_parallel as e
        cfg = e.EvalConfig(**common, device=device, enable_param_randomisation=True, enableNoise=case.noise,
                         adversarial=case.task.adversarial)
    # The evaluator restarts crashed workers forever, so check first that one can start.
    test = mp.get_context("spawn").Process(target=e._init_worker, args=(None, cfg))
    test.start()
    test.join()
    if test.exitcode:
        raise PaperError(f"{case.name}: the evaluation can't start, see the error above")
    e.evaluate_parallel(cfg)


def evaluate(paper: Paper, case: Case, workers: int = 8, episodes: int | None = None, force: bool = False,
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
    if not episodes and (out / "summary.json").exists() and not force:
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

    commit, changed = git("rev-parse", "HEAD"), bool(uncommitted())
    print(f"{case.name}: evaluating {episodes or paper.episodes_per_bank} episodes", flush=True)
    run_evaluator(case, bank_path, work, workers)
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


def one_line(s: dict) -> str:
    f = s["fuel"]
    done = "" if s["completion_pct"] is None else f", completion {s['completion_pct']:.1f}%"
    return f"{s['case']}: fuel {f['mean']:.3g} ± {f['std']:.3g} {f['unit']}, safe {s['safe_pct']:.1f}%{done}"
