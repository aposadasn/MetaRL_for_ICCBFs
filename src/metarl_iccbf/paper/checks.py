"""Quick evaluations of a model while it trains, to find out early that something is wrong.

They run apart from the training and only read its saved model, so they can't change or stop it.
Their 200 episodes are drawn like the paper's 5000 but are other episodes, and no model is ever
chosen with them. Results: checks.jsonl in the run folder.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

from metarl_iccbf.paper import train as training
from metarl_iccbf.paper.cases import ROOT, Case, PaperError, read_checkpoint
from metarl_iccbf.paper.evaluate import run_evaluator
from metarl_iccbf.paper.metrics import summarize

EPISODES = 200
SEED = 2026        # the paper's banks use 123
WHEN = (0.02, *(k / 10 for k in range(1, 10)))  # parts of the training after which to check
MIN_SAFE = 80.0    # percent; with the filter on, less than this needs a look


def bank(case: Case) -> Path:
    path = ROOT / "outputs" / "data" / "quick_checks" / f"{case.task.family}_{EPISODES}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        new = path.with_name(f"{path.stem}_{os.getpid()}.npz")
        if case.task.family == "cc":
            from metarl_iccbf.cruise_control.make_bank import make_cruise_control_episode_bank
            make_cruise_control_episode_bank(N=EPISODES, seed=SEED, out_path=str(new), save_csv=False)
        elif case.task.family == "docking":
            from metarl_iccbf.docking.make_bank import make_docking_episode_bank
            make_docking_episode_bank(N=EPISODES, seed=SEED, out_path=str(new))
        else:
            from metarl_iccbf.inspection.make_bank import make_inspection_episode_bank
            make_inspection_episode_bank(N=EPISODES, seed=SEED, out_path=str(new))
        new.replace(path)
    return path


def history(case: Case) -> list[dict]:
    path = case.run_dir / "checks.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def save(case: Case, **result) -> dict:
    result = {"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", **result}
    with (case.run_dir / "checks.jsonl").open("a") as f:
        f.write(json.dumps(result) + "\n")
    return result


def is_due(case: Case) -> bool:
    """Has the training passed another tenth since the last check?"""
    if training.state(case) != "training" or not case.checkpoint.exists():
        return False
    now = training.progress(case)
    last = max((c["at"] for c in history(case)), default=0.0)
    return any(last < part <= now for part in WHEN)


def doubts(case: Case, summary: dict) -> list[str]:
    """Signs of a fault. Being unsafe without the filter isn't one: that is what reviewer Q2 asks about."""
    found = []
    if case.filter and summary["safe_pct"] < MIN_SAFE:
        found.append(f"only {summary['safe_pct']:.0f}% of the episodes were safe, with the filter on")
    if summary["fuel"]["mean"] < 1e-6:
        found.append("it never uses its thrusters")
    return found


def copy_model(case: Case, to: Path) -> dict:
    """The training may be writing the file right now, so make sure the copy is whole."""
    for _ in range(10):
        shutil.copyfile(case.checkpoint, to)
        try:
            with zipfile.ZipFile(to) as z:
                if z.testzip() is None:
                    return read_checkpoint(to)[1]
        except (zipfile.BadZipFile, KeyError, ValueError):
            pass
        time.sleep(3)
    raise PaperError(f"{case.checkpoint.relative_to(ROOT)} is damaged")


def check(case: Case, workers: int) -> dict:
    """Evaluate the best model saved so far on the quick episodes."""
    if case.original:
        raise PaperError(f"{case.name} is one of the paper's original models; use ./run eval")
    if not case.checkpoint.exists():
        raise PaperError(f"{case.name} has no saved model yet")
    at = training.progress(case)
    try:
        training.require_match(case)
        with tempfile.TemporaryDirectory(dir=case.run_dir, prefix="check_") as folder:
            model = Path(folder) / "model.zip"
            steps = copy_model(case, model).get("num_timesteps")
            run_evaluator(case, model, bank(case), Path(folder), workers)
            s = summarize(case.task, Path(folder) / "episodes.mat")
        if s["episodes"] != EPISODES:
            raise PaperError(f"got {s['episodes']} episodes, expected {EPISODES}")
    except Exception as e:
        save(case, at=at, error=f"{type(e).__name__}: {e}")
        raise
    return save(case, at=at, model_steps=steps, doubts=doubts(case, s), **s)


def describe(c: dict) -> str:
    if "error" in c:
        return f"{c['at']:4.0%}  CHECK FAILED: {c['error']}"
    text = f"{c['at']:4.0%}  safe {c['safe_pct']:.0f}%"
    if c["completion_pct"] is not None:
        text += f", completion {c['completion_pct']:.0f}%"
    text += f", fuel {c['fuel']['mean']:.3g} {c['fuel']['unit']} (model from step {c['model_steps']:,})"
    return text + "".join(f"\n      LOOK AT THIS: {d}" for d in c["doubts"])
