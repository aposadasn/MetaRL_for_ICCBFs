"""Reviewer Q14, Table 10: how long one complete guidance step takes.

Runs real episodes in one process and times the policy, the ICCBF terms, the margin and the QP.
The simulation around them isn't part of a guidance step, so it isn't counted.
"""

from __future__ import annotations

import json
import os
import platform
import tempfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from metarl_iccbf.paper.cases import RESULTS, ROOT, Case, Paper
from metarl_iccbf.paper.evaluate import evaluator, file_hash, load_bank
from metarl_iccbf.paper.train import state

FILE = RESULTS / "timing.json"
WARMUP, TIMED = 200, 2000
PARTS = ["actor", "terms", "margin", "qp"]


class Clock:
    """Adds up the time of each part, step by step. A policy call starts a new step."""

    def __init__(self) -> None:
        self.steps: list[dict[str, float]] = []

    def wrap(self, part: str, f: Callable) -> Callable:
        def timed(*args, **kwargs):
            if part == "actor":
                self.steps.append({})
            start = perf_counter()
            try:
                return f(*args, **kwargs)
            finally:
                now = self.steps[-1]
                now[part] = now.get(part, 0.0) + perf_counter() - start
        return timed


def attach(clock: Clock, case: Case, model: Any, put: Callable[[Any, str, Any], None]) -> None:
    """Time the parts of a guidance step. `whole` covers the terms, the margin and the QP together."""
    def time(owner: Any, name: str, part: str) -> None:
        put(owner, name, clock.wrap(part, getattr(owner, name)))

    time(model, "predict", "actor")
    if not case.filter:
        return
    if case.task.family == "cc":
        from metarl_iccbf.cruise_control.env import RLCBFcontrol as Env
        time(Env, "getICCBFvars", "terms")
        time(Env, "getmargin", "margin")
        time(Env, "qp_optimizationICCBF", "qp")
    elif case.task.family == "docking":
        from metarl_iccbf.docking.barriers import ICCBF
        from metarl_iccbf.docking.env import RLCBFcontrol as Env
        from metarl_iccbf.docking.goal_and_qp import DockingCase
        time(Env, "_filtered_thrust", "whole")
        time(ICCBF, "getmargin", "margin")
        time(DockingCase, "qp_optimizationICCBF", "qp")
    else:
        from metarl_iccbf.inspection.env import InspectionEnv as Env
        from metarl_iccbf.inspection.margin import ICCBFInspectionDA
        time(Env, "getControl", "whole")
        for name in ("getmargin_koz", "getmargin_kiz", "getmargin_sun"):
            time(ICCBFInspectionDA, name, "margin")
        time(Env, "qp_optimizationICCBF", "qp")


def table(steps: list[dict[str, float]], case: Case) -> np.ndarray:
    """Milliseconds, one row per step: the four parts and their total."""
    get = lambda part: np.array([s.get(part, 0.0) for s in steps]) * 1000.0
    ms = {p: get(p) for p in PARTS}
    if case.filter and case.task.family != "cc":
        ms["terms"] = get("whole") - ms["margin"] - ms["qp"]
    parts = np.column_stack([ms[p] for p in PARTS])
    return np.column_stack([parts, parts.sum(axis=1)])


def measure(paper: Paper, case: Case, warmup: int = WARMUP, timed: int = TIMED) -> np.ndarray:
    """Time `timed` steps after `warmup` steps, over as many episodes of the bank as that takes."""
    clock, changed = Clock(), []

    def put(owner: Any, name: str, value: Any) -> None:
        changed.append((owner, name, owner.__dict__.get(name)))
        setattr(owner, name, value)

    load_bank(case, paper.episodes_per_bank)  # stops if it isn't the paper's
    with tempfile.TemporaryDirectory() as folder:
        module, cfg = evaluator(case, case.checkpoint, case.task.bank, Path(folder), 1)
        module._init_worker(None, cfg)
        try:
            attach(clock, case, module._MODEL, put)
            bank, episode = module._load_episode_bank(cfg.ics_path), 0
            while len(clock.steps) < warmup + timed:
                idxs, out = np.array([episode]), str(Path(folder) / "episode.npz")
                module._evaluate_chunk((idxs, bank, out) if case.task.family == "cc" else (idxs, out))
                episode += 1
        finally:
            for owner, name, old in reversed(changed):
                delattr(owner, name) if old is None else setattr(owner, name, old)
    return table(clock.steps[warmup:warmup + timed], case)


def describe(case: Case, ms: np.ndarray) -> dict:
    names = [*PARTS, "total"]
    stats = {"median": np.median(ms, axis=0), "mean": ms.mean(axis=0), "p99": np.percentile(ms, 99, axis=0), "max": ms.max(axis=0)}
    out = {name: {k: float(v[i]) for k, v in stats.items()} for i, name in enumerate(names)}
    period = case.task.dt * 1000.0
    return dict(steps=len(ms), period_ms=period, **out, total_over_period=out["total"]["median"] / period,
                p99_over_period=out["total"]["p99"] / period)


def machine() -> dict:
    import torch
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")), cpu)
    return dict(cpu=cpu, threads=os.cpu_count(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                load_at_start=os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
                threads_per_process=os.environ.get("OMP_NUM_THREADS"))


def load() -> dict:
    return json.loads(FILE.read_text()) if FILE.exists() else {}


def run(paper: Paper, cases: list[Case]) -> None:
    here = machine()
    print(f"Timing on {here['cpu']}, {here['gpu'] or 'no GPU'}")
    if (here["load_at_start"] or 0) > 1.5:
        print(f"Warning: other programs are using the CPU (load {here['load_at_start']:.1f}), so these times will be too long. "
              "Use them for the paper only if nothing else was running.")
    print(f"\n  median ms per step{'':14}" + "".join(f"{x:>9}" for x in ("actor", "terms", "margin", "QP", "total", "99%", "total/T")))
    for case in cases:
        if state(case) != "trained":
            print(f"  {case.name:32}skipped, it isn't trained yet")
            continue
        r = describe(case, measure(paper, case))
        print(f"  {case.name:32}" + "".join(f"{r[p]['median']:9.3f}" for p in [*PARTS, "total"])
              + f"{r['total']['p99']:9.3f}{r['total_over_period']:9.2%}", flush=True)
        saved = load()
        saved[case.name] = dict(r, machine=here, model_sha256=file_hash(case.checkpoint), measured=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
        FILE.parent.mkdir(parents=True, exist_ok=True)
        FILE.write_text(json.dumps(saved, indent=2))
    print(f"\nSaved in {FILE.relative_to(ROOT)}")
