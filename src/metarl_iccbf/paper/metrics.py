"""The paper's metrics (Sec. IV.D), computed from an evaluation's episode data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from metarl_iccbf.paper.cases import Task

FIELDS = {
    "cc": ["hs", "steps_taken", "uOpts"],
    "docking": ["hs", "steps_taken", "uOptmag", "m_vec", "docked"],
    "inspection": ["states", "steps_taken", "u_safe", "m_vec", "h_sun", "num_inspected", "R_C_vec", "R_D_vec", "R_MAX_vec"],
}


def episode_metrics(task: Task, mat: Path) -> dict[str, np.ndarray]:
    """One value per episode.

    safe                  no barrier went negative at any step
    fuel                  whole episode
    fuel_until_violation  stops at the first violation; the paper's original plots
                          used this for cruise control and inspection
    """
    d = loadmat(mat, variable_names=FIELDS[task.family])
    missing = [k for k in FIELDS[task.family] if k not in d]
    if missing:
        raise ValueError(f"{mat} has no {', '.join(missing)}")
    steps = d["steps_taken"].reshape(-1).astype(int)
    n = steps.size
    out: dict[str, np.ndarray] = {}

    if task.family == "cc":
        h = d["hs"].reshape(n, -1)
        rate = np.abs(d["uOpts"].reshape(n, h.shape[1], -1)).sum(axis=2)
    elif task.family == "docking":
        h = d["hs"].reshape(n, -1)
        rate = d["uOptmag"].reshape(n, -1) / d["m_vec"].reshape(n, 1) * 1000.0  # km/s^2 to m/s^2
        out["complete"] = d["docked"].reshape(-1).astype(float) * 100.0
    else:
        distance = np.linalg.norm(d["states"][:, :, :3], axis=2)
        keep_out = distance - (d["R_C_vec"] + d["R_D_vec"]).reshape(n, 1)
        keep_in = d["R_MAX_vec"].reshape(n, 1) - distance
        sun = d["h_sun"].reshape(n, -1)
        h = np.minimum(np.minimum(keep_out, keep_in), sun)
        rate = np.linalg.norm(d["u_safe"], axis=2) / d["m_vec"].reshape(n, 1)
        seen = d["num_inspected"].reshape(n, -1)[np.arange(n), steps - 1]  # out of 100 points
        out["complete"] = seen
        out["full_coverage"] = (seen >= 100.0) * 100.0

    took = np.arange(h.shape[1])[None, :] < steps[:, None]
    if not np.isfinite(h[took]).all():
        raise ValueError(f"{mat} has missing barrier values")
    bad = (h < 0) & took
    first = np.where(bad.any(axis=1), bad.argmax(axis=1) + 1, steps)
    out["safe"] = ~bad.any(axis=1) * 100.0
    out["fuel"] = (rate * took).sum(axis=1) * task.dt
    out["fuel_until_violation"] = (rate * (np.arange(h.shape[1])[None, :] < first[:, None])).sum(axis=1) * task.dt
    return out


def spread(x: np.ndarray) -> dict[str, float]:
    q = np.percentile(x, [25, 50, 75])
    return dict(mean=float(x.mean()), std=float(x.std()), q1=float(q[0]), q2=float(q[1]), q3=float(q[2]))


def summarize(task: Task, mat: Path) -> dict:
    m = episode_metrics(task, mat)
    return dict(
        episodes=int(m["safe"].size),
        fuel={**spread(m["fuel"]), "unit": task.fuel_unit},
        fuel_until_violation={**spread(m["fuel_until_violation"]), "unit": task.fuel_unit},
        safe_pct=float(m["safe"].mean()),
        completion_pct=float(m["complete"].mean()) if "complete" in m else None,
        full_coverage_pct=float(m["full_coverage"].mean()) if "full_coverage" in m else None,
    )
