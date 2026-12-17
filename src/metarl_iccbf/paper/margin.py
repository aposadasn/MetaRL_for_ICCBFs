"""Reviewer Q6, Table 9: the same models and episodes with and without the inter-sample margin."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from metarl_iccbf.paper.cases import RESULTS, ROOT, Case, Paper, PaperError
from metarl_iccbf.paper.evaluate import (
    evaluate,
    is_evaluated,
    load_bank,
    quick_folder,
    result_folder,
)
from metarl_iccbf.paper.metrics import episode_metrics
from metarl_iccbf.paper.train import state

# Each barrier's name and unit, in the order the environments record them.
BARRIERS = {"cc": [("distance", "m")], "docking": [("approach cone", "")],
            "inspection": [("keep-out", "m"), ("keep-in", "m"), ("Sun", "deg")]}


def per_episode(case: Case, mat: Path, bank: dict) -> dict[str, np.ndarray]:
    """One value (or one per barrier) for every episode of an evaluation made with record_intersample.

    between       lowest value of each barrier, from the first update to the end of the episode
    violated      a barrier was negative at some moment
    only_between  ... but never at an update, so a check at the updates can't see it
    """
    task = case.task
    d = loadmat(mat, variable_names=["h_between", "left_box", "steps_taken", "states"])
    if "h_between" not in d:
        raise PaperError(f"{mat} wasn't recorded between the updates")
    steps = d["steps_taken"].reshape(-1).astype(int)
    n = steps.size
    h = d["h_between"].reshape(n, -1, len(BARRIERS[task.family]))
    if task.family == "docking":
        h = h / 100.0  # the environment's barrier is 100 times the paper's
    took = np.arange(h.shape[1])[None, :] < steps[:, None]
    if not np.isfinite(h[took]).all():
        raise PaperError(f"{mat} has missing barrier values")
    between = np.where(took[:, :, None], h, np.inf).min(axis=1)
    m = episode_metrics(task, mat)
    violated = (between < 0).any(axis=1)
    speeds = speed(case, d["states"].reshape(n, h.shape[1], -1), bank, n)
    return dict(between=between, violated=violated, only_between=violated & (m["safe"] == 100.0), safe=m["safe"] == 100.0,
                fuel=m["fuel"], fuel_until_violation=m["fuel_until_violation"],
                left_box=(d["left_box"].reshape(n, -1) * took).sum(axis=1) / steps,
                peak_speed=np.where(took, speeds, 0.0).max(axis=1), mean_thrust=m["fuel"] / (steps * task.dt))


def speed(case: Case, states: np.ndarray, bank: dict, n: int) -> np.ndarray:
    """Speed towards the car in front (cruise control), or relative to the target."""
    if case.task.family == "cc":
        return states[:, :, 1] - bank["meta_params"][:n, 1][:, None]
    first = 2 if case.task.family == "docking" else 3
    return np.linalg.norm(states[:, :, first:first * 2], axis=2)


def share(x: np.ndarray) -> float:
    return float(np.mean(x) * 100.0)


def describe(case: Case, e: dict[str, np.ndarray]) -> dict:
    """Table 9's numbers for one setting of the margin."""
    bad = e["violated"]
    out = dict(episodes=int(bad.size), violated_pct=share(bad), violated_episodes=int(bad.sum()),
               only_between_pct=share(e["only_between"]), only_between_episodes=int(e["only_between"].sum()),
               safe_at_updates_pct=share(e["safe"]), min_h={}, violated_by_barrier={},
               fuel=dict(mean=float(e["fuel"].mean()), std=float(e["fuel"].std()), unit=case.task.fuel_unit),
               fuel_until_violation=dict(mean=float(e["fuel_until_violation"].mean()), std=float(e["fuel_until_violation"].std())),
               periods_outside_the_box_pct=share(e["left_box"]))
    for k, (name, unit) in enumerate(BARRIERS[case.task.family]):
        out["min_h"][name] = dict(value=float(e["between"][:, k].min()), unit=unit)
        out["violated_by_barrier"][name] = int((e["between"][:, k] < 0).sum())
    # Are the violations in the aggressive episodes? 25% of them would be in each quarter by chance.
    for name in ("peak_speed", "mean_thrust"):
        top = e[name] >= np.percentile(e[name], 75)
        out[f"violations_in_top_quarter_{name}_pct"] = share(top[bad]) if bad.any() else None
    return out


def compare(case: Case, on: dict[str, np.ndarray], off: dict[str, np.ndarray]) -> dict:
    """The same episodes with and without the margin."""
    both = ~(on["violated"] | off["violated"] | ~on["safe"] | ~off["safe"])
    extra = on["fuel"] - off["fuel"]
    out = dict(only_with_margin=int((on["violated"] & ~off["violated"]).sum()),
               only_without_margin=int((off["violated"] & ~on["violated"]).sum()),
               in_both=int((on["violated"] & off["violated"]).sum()), never_violated=int(both.sum()))
    if both.any():  # what the margin costs (or saves), where it made no difference to safety
        d = extra[both]
        out["extra_fuel"] = dict(mean=float(d.mean()), std_error=float(d.std() / np.sqrt(d.size)),
                                 percent=float(d.mean() / off["fuel"][both].mean() * 100.0), unit=case.task.fuel_unit)
    return out


def study(paper: Paper, case: Case, folder: Callable[[Case, bool], Path] = result_folder) -> dict:
    """Compare a case's two evaluations."""
    bank = load_bank(case, paper.episodes_per_bank)
    on, off = (per_episode(case, folder(case, m) / "episodes.mat", bank) for m in (True, False))
    return dict(on=describe(case, on), off=describe(case, off), same_episodes=compare(case, on, off))


def comparison_file(case: Case) -> Path:
    return RESULTS / "margin" / case.name / "comparison.json"


def load(case: Case) -> dict | None:
    """The saved comparison, unless the model has changed since."""
    if not (comparison_file(case).exists() and is_evaluated(case, True) and is_evaluated(case, False)):
        return None
    return json.loads(comparison_file(case).read_text())


def run(paper: Paper, cases: list[Case], workers: int, episodes: int | None = None, force: bool = False) -> None:
    """Evaluate each case with and without the margin, then compare. Finished evaluations are kept."""
    for case in cases:
        if state(case) != "trained":
            print(f"{case.name}: skipped, it isn't trained yet")
            continue
        for margin in (True, False):
            if episodes or force or not is_evaluated(case, margin):
                evaluate(paper, case, workers, episodes, force, margin=margin)
        result = study(paper, case, quick_folder if episodes else result_folder)
        print(text(case, result), flush=True)
        if episodes:
            continue
        comparison_file(case).write_text(json.dumps(result, indent=2))
        print(f"  saved in {comparison_file(case).relative_to(ROOT)}")


def text(case: Case, r: dict) -> str:
    lines = [f"\n{case.name} ({r['on']['episodes']} episodes)", f"  {'':48}{'margin on':>14}{'margin off':>14}"]
    def row(name, f):
        lines.append(f"  {name:48}{f(r['on']):>14}{f(r['off']):>14}")
    some = lambda x: "--" if x is None else f"{x:.0f}%"
    row("violated between updates", lambda s: f"{s['violated_pct']:.2f}%")
    row("  and not visible at any update", lambda s: f"{s['only_between_pct']:.2f}%")
    for name, unit in BARRIERS[case.task.family]:
        row(f"lowest h, {name}{f' ({unit})' if unit else ''}", lambda s: f"{s['min_h'][name]['value']:.3g}")
    row(f"fuel ({case.task.fuel_unit})", lambda s: f"{s['fuel']['mean']:.3f} ± {s['fuel']['std']:.2f}")
    row("violations in the fastest quarter of episodes", lambda s: some(s["violations_in_top_quarter_peak_speed_pct"]))
    row("violations in the quarter with the most thrust", lambda s: some(s["violations_in_top_quarter_mean_thrust_pct"]))
    row("periods that leave the box the margin assumes", lambda s: f"{s['periods_outside_the_box_pct']:.1f}%")
    c = r["same_episodes"]
    lines.append(f"  violated only without the margin: {c['only_without_margin']} episodes, only with it: {c['only_with_margin']}, both: {c['in_both']}")
    if "extra_fuel" in c:
        x = c["extra_fuel"]
        lines.append(f"  fuel with the margin minus without, in the {c['never_violated']} episodes without violations: "
                     f"{x['mean']:+.3g} ± {x['std_error']:.1g} {x['unit']} ({x['percent']:+.1f}%)")
    return "\n".join(lines)
