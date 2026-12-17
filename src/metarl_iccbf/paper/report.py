"""Build the paper's tables and figures from the saved evaluations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from metarl_iccbf.paper.cases import NETWORK_LABEL, RESULTS, ROOT, Case, Paper

REPORT = RESULTS / "report"


def load(case: Case) -> Optional[dict]:
    path = case.result_dir / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def sig(x: float, n: int = 3) -> str:
    """n significant digits, keeping trailing zeros: 6.6 -> 6.60."""
    if x == 0:
        return "0.00"
    s = f"{x:#.{n}g}"
    return f"{float(s):.0f}" if "e" in s else s.rstrip(".")


def pct(x: Optional[float]) -> str:
    return "--" if x is None else sig(x)


def bold(text: str, yes: bool) -> str:
    return rf"\mathbf{{{text}}}" if yes else text


def published_text(case: Case) -> str:
    if not case.published:
        return ""
    mean, std, safe, done = case.published
    return f"{mean:g} ± {std:g}, {safe:g}, {'--' if done is None else f'{done:g}'}"


def main_table(paper: Paper) -> tuple[str, str, list[str]]:
    text = [f"{'':14}{'fuel':>16}  {'[Q1, Q2, Q3]':24}{'safe %':>8}{'compl. %':>10}{'full cov. %':>13}   paper says (fuel, safe, compl.)"]
    tex = [r"\begin{tabular}{@{}l l r c c c@{}}", r"\hline",
           r"\textbf{Task} & \textbf{Case} & $\boldsymbol{\mu \pm \sigma}$ & $\boldsymbol{[Q_1,\,Q_2,\,Q_3]}$ & "
           r"\textbf{Safe (\%)} & \textbf{Compl.\ (\%)} \\", r"\hline"]
    missing = []
    for block in paper.tables["main"]:
        cases = [paper[c] for c in block["cases"]]
        found = {c.name: load(c) for c in cases}
        done = [s for s in found.values() if s]
        # Best value per column, compared after rounding so that ties are all bold.
        low = {k: min((float(sig(s["fuel"][k])) for s in done), default=None) for k in ("mean", "q1", "q2", "q3")}
        high = {k: max((float(sig(s[k])) for s in done if s[k] is not None), default=None) for k in ("safe_pct", "completion_pct")}
        text += ["", f"{block['title']} (fuel in {cases[0].task.fuel_unit})"]
        tex.append(rf"\multirow{{{len(cases)}}}{{*}}{{{block['title']}}}")
        for c in cases:
            s = found[c.name]
            if s is None:
                missing.append(c.name)
                text.append(f"  {c.label:12}{'not evaluated':>16}{'':45}        {published_text(c)}")
                tex.append(rf"& {c.label} & \tbd & \tbd & \tbd & \tbd \\")
                continue
            f = s["fuel"]
            best = lambda k: float(sig(f[k])) == low[k]
            top = lambda k: s[k] is not None and float(sig(s[k])) == high[k]
            quartiles = f"[{sig(f['q1'])}, {sig(f['q2'])}, {sig(f['q3'])}]"
            text.append(f"  {c.label:12}{sig(f['mean']) + ' ± ' + sig(f['std']):>16}  {quartiles:24}"
                        f"{pct(s['safe_pct']):>8}{pct(s['completion_pct']):>10}{pct(s['full_coverage_pct']):>13}   {published_text(c)}")
            mean = bold(rf"{sig(f['mean'])} \pm {sig(f['std'])}", best("mean"))
            qs = r",\,".join(bold(sig(f[k]), best(k)) for k in ("q1", "q2", "q3"))
            compl = "--" if s["completion_pct"] is None else f"${bold(pct(s['completion_pct']), top('completion_pct'))}$"
            tex.append(rf"& {c.label} & ${mean}$ & $[{qs}]$ & ${bold(pct(s['safe_pct']), top('safe_pct'))}$ & {compl} \\")
        tex.append(r"\hline")
    text += ["", "The paper's inspection 'safe' values are really the share of episodes with full coverage, so",
             "compare them with 'full cov. %'."]
    return "\n".join(text), "\n".join(tex + [r"\end{tabular}"]), missing


def unfiltered_table(paper: Paper) -> tuple[str, str, list[str]]:
    text = [f"{'':18}{'fuel (m/s)':>16}{'safe %':>8}{'compl. %':>10}"]
    tex = [r"\begin{tabular}{@{}l l c c c c@{}}", r"\hline",
           r"\textbf{Task} & \textbf{Controller} & $\boldsymbol{\mu \pm \sigma}$ & \textbf{Safe (\%)} & "
           r"\textbf{Compl.\ (\%)} & \textbf{Step time (ms)} \\", r"\hline"]
    missing = []
    for block in paper.tables["unfiltered"]:
        text += ["", block["title"]]
        tex.append(rf"\multirow{{2}}{{*}}{{{block['title']}}}")
        for name, short, long in zip(block["cases"], ("with filter", "without filter"),
                                     ("ICCBF-QP + meta-RL gains", "Unfiltered meta-RL")):
            s = load(paper[name])
            if s is None:
                missing.append(name)
                text.append(f"  {short:16}{'not evaluated':>16}")
                tex.append(rf" & {long} & \tbd & \tbd & \tbd & \tbd \\")
                continue
            f = s["fuel"]
            text.append(f"  {short:16}{sig(f['mean']) + ' ± ' + sig(f['std']):>16}{pct(s['safe_pct']):>8}{pct(s['completion_pct']):>10}")
            tex.append(rf" & {long} & ${sig(f['mean'])} \pm {sig(f['std'])}$ & {pct(s['safe_pct'])} & {pct(s['completion_pct'])} & \tbd \\")
        tex.append(r"\hline")
    return "\n".join(text), "\n".join(tex + [r"\end{tabular}"]), missing


def scatter(cases: list[Case], out: Path) -> None:
    """Safety against task completion. Color is the network, marker shape is the task."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"lstm": "#257de0", "gru": "#f47230", "mamba2": "#00b894"}
    markers = {"cc": ("^", "Cruise control (fuel saved relative to the worst model)"),
               "docking": ("o", "Docking (docked)"), "inspection": ("s", "Inspection (surface seen)")}
    ink, muted = "#191919", "#666666"
    points = []
    fuels = [load(c)["fuel"]["mean"] for c in cases if c.task.family == "cc"]
    for c in cases:
        s = load(c)
        x = s["completion_pct"]
        if x is None:
            x = 100 * (max(fuels) - s["fuel"]["mean"]) / ((max(fuels) - min(fuels)) or 1.0)
        points.append((c, x, s["safe_pct"]))

    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=300, facecolor="white")
    for c, x, y in points:
        ax.scatter(x, y, marker=markers[c.task.family][0], s=95, color=colors[c.network], edgecolors="white",
                   linewidths=1.2, zorder=3, clip_on=False)
    # Label each point, moving a label up or down when another is already there.
    fig.canvas.draw()
    per_point = fig.dpi / 72
    spots = [(c.name, *ax.transData.transform((x, y))) for c, x, y in points]
    marks = [(n, x - 6 * per_point, y - 6 * per_point, x + 6 * per_point, y + 6 * per_point) for n, x, y in spots]
    taken = []
    for c, x, y in sorted(points, key=lambda p: (-p[2], p[1])):
        px, py = ax.transData.transform((x, y))
        right = px < ax.bbox.x0 + 0.8 * ax.bbox.width
        for step in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5):
            ly = py + step * 12 * per_point
            lx = px + (9 if right else -9) * per_point
            box = (min(lx, lx + (40 if right else -40) * per_point), ly - 5 * per_point, max(lx, lx + (40 if right else -40) * per_point), ly + 5 * per_point)
            if all(box[2] < t[0] or box[0] > t[2] or box[3] < t[1] or box[1] > t[3] for t in taken + [m[1:] for m in marks if m[0] != c.name]):
                break
        taken.append(box)
        ax.annotate(NETWORK_LABEL[c.network], (x, y), xytext=(9 if right else -9, step * 12), textcoords="offset points",
                    ha="left" if right else "right", va="center", fontsize=9, color=ink, zorder=4,
                    arrowprops=dict(arrowstyle="-", color="#b5b5b5", lw=0.6, shrinkA=0, shrinkB=4) if step else None)
    ax.set_xlabel("Task completion (%)", color=ink)
    ax.set_ylabel("Safe episodes (%)", color=ink)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8c8c8")
    ax.tick_params(colors=muted)
    ax.grid(color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    families = [f for f in markers if any(c.task.family == f for c in cases)]
    handles = [Line2D([], [], ls="", marker=markers[f][0], color=muted, ms=8, label=markers[f][1]) for f in families]
    handles += [Line2D([], [], ls="", marker="o", color=colors[n], ms=8, label=f"{NETWORK_LABEL[n]}+PPO") for n in colors]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.0), ncol=2, frameon=False, fontsize=9, labelcolor=ink)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rollouts(cases: list[Case], out: Path) -> None:
    """The trajectory figures, drawn by each task's plots.py."""
    import matplotlib.pyplot as plt

    family = cases[0].task.family
    prefix = out.with_suffix("").as_posix().removesuffix("_main").removesuffix("_grid")
    args = dict(mat_paths=[str(c.result_dir / "episodes.mat") for c in cases], model_names=[c.label for c in cases],
                save_prefix=prefix)
    if family == "cc":
        from metarl_iccbf.cruise_control.plots import plot_cruisecontrol
        plot_cruisecontrol(**args, skip_viability_filter=True)
    elif family == "docking":
        from metarl_iccbf.docking.plots import plot_docking_comparison
        plot_docking_comparison(**args, **(dict(TOF=cases[0].task.tof) if cases[0].task.adversarial else {}))
    else:
        from metarl_iccbf.inspection.plots import plot_inspection_comparison
        plot_inspection_comparison(**args)
    plt.close("all")


def report(paper: Paper, figures: bool = True) -> None:
    import matplotlib
    matplotlib.use("Agg")
    (REPORT / "figures").mkdir(parents=True, exist_ok=True)
    missing: set[str] = set()
    for name, title, build in (("main", "Table 6: all models", main_table),
                               ("unfiltered", "Table 8: Mamba2 with and without the filter", unfiltered_table)):
        text, tex, gone = build(paper)
        missing |= set(gone)
        (REPORT / f"table_{name}.txt").write_text(text + "\n")
        (REPORT / f"table_{name}.tex").write_text(tex + "\n")
        print(f"\n{title}\n{text}")

    stale = [c.name for c in paper.cases.values() if (s := load(c)) and s["uncommitted_changes"]]
    commits = {s["commit"][:7] for c in paper.cases.values() if (s := load(c))}
    if figures:
        print("\nFigures")
        for file, spec in paper.figures.items():
            cases = [paper[c] for c in spec["cases"]]
            gone = [c.name for c in cases if load(c) is None]
            path = REPORT / "figures" / file
            if gone:
                path.unlink(missing_ok=True)  # an old figure would look current
                print(f"  {file}: not drawn, needs {', '.join(gone)}")
                continue
            {"scatter": scatter, "rollouts": rollouts}[spec["plot"]](cases, path)
            if not path.exists():
                raise RuntimeError(f"{file} wasn't written")
            print(f"  {file}: done")
    if missing:
        print(f"\nNot evaluated yet: {', '.join(sorted(missing))}")
    if len(commits) > 1:
        print(f"\nWarning: these results come from different versions of the code: {', '.join(sorted(commits))}")
    if stale:
        print(f"\nWarning: evaluated with uncommitted code: {', '.join(stale)}")
    print(f"\nSaved in {REPORT.relative_to(ROOT)}")
