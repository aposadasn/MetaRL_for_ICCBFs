"""Build the paper's tables and figures from the saved evaluations."""

from __future__ import annotations

import json
from pathlib import Path

from metarl_iccbf.paper import margin, timing
from metarl_iccbf.paper.cases import NETWORK_LABEL, RESULTS, ROOT, Case, Paper
from metarl_iccbf.paper.margin import BARRIERS

REPORT = RESULTS / "report"
TBD = r"\tbd"


def load(case: Case) -> dict | None:
    path = case.result_dir / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def sig(x: float, n: int = 3) -> str:
    """n significant digits, keeping trailing zeros: 6.6 -> 6.60."""
    if x == 0:
        return "0.00"
    s = f"{x:#.{n}g}"
    if "e" in s:
        # Large: 12345 -> 12345. Small: 0.02 -> 0.0200 -> 0.02 (trailing zeros below 0.1 only add noise).
        return f"{float(s):.0f}" if abs(x) >= 1 else f"{float(s):g}"
    return s.rstrip(".") if abs(x) >= 0.1 else s.rstrip("0").rstrip(".")


def pct(x: float | None) -> str:
    return "--" if x is None else sig(x)


def bold(text: str, yes: bool) -> str:
    return rf"\mathbf{{{text}}}" if yes else text


def published_text(case: Case, paper: Paper | None = None) -> str:
    """The paper's row for this case. A new case that took an original's place shows the original's row."""
    published, after = case.published, ""
    if not published and paper is not None:
        # Not for a study that changes the reward or the seed: those runs sit next to the original, not in its place.
        same = [c for c in paper.cases.values() if c.original and c.published and c.task == case.task
                and (c.network, c.algo) == (case.network, case.algo)
                and (c.progress_shaping, c.violation_penalty, c.settings["seed"])
                == (case.progress_shaping, case.violation_penalty, case.settings["seed"])]
        if len(same) == 1:
            published, after = same[0].published, " (original model)"
    if not published:
        return ""
    mean, std, safe, done = published
    return f"{mean:g} ± {std:g}, {safe:g}, {'--' if done is None else f'{done:g}'}{after}"


LABEL = 25  # width of the model column: "Transformer+PPO, seed 2" and two spaces


def row_label(case: Case, block: dict) -> str:
    """The case's network and algorithm, and its seed when the block compares seeds."""
    if not block.get("show_seed"):
        return case.label
    # The original models weren't seeded (seeding.py came later), so their seed doesn't repeat the run.
    return f"{case.label}, original" if case.original else f"{case.label}, seed {case.settings['seed']}"


def main_table(paper: Paper, key: str = "main") -> tuple[str, str, list[str]]:
    """Table 6, or another table of the same form (key: its name under tables in paper.yaml)."""
    text = [f"{'':{LABEL + 2}}{'fuel':>16}  {'[Q1, Q2, Q3]':24}{'safe %':>8}{'compl. %':>10}{'full cov. %':>13}   paper says (fuel, safe, compl.)"]
    tex = [r"\begin{tabular}{@{}l l r c c c@{}}", r"\hline",
           r"\textbf{Task} & \textbf{Case} & $\boldsymbol{\mu \pm \sigma}$ & $\boldsymbol{[Q_1,\,Q_2,\,Q_3]}$ & "
           r"\textbf{Safe (\%)} & \textbf{Compl.\ (\%)} \\", r"\hline"]
    missing = []
    for block in paper.tables[key]:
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
                text.append(f"  {row_label(c, block):{LABEL}}{'not evaluated':>16}{'':55}   {published_text(c, paper)}")
                tex.append(rf"& {row_label(c, block)} & \tbd & \tbd & \tbd & \tbd \\")
                continue
            f = s["fuel"]
            best = lambda k: float(sig(f[k])) == low[k]
            top = lambda k: s[k] is not None and float(sig(s[k])) == high[k]
            quartiles = f"[{sig(f['q1'])}, {sig(f['q2'])}, {sig(f['q3'])}]"
            text.append(f"  {row_label(c, block):{LABEL}}{sig(f['mean']) + ' ± ' + sig(f['std']):>16}  {quartiles:24}"
                        f"{pct(s['safe_pct']):>8}{pct(s['completion_pct']):>10}{pct(s['full_coverage_pct']):>13}   {published_text(c, paper)}")
            mean = bold(rf"{sig(f['mean'])} \pm {sig(f['std'])}", best("mean"))
            qs = r",\,".join(bold(sig(f[k]), best(k)) for k in ("q1", "q2", "q3"))
            compl = "--" if s["completion_pct"] is None else f"${bold(pct(s['completion_pct']), top('completion_pct'))}$"
            tex.append(rf"& {row_label(c, block)} & ${mean}$ & $[{qs}]$ & ${bold(pct(s['safe_pct']), top('safe_pct'))}$ & {compl} \\")
        tex.append(r"\hline")
    if key == "main":
        text += ["", "The paper's inspection 'safe' values are really the share of episodes with full coverage, so",
                 "compare them with 'full cov. %'."]
    return "\n".join(text), "\n".join(tex + [r"\end{tabular}"]), missing


def unfiltered_table(paper: Paper) -> tuple[str, str, list[str]]:
    text = [f"{'':30}{'fuel (m/s)':>16}{'safe %':>8}{'compl. %':>10}{'step (ms)':>11}"]
    times = timing.load()
    tex = [r"\begin{tabular}{@{}l l c c c c@{}}", r"\hline",
           (r"\textbf{Task} & \textbf{Controller} & $\boldsymbol{\mu \pm \sigma}$ & \textbf{Safe (\%)} & "
           r"\textbf{Compl.\ (\%)} & \textbf{Step time (ms)} \\"), r"\hline"]
    missing = []
    for block in paper.tables["unfiltered"]:
        text += ["", block["title"]]
        tex.append(rf"\multirow{{{len(block['cases'])}}}{{*}}{{{block['title']}}}")
        for i, name in enumerate(block["cases"]):
            short, long = ("with filter", "ICCBF-QP + meta-RL gains") if i == 0 else ("without filter", "Unfiltered meta-RL")
            if (penalty := paper[name].violation_penalty) is not None:
                short, long = f"{short}, penalty {penalty:g}", f"{long}, violation penalty {penalty:g}"
            if (k := paper[name].progress_shaping) is not None:
                short, long = f"{short}, shaping {k:g}", f"{long}, progress reward {k:g}"
            s = load(paper[name])
            if s is None:
                missing.append(name)
                text.append(f"  {short:28}{'not evaluated':>16}")
                tex.append(rf" & {long} & \tbd & \tbd & \tbd & \tbd \\")
                continue
            f = s["fuel"]
            ms = sig(times[name]["total"]["mean"]) if name in times else None
            text.append(f"  {short:28}{sig(f['mean']) + ' ± ' + sig(f['std']):>16}{pct(s['safe_pct']):>8}{pct(s['completion_pct']):>10}{ms or 'not timed':>11}")
            tex.append(rf" & {long} & ${sig(f['mean'])} \pm {sig(f['std'])}$ & {pct(s['safe_pct'])} & {pct(s['completion_pct'])} & {ms or TBD} \\")
        tex.append(r"\hline")
    return "\n".join(text), "\n".join(tex + [r"\end{tabular}"]), missing


def margin_table(paper: Paper) -> tuple[str, str, list[str]]:
    """Table 9. A barrier in other units than the first gets its own value."""
    text, missing = [], []
    tex = [r"\begin{tabular}{@{}l l c c c@{}}", r"\hline",
           (r"\textbf{Task} & \textbf{Margin} & \textbf{Inter-sample viol.\ (\%)} & $\boldsymbol{\min h}$ & "
           r"\textbf{Fuel} $\boldsymbol{\mu \pm \sigma}$ \\"), r"\hline"]
    for row in paper.tables["margin"]:
        case = paper[row["cases"][0]]
        r = margin.load(case)
        tex.append(rf"\multirow{{2}}{{*}}{{{row['title']} ($T={case.task.dt:g}$~s)}}")
        if r is None:
            missing.append(f"{case.name} (./run margin)")
            text.append(f"\n{case.name}: not done, needs ./run margin {case.name}")
        else:
            text.append(margin.text(case, r))
        for key, label in (("on", r"$\hat{\nu}_k$ of Eq.~\eqref{eq:app_nu_da}"), ("off", r"$\hat{\nu}_k=0$")):
            if r is None:
                tex.append(rf" & {label} & \tbd & \tbd & \tbd \\")
                continue
            s = r[key]
            units = {"m": "~m", "deg": r"^\circ", "": ""}
            lows = r",\ ".join(f"{sig(v['value'])}{units[v['unit']]}" for v in s["min_h"].values())
            tex.append(rf" & {label} & {sig(s['violated_pct'])} & ${lows}$ & ${sig(s['fuel']['mean'])} \pm {sig(s['fuel']['std'])}$ \\")
        tex.append(r"\hline")
    if len(BARRIERS["inspection"]) > 1:
        text += ["", "In the LaTeX table the three inspection values are: " + ", ".join(n for n, _ in BARRIERS["inspection"]) + "."]
    return "\n".join(text), "\n".join(tex + [r"\end{tabular}"]), missing


def timing_table(paper: Paper) -> tuple[str, str, list[str]]:
    """Table 10. Medians, and the 99th percentile of the total."""
    saved, missing = timing.load(), []
    columns = [*timing.PARTS, "total"]
    text = [f"  {'median ms':18}{'T (s)':>7}" + "".join(f"{c:>9}" for c in columns) + f"{'99%':>9}{'total/T':>9}"]
    tex = [r"\begin{tabular}{@{}l c c c c c c c c@{}}", r"\hline",
           r"\textbf{Task} & $\boldsymbol{T}$ \textbf{(s)} & \textbf{Actor} & \textbf{ICCBF terms} & \textbf{DA margin} & "
           r"\textbf{QP} & \textbf{Total} & \textbf{99th pct.} & \textbf{Total}$\boldsymbol{/T}$ \\", r"\hline"]
    for row in paper.tables["timing"]:
        case = paper[row["cases"][0]]
        r = saved.get(case.name)
        if r is None:
            missing.append(f"{case.name} (./run timing)")
            text.append(f"  {row['title']:18}{case.task.dt:7g}   not timed")
            tex.append(rf"{row['title']} & {case.task.dt:g} &" + r" \tbd &" * 6 + r" \tbd \\")
            continue
        values = [r[c]["median"] for c in columns] + [r["total"]["p99"]]
        text.append(f"  {row['title']:18}{case.task.dt:7g}" + "".join(f"{v:9.3f}" for v in values) + f"{r['total_over_period']:9.2%}")
        tex.append(rf"{row['title']} & {case.task.dt:g} & " + " & ".join(sig(v) for v in values)
                   + rf" & {sig(100 * r['total_over_period'])}\% \\")
    for m in sorted({f"{r['machine']['cpu']}, {r['machine']['gpu']}, CPU load before starting {r['machine']['load_at_start']:.1f}"
                     for r in saved.values()}):
        text.append(f"  measured on {m}")
    return "\n".join(text), "\n".join(tex + [r"\hline", r"\end{tabular}"]), missing


def scatter(cases: list[Case], out: Path) -> None:
    """Safety against task completion. Color is the network, marker shape is the task."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Fixed order, so a network keeps its colour in every figure. Each point is named on the plot.
    colors = {"lstm": "#257de0", "gru": "#f47230", "mamba2": "#00b894", "transformer": "#f2a600"}
    markers = {"cc": ("^", "Cruise control (fuel saved relative to the worst model)"),
               "docking": ("o", "Docking (docking-success rate)"), "inspection": ("s", "Inspection (surface coverage)")}
    ink, muted = "#191919", "#666666"
    points = []
    fuels = [load(c)["fuel"]["mean"] for c in cases if c.task.family == "cc"]
    for c in cases:
        s = load(c)
        x = s["completion_pct"]
        if x is None:
            x = 100 * (max(fuels) - s["fuel"]["mean"]) / ((max(fuels) - min(fuels)) or 1.0)
        points.append((c, x, s["safe_pct"]))

    from matplotlib.transforms import ScaledTranslation

    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=300, facecolor="white")
    dots = [ax.scatter(x, y, marker=markers[c.task.family][0], s=95, color=colors[c.network], edgecolors="white",
                       linewidths=1.2, zorder=3, clip_on=False) for c, x, y in points]
    fig.canvas.draw()
    per_point = fig.dpi / 72
    # Points that would cover each other are pushed apart sideways, half each way and only as far as needed
    # (gap pt between centres), so every one shows. Only the drawing moves, by at most a marker's width.
    gap = 11 * per_point
    start = [ax.transData.transform((x, y)) for _, x, y in points]
    px = [p[0] for p in start]
    for _ in range(50):
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                if abs(start[i][1] - start[j][1]) < gap and abs(px[i] - px[j]) < gap:
                    push = (gap - abs(px[i] - px[j])) / 2
                    side = 1 if px[j] >= px[i] else -1
                    px[i] -= side * push
                    px[j] += side * push
    where = {}
    for (c, _, _), dot, (x0, y0), x1 in zip(points, dots, start, px):
        shifted = ax.transData + ScaledTranslation((x1 - x0) / fig.dpi, 0, fig.dpi_scale_trans)
        dot.set_offset_transform(shifted)
        where[c.name] = (shifted, x1, y0)
    # Label each point, moving a label up or down when another is already there.
    marks = [(n, x - 6 * per_point, y - 6 * per_point, x + 6 * per_point, y + 6 * per_point) for n, (_, x, y) in where.items()]
    taken = []
    for c, x, y in sorted(points, key=lambda p: (-p[2], p[1])):
        shifted, px, py = where[c.name]
        right = px < ax.bbox.x0 + 0.8 * ax.bbox.width
        width = (5.5 * len(NETWORK_LABEL[c.network]) + 4) * (1 if right else -1)
        for step in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5):
            ly = py + step * 12 * per_point
            lx = px + (9 if right else -9) * per_point
            box = (min(lx, lx + width * per_point), ly - 5 * per_point, max(lx, lx + width * per_point), ly + 5 * per_point)
            if all(box[2] < t[0] or box[0] > t[2] or box[3] < t[1] or box[1] > t[3] for t in taken + [m[1:] for m in marks if m[0] != c.name]):
                break
        taken.append(box)
        ax.annotate(NETWORK_LABEL[c.network], (x, y), xycoords=shifted, xytext=(9 if right else -9, step * 12), textcoords="offset points",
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
    # The networks are named next to each point, so the legend only explains the marker shapes.
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.0), ncol=1, frameon=False, fontsize=9,
               labelcolor=ink)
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
                               ("docking_study", "Why only Mamba2 docks: a progress reward, and other seeds",
                                lambda p: main_table(p, "docking_study")),
                               ("unfiltered", "Table 8: Mamba2 with and without the filter", unfiltered_table),
                               ("margin", "Table 9: with and without the inter-sample margin", margin_table),
                               ("timing", "Table 10: time of a guidance step", timing_table)):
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
