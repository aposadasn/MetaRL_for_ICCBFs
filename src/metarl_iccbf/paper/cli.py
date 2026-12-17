"""./run: train, evaluate and report the paper's cases."""

from __future__ import annotations

import argparse
import os
import sys

from metarl_iccbf.paper import auto, checks
from metarl_iccbf.paper import train as training
from metarl_iccbf.paper.cases import ROOT, Case, Paper, PaperError, git, uncommitted
from metarl_iccbf.paper.evaluate import is_evaluated


def use_licence() -> None:
    """Point MOSEK at the licence: $MOSEKLM_LICENSE_FILE if set, otherwise the project's copy."""
    if os.environ.get("MOSEKLM_LICENSE_FILE"):
        return
    for path in (ROOT / "mosek.lic", ROOT / "media" / "mosek.lic"):
        if path.exists():
            os.environ["MOSEKLM_LICENSE_FILE"] = str(path)
            return
    raise PaperError("no MOSEK licence: put mosek.lic in the project folder, or set MOSEKLM_LICENSE_FILE")


def status(paper: Paper) -> None:
    heading, mismatched = None, []
    for c in paper.cases.values():
        now = c.task.title if c.original else "New runs for the revision"
        if now != heading:
            heading = now
            print(f"\n{heading}")
        now = training.state(c)
        wrong = training.problems(c) if now in ("trained", "stopped early") else []
        if wrong:
            mismatched.append(c)
            now = "MISMATCH"
        if c.waiting_for:
            now = "waiting for code"
        elif c.original and now == "not trained":
            now = "model missing"
        if now in ("training", "stopped early"):
            now += f" {training.progress(c):.0%}"
        print(f"  {c.name:31}{now:20}{'evaluated' if is_evaluated(c) else 'not evaluated':15}{c.waiting_for and 'needs ' + c.waiting_for or c.note or ''}".rstrip())
        if done := checks.history(c):
            print(f"      last quick check: {checks.describe(done[-1])}")
    auto.warn(mismatched)


def show(paper: Paper, case: Case) -> None:
    print(f"{case.name}: {case.label}, {case.task.title.lower()}")
    facts = {"model": case.checkpoint.relative_to(ROOT), "results": case.result_dir.relative_to(ROOT),
             "episode bank": case.task.bank.relative_to(ROOT), "W&B run": case.wandb, "note": case.note,
             "waiting for": case.waiting_for, "noise in training": "yes" if case.noise else "task default",
             "safety filter": "on" if case.filter else "off"}
    if case.task.family != "inspection":
        facts["noise in training"] = "yes (always on)"
    elif not case.noise:
        facts["noise in training"] = "no"
    for k, v in facts.items():
        if v:
            print(f"  {k:18}{v}")
    print("  settings")
    for k, v in case.settings.items():
        print(f"    {k:16}{v}")
    tables = [n for n, rows in paper.tables.items() for r in rows if case.name in r["cases"]]
    figures = [n for n, f in paper.figures.items() if case.name in f["cases"]]
    print(f"  used in           {', '.join([f'table_{t}' for t in tables] + figures) or 'nothing yet'}")


def in_tables(paper: Paper, names: list[str], *tables: str) -> list[Case]:
    """The named cases, or if there are none, every case of these tables."""
    names = names or [c for t in tables for row in paper.tables[t] for c in row["cases"]]
    return [paper[n] for n in dict.fromkeys(names)]


def queue(paper: Paper, cases: list[Case], args) -> None:
    """Train and evaluate cases one after another. One failure doesn't stop the rest."""
    from metarl_iccbf.paper.evaluate import evaluate
    for c in cases:  # find problems now, not hours from now
        if training.state(c) != "trained":
            training.check_ready(c)
    if any(training.state(c) != "trained" for c in cases) and uncommitted():
        raise PaperError("commit your changes to src/ and configs/ first, so the runs can be traced to a commit")
    commit = git("rev-parse", "HEAD")
    results = {}
    for c in cases:
        try:
            if training.state(c) != "trained":
                training.train(c, args.gpu, wandb=not args.no_wandb, commit=commit)
            if not is_evaluated(c):
                evaluate(paper, c, args.workers)
            results[c.name] = "done"
        except PaperError as e:
            results[c.name] = f"FAILED: {e}"
        except Exception as e:
            results[c.name] = f"FAILED: {type(e).__name__}: {e}"
        print(f"{c.name}: {results[c.name]}", flush=True)
    print("\nQueue finished")
    for name, result in results.items():
        print(f"  {name}: {result}")
    if any(r != "done" for r in results.values()):
        sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser(prog="./run", description="Train, evaluate and report the paper's models. "
                                                          "They are all listed in configs/paper.yaml.")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")
    sub.add_parser("status", aliases=["list"], help="every model: trained? evaluated?")
    s = sub.add_parser("show", help="one model's settings and files")
    s.add_argument("case")
    t = sub.add_parser("train", help="train one model")
    t.add_argument("case")
    t.add_argument("--quick", action="store_true", help="short test run: nothing uploaded to W&B, kept apart from real runs")
    t.add_argument("--restart", action="store_true", help="set a stopped run aside and start again")
    t.add_argument("--continue", action="store_true", dest="carry_on", help="carry on with a stopped run")
    t.add_argument("--commit", help=argparse.SUPPRESS)  # used by `auto`, so every run uses the same code
    e = sub.add_parser("eval", help="evaluate one or more models on the paper's episodes")
    e.add_argument("case", nargs="+")
    e.add_argument("--episodes", type=int, help="quick test on the first N episodes; never used in the report")
    e.add_argument("--quick-model", action="store_true", help="with --episodes: use the model from `train --quick`")
    e.add_argument("--force", action="store_true", help="replace an existing result")
    c = sub.add_parser("check", help="quick evaluation of a model that is still training; `auto` does this by itself")
    c.add_argument("case")
    m = sub.add_parser("margin", help="reviewer Q6: the same episodes with and without the inter-sample margin")
    m.add_argument("case", nargs="*", help="default: the ones in Table 9")
    m.add_argument("--episodes", type=int, help="quick test on the first N episodes; never used in the report")
    m.add_argument("--force", action="store_true", help="replace existing results")
    i = sub.add_parser("timing", help="reviewer Q14: time of a complete guidance step (nothing else should be running)")
    i.add_argument("case", nargs="*", help="default: the ones in Tables 8 and 10")
    q = sub.add_parser("queue", help="train and evaluate several models in order")
    q.add_argument("case", nargs="+")
    d = sub.add_parser("todo", help="which models need retraining, why, and what would happen next")
    a = sub.add_parser("auto", help="find idle GPUs and train what `todo` lists, until it's all done")
    a.add_argument("--dry-run", action="store_true", help="only show what it would start, and where")
    a.add_argument("--test-alert", action="store_true", help="only send a test W&B alert")
    a.add_argument("--jobs", type=int, default=2, help="most trainings at once (default 2)")
    a.add_argument("--gpus", help="only use these GPUs, e.g. 4,5 (default: any idle one)")
    a.add_argument("--max-load", type=float, default=os.cpu_count(),
                   help="don't start a training while the CPU load is above this (default: number of threads)")
    for x in (d, a):
        x.add_argument("--optional", action="store_true", help="include the optional models")
    k = sub.add_parser("stop", help="stop a training; `auto` or `train --continue` can carry on later")
    k.add_argument("case")
    r = sub.add_parser("report", help="build the paper's tables and figures")
    r.add_argument("--no-figures", action="store_true")
    for x in (t, e, c, q, m, i):
        x.add_argument("--gpu", help="which GPU to use, e.g. 4")
    for x in (t, q, a):
        x.add_argument("--no-wandb", action="store_true", help="don't log to Weights & Biases")
    for x in (e, c, q, m):
        x.add_argument("--workers", type=int, default=8, help="parallel evaluation processes (default 8)")
    args = p.parse_args()

    try:
        paper = Paper()
        if args.command in ("status", "list"):
            return status(paper)
        if args.command == "show":
            return show(paper, paper[args.case])
        if args.command == "report":
            from metarl_iccbf.paper.report import report
            return report(paper, figures=not args.no_figures)
        if args.command == "todo":
            return auto.todo(paper, args.optional)
        if args.command == "stop":
            return training.stop(paper[args.case])
        use_licence()
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if getattr(args, "gpu", None) is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        if args.command == "train":
            case = paper[args.case]
            if args.quick:
                training.train_quick(case, args.gpu)
            elif args.carry_on:
                training.continue_training(case, args.gpu)
            else:
                training.train(case, args.gpu, wandb=not args.no_wandb, restart=args.restart, commit=args.commit)
        elif args.command == "auto":
            auto.run(paper, args)
        elif args.command == "check":
            case = paper[args.case]
            checks.check(case, args.workers)
            print(f"{case.name}, {checks.EPISODES} episodes")
            for c in checks.history(case):
                print(f"  {checks.describe(c)}")
        elif args.command == "margin":
            from metarl_iccbf.paper import margin
            margin.run(paper, in_tables(paper, args.case, "margin"), args.workers, args.episodes, args.force)
        elif args.command == "timing":
            from metarl_iccbf.paper import timing
            timing.run(paper, in_tables(paper, args.case, "timing", "unfiltered"))
        elif args.command == "queue":
            queue(paper, [paper[c] for c in args.case], args)
        else:
            from metarl_iccbf.paper.evaluate import evaluate
            for case in [paper[c] for c in args.case]:
                evaluate(paper, case, args.workers, args.episodes, args.force, args.quick_model)
    except PaperError as e:
        sys.exit(f"Stopped: {e}")


if __name__ == "__main__":
    main()
