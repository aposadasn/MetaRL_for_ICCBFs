"""./run: train, evaluate and report the paper's cases."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from metarl_iccbf.paper import train as training
from metarl_iccbf.paper.cases import CODE_ROOT, ROOT, Case, Paper, PaperError, git


def is_evaluated(case: Case) -> bool:
    return (case.result_dir / "summary.json").exists()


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
    heading = None
    for c in paper.cases.values():
        now = c.task.title if c.original else "New runs for the revision"
        if now != heading:
            heading = now
            print(f"\n{heading}")
        now = training.state(c)
        if c.waiting_for:
            now = "waiting for code"
        elif c.original and now == "not trained":
            now = "model missing"
        print(f"  {c.name:31}{now:18}{'evaluated' if is_evaluated(c) else 'not evaluated':15}{c.waiting_for and 'needs ' + c.waiting_for or c.note or ''}".rstrip())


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


def queue(paper: Paper, cases: list[Case], args) -> None:
    """Train and evaluate cases one after another. One failure doesn't stop the rest."""
    from metarl_iccbf.paper.evaluate import evaluate
    for c in cases:  # find problems now, not hours from now
        if training.state(c) != "trained":
            training.check_ready(c)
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
    t.add_argument("--quick", action="store_true", help="short test run: no W&B, kept apart from real runs")
    t.add_argument("--restart", action="store_true", help="set a stopped run aside and start again")
    e = sub.add_parser("eval", help="evaluate one or more models on the paper's episodes")
    e.add_argument("case", nargs="+")
    e.add_argument("--episodes", type=int, help="quick test on the first N episodes; never used in the report")
    e.add_argument("--quick-model", action="store_true", help="with --episodes: use the model from `train --quick`")
    e.add_argument("--force", action="store_true", help="replace an existing result")
    q = sub.add_parser("queue", help="train and evaluate several models in order")
    q.add_argument("case", nargs="+")
    r = sub.add_parser("report", help="build the paper's tables and figures")
    r.add_argument("--no-figures", action="store_true")
    for x in (t, e, q):
        x.add_argument("--gpu", help="which GPU to use, e.g. 4")
    for x in (t, q):
        x.add_argument("--no-wandb", action="store_true", help="don't log to Weights & Biases")
    for x in (e, q):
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
        use_licence()
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if args.gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        if args.command == "train":
            case = paper[args.case]
            if args.quick:
                training.train_quick(case, args.gpu)
            else:
                training.train(case, args.gpu, wandb=not args.no_wandb, restart=args.restart)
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
