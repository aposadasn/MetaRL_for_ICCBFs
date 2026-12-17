"""Retrain what the revision needs: ./run todo lists it, ./run auto finds idle GPUs and does it.

While a model trains, `auto` checks it now and then on a few episodes (checks.py). When it's
finished, it runs the full evaluation before the next model starts.

The list is `retrain` in configs/paper.yaml. Nothing else is remembered: what to do next comes from
the files in each run folder, so `auto` can be stopped and started again at any time. Trainings it
started keep running without it.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime

from metarl_iccbf.paper import alert as alerts
from metarl_iccbf.paper import checks
from metarl_iccbf.paper import train as training
from metarl_iccbf.paper.cases import ROOT, Case, Paper, PaperError, git, uncommitted
from metarl_iccbf.paper.evaluate import is_being_evaluated, is_evaluated, result_of

CHECK_EVERY = 60    # seconds between looks at the runs and GPUs
SETTLE = 180        # seconds after a start before the next one, so the CPU load shows the new run
MAX_FAILURES = 2    # give up on a model after this many failures in a row without progress
IDLE_MEMORY = 500   # MiB; the desktop uses a little on some GPUs
IDLE_USE = 5        # percent
EVAL_WORKERS = 12   # processes for a full evaluation
CHECK_WORKERS = 4   # and for a quick check


def next_step(case: Case) -> str:
    """What has to happen to a model next: start, continue, restart, evaluate, or why nothing does."""
    if case.waiting_for:
        return "blocked"
    now = training.state(case)
    if now == "not trained":
        return "start"
    if now in ("trained", "stopped early") and training.problems(case):
        return "MISMATCH"
    if now == "stopped early":
        return "continue" if case.progress_file.exists() else "restart"
    if now == "trained":
        return "done" if is_evaluated(case) else "evaluating" if is_being_evaluated(case) else "evaluate"
    return "running" if now == "training" else now


def warn(cases: list[Case]) -> None:
    """Show runs that aren't what paper.yaml describes. They are never reused, continued or replaced by themselves."""
    for case in cases:
        if next_step(case) == "MISMATCH":
            print(f"\nWARNING: {case.run_dir.relative_to(ROOT)} doesn't match paper.yaml, so it's left alone:")
            for line in training.problems(case):
                print(f"  {line}")
            print(f"  Correct paper.yaml, or train it again: ./run train {case.name} --restart")


def wanted(paper: Paper, optional: bool) -> list[Case]:
    rows = paper.retrain["needed"] + (paper.retrain["optional"] if optional else [])
    return [paper[r["case"]] for r in rows]


def todo(paper: Paper, optional: bool) -> None:
    for group, title in (("needed", "Needed"), ("optional", "Optional: `--optional` trains these too")):
        print(f"\n{title}")
        for r in paper.retrain[group]:
            case = paper[r["case"]]
            step = next_step(case)
            if step in ("running", "continue"):
                step += f" {training.progress(case):.0%}"
            print(f"  {case.name:32}{step:15}{r['why']}")
    warn(wanted(paper, True))
    left = [c.name for c in wanted(paper, optional) if next_step(c) != "done"]
    print(f"\n{len(left)} left to train or evaluate{'' if optional else ' (needed only)'}. Start them with ./run auto")


@dataclass(frozen=True)
class Gpu:
    index: str
    memory: float
    use: float
    processes: int

    @property
    def idle(self) -> bool:
        return self.processes == 0 and self.memory < IDLE_MEMORY and self.use <= IDLE_USE


def parse_gpus(gpus: str, processes: str) -> list[Gpu]:
    users = [line.split(",")[0].strip() for line in processes.splitlines() if line.strip()]
    result = []
    for line in gpus.splitlines():
        index, uuid, memory, use = (x.strip() for x in line.split(","))
        result.append(Gpu(index, _number(memory), _number(use), users.count(uuid)))
    return result


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("inf")  # "[N/A]": can't tell, so don't treat it as idle


def read_gpus() -> list[Gpu]:
    def ask(what: str) -> str:
        r = subprocess.run(["nvidia-smi", what, "--format=csv,noheader,nounits"], check=False, capture_output=True, text=True)
        if r.returncode:
            raise PaperError(f"nvidia-smi failed: {(r.stderr or r.stdout).strip()}")
        return r.stdout
    return parse_gpus(ask("--query-gpu=index,uuid,memory.used,utilization.gpu"),
                      ask("--query-compute-apps=gpu_uuid,pid"))


def idle_gpus(allowed: list[str] | None = None, looks: int = 5, pause: float = 2.0) -> list[str]:
    """GPUs that nobody used in any of several looks, as nvidia-smi numbers them."""
    idle: set[str] | None = None
    for k in range(looks):
        if k:
            time.sleep(pause)
        now = {g.index for g in read_gpus() if g.idle}
        idle = now if idle is None else idle & now
    if allowed is not None:
        idle &= set(allowed)
    return sorted(idle, key=int)


def gpu_of(case: Case) -> str | None:
    """The GPU a training was given."""
    return json.loads((case.run_dir / "run.json").read_text()).get("gpu")


def gpus_in_use(cases: list[Case]) -> set[str]:
    """GPUs our running trainings were given. A new run takes a while to show up in nvidia-smi."""
    return {str(gpu_of(c)) for c in cases if training.state(c) == "training"}


@dataclass
class Job:
    step: str  # start, continue, restart or evaluate
    process: subprocess.Popen
    gpu: str
    progress: float  # when it started


def say(text: str) -> None:
    print(f"{datetime.now():%m-%d %H:%M}  {text}", flush=True)


class Auto:
    def __init__(self, paper: Paper, args):
        self.args = args
        self.project = paper.wandb_project
        self.all = list(paper.cases.values())
        self.cases = wanted(paper, args.optional)
        self.allowed = args.gpus.split(",") if args.gpus else None
        self.commit: str | None = None
        self.children: dict[str, Job] = {}
        self.checking: tuple[Case, subprocess.Popen] | None = None
        self.doubted: set[str] = set()  # models we already sent an alert about after a quick check
        self.failures: dict[str, int] = {}
        self.began = time.time()
        self.last_start = float("-inf")
        self.last_message = ""

    def stopped_by_hand(self, case: Case) -> bool:
        """`./run stop` was used while this script runs."""
        info = case.run_dir / "run.json"
        return info.exists() and json.loads(info.read_text()).get("stopped", 0) > self.began

    def waiting(self) -> list[Case]:
        """What to do now: evaluate finished models, then continue interrupted ones, then start new ones."""
        ready = [c for c in self.cases if next_step(c) in ("evaluate", "start", "continue", "restart")
                 and not self.stopped_by_hand(c)
                 and c.name not in self.children and self.failures.get(c.name, 0) < MAX_FAILURES]
        first = ["evaluate", "continue"]
        return sorted(ready, key=lambda c: first.index(s) if (s := next_step(c)) in first else len(first))

    def running(self) -> set[str]:
        return {c.name for c in self.all if training.state(c) == "training"} | set(self.children)

    def collect(self) -> None:
        """Notice trainings and evaluations that ended."""
        for name, job in list(self.children.items()):
            if job.process.poll() is None:
                continue
            del self.children[name]
            case = next(c for c in self.cases if c.name == name)
            if job.step == "evaluate":
                self.evaluated(case)
                continue
            gpu, before = job.gpu, job.progress
            if training.state(case) == "trained":
                self.failures.pop(name, None)
                say(f"{name}: trained")
                warn([case])
                continue
            if self.stopped_by_hand(case):
                say(f"{name}: stopped with ./run stop; leaving it alone until the next ./run auto")
                continue
            moved = training.progress(case) > before
            self.failures[name] = 1 if moved else self.failures.get(name, 0) + 1
            again = "will try again" if self.failures[name] < MAX_FAILURES else "giving up on it"
            say(f"{name}: stopped on GPU {gpu}, {again}. See {self.log(case).relative_to(ROOT)}")
            log = case.run_dir / "train.log"
            self.alert(f"{name} crashed", f"Stopped on GPU {gpu} at {training.progress(case):.0%}, {again}.\n\n"
                       + (training.last_lines(log) if log.exists() else "It has no training log."))

    def evaluated(self, case: Case) -> None:
        if is_evaluated(case):
            self.failures.pop(case.name, None)
            result = result_of(case)
            say(result)
            self.alert(f"{case.name} is trained and evaluated", result, "INFO")
            return
        self.failures[case.name] = self.failures.get(case.name, 0) + 1
        again = "will try again" if self.failures[case.name] < MAX_FAILURES else "giving up on it"
        say(f"{case.name}: the evaluation failed, {again}. See {self.log(case, 'eval').relative_to(ROOT)}")
        self.alert(f"{case.name}: evaluation failed", f"The trained model is still there; {again}.\n\n"
                   + self.end_of_log(case, "eval"))

    def quick_checks(self) -> None:
        """Run the quick checks that are due, one at a time, next to the trainings."""
        if self.checking:
            case, process = self.checking
            if process.poll() is None:
                return
            self.checking = None
            self.checked(case, process.returncode)
        case = next((c for c in self.cases if checks.is_due(c)), None)
        if case:
            self.checking = case, self.run_frozen(case, "check", gpu_of(case), CHECK_WORKERS)

    def checked(self, case: Case, code: int) -> None:
        done = checks.history(case)
        if code and not (done and "error" in done[-1]):  # it was killed before it could say why
            checks.save(case, at=training.progress(case), error="the check stopped unexpectedly")
            done = checks.history(case)
        last = done[-1]
        say(f"{case.name}: quick check at {checks.describe(last).strip()}")
        if "error" in last:
            self.alert(f"{case.name}: quick check failed", "The training goes on.\n\n" + self.end_of_log(case, "check"))
        elif last["doubts"] and case.name not in self.doubted:
            self.doubted.add(case.name)
            self.alert(f"{case.name} may have a problem", f"The training goes on.\n\n{checks.describe(last)}", "WARN")

    def run_frozen(self, case: Case, command: str, gpu: str | None, workers: int) -> subprocess.Popen:
        """Run `./run eval` or `./run check` with the committed code, so later edits don't matter."""
        code = ROOT / "outputs" / "auto_code" / self.commit
        if not code.exists():
            code.parent.mkdir(parents=True, exist_ok=True)
            new = code.with_name(f"{self.commit}_{os.getpid()}")
            training.copy_code(self.commit, new)
            new.rename(code)
        log = self.log(case, command)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:
            return subprocess.Popen(
                ["nice", "-n", "10", sys.executable, "-m", "metarl_iccbf.paper", command, case.name, "--workers", str(workers)],
                cwd=ROOT, env={**training.environment(gpu, code), "METARL_COMMIT": self.commit},
                stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)

    def end_of_log(self, case: Case, kind: str) -> str:
        log = self.log(case, kind)
        return training.last_lines(log) if log.exists() else "It has no log."

    def alert(self, title: str, text: str, level: str = "ERROR") -> None:
        if not self.args.no_wandb and not alerts.send(self.project, title, text, level):
            say("couldn't send a W&B alert about this")

    @staticmethod
    def log(case: Case, kind: str = ""):
        return ROOT / "outputs" / "auto_logs" / f"{case.name}{kind and '_' + kind}.log"

    def obstacle(self) -> str | None:
        """Why nothing can start right now."""
        if len(self.running()) >= self.args.jobs:
            return f"{self.args.jobs} trainings running (--jobs)"
        if time.monotonic() - self.last_start < SETTLE:
            return "letting the last one start up"
        load = os.getloadavg()[0]
        if load > self.args.max_load:
            return f"the CPU is busy (load {load:.0f}, limit {self.args.max_load:.0f})"
        return None

    def free_gpu(self) -> str | None:
        taken = gpus_in_use(self.all) | {job.gpu for job in self.children.values()}
        return next((g for g in idle_gpus(self.allowed) if g not in taken), None)

    def start(self, case: Case, gpu: str) -> None:
        step = next_step(case)
        if step == "evaluate":
            self.children[case.name] = Job(step, self.run_frozen(case, "eval", gpu, EVAL_WORKERS), gpu, 1.0)
            self.last_start = time.monotonic()
            say(f"{case.name}: full evaluation on GPU {gpu}")
            return
        command = [str(ROOT / "run"), "train", case.name, "--gpu", gpu]
        if step == "continue":
            command.append("--continue")
        else:
            command += ["--commit", self.commit]
            if step == "restart":
                command.append("--restart")
            if self.args.no_wandb:
                command.append("--no-wandb")
        before = training.progress(case)
        log = self.log(case)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:
            # A session of its own: closing the terminal, or stopping `auto`, leaves it running.
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        self.children[case.name] = Job(step, process, gpu, before)
        self.last_start = time.monotonic()
        say(f"{case.name}: {step} on GPU {gpu}")

    def tell(self, message: str) -> None:
        if message != self.last_message:
            say(message)
        self.last_message = message

    def loop(self) -> None:
        while True:
            self.collect()
            self.quick_checks()
            waiting = self.waiting()
            if not waiting:
                if not self.children and not any(next_step(c) in ("running", "evaluating") for c in self.cases):
                    return
                self.tell("everything has started; waiting for it to finish")
            else:
                obstacle = self.obstacle()
                gpu = None if obstacle else self.free_gpu()
                if gpu is not None:
                    self.start(waiting[0], gpu)
                    self.last_message = ""
                else:
                    reason = (obstacle or "no idle GPU").split(" (")[0]  # the load changes all the time
                    self.tell(f"{len(waiting)} waiting: {reason}")
            time.sleep(CHECK_EVERY)

    def summary(self) -> bool:
        print("\nFinished")
        warn(self.cases)
        for c in self.cases:
            step = next_step(c)
            print(f"  {c.name:32}{'trained and evaluated' if step == 'done' else 'NOT FINISHED: ' + step}")
        return all(next_step(c) == "done" for c in self.cases)


def run(paper: Paper, args) -> None:
    if args.test_alert:
        if not alerts.send(paper.wandb_project, "Test alert from ./run auto", "Alerts work."):
            raise PaperError("couldn't send a W&B alert")
        print("Sent. If nothing arrives, turn on alerts in your W&B user settings.")
        return
    scheduler = Auto(paper, args)
    warn(scheduler.cases)
    waiting = scheduler.waiting()
    if args.dry_run:
        taken = gpus_in_use(scheduler.all)
        free = [g for g in idle_gpus(scheduler.allowed) if g not in taken]
        print(f"Idle GPUs: {', '.join(free) or 'none'}. CPU load {os.getloadavg()[0]:.0f} (limit {args.max_load:.0f}).")
        room = max(0, args.jobs - len(scheduler.running()))
        for k, case in enumerate(waiting):
            where = f"GPU {free[k]}" if k < min(room, len(free)) else "when there is room"
            print(f"  {next_step(case):9}{case.name:32}{where}")
        return
    for case in waiting:
        training.check_ready(case)
    if any(next_step(c) != "continue" for c in waiting) and uncommitted():
        raise PaperError("commit your changes to src/ and configs/ first, so the runs can be traced to a commit")
    scheduler.commit = git("rev-parse", "HEAD")
    lock = (ROOT / "outputs" / "auto.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise PaperError("`./run auto` is already running")
    say(f"{len(waiting)} to train or evaluate. Ctrl-C stops this script, not the trainings.")
    try:
        scheduler.loop()
    except KeyboardInterrupt:
        print("\nStopped looking for GPUs. Trainings that already started are still running: ./run status")
        return
    except Exception as e:
        scheduler.alert("./run auto crashed", f"Trainings that already started keep running.\n\n{type(e).__name__}: {e}")
        raise
    if not scheduler.summary():
        raise PaperError("some models aren't finished, see above")
