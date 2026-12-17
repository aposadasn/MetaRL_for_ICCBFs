"""Load configs/paper.yaml and compare a model's settings with it."""

from __future__ import annotations

import json
import os
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

CODE_ROOT = Path(__file__).resolve().parents[3]
# Training runs from a frozen copy of the code, so the project folder is passed in separately.
ROOT = Path(os.environ.get("METARL_ROOT") or CODE_ROOT).resolve()
RESULTS = ROOT / "outputs" / "paper_results"
UNKNOWN = "unknown"

COMMON = {"seed", "num_env", "total_episodes", "episode_len", "layers", "nodes",
          "learning_rate", "lr_type", "gamma", "ent_coef", "burn_in", "batch_size"}
ALGO = {
    "ppo": {"gae_lambda", "clip_range", "target_kl", "n_epochs", "n_steps"},
    "sac": {"tau", "target_entropy", "ent_coef_min", "buffer_size", "chunk_len",
            "learning_starts", "train_freq", "gradient_steps"},
}
NETWORK = {
    "mamba2": {"mamba_d_model", "mamba_d_state", "mamba_d_conv", "mamba_expand", "mamba_headdim"},
    "lstm": {"hidden_size"},
    "gru": {"hidden_size"},
}
# Not saved in checkpoints, so they can't be checked against an old model.
NOT_IN_CHECKPOINT = {"seed", "num_env", "total_episodes", "episode_len", "learning_rate", "lr_type"}
NETWORK_LABEL = {"mamba2": "Mamba2", "lstm": "LSTM", "gru": "GRU"}


class PaperError(Exception):
    """A problem to show the user as one line."""


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    dt: float
    tof: float
    bank: Path
    runs: Path
    fuel_unit: str

    @property
    def family(self) -> str:
        return self.id.removesuffix("_adv")

    @property
    def adversarial(self) -> bool:
        return self.id.endswith("_adv")


@dataclass(frozen=True)
class Case:
    name: str
    task: Task
    network: str
    algo: str
    settings: dict[str, Any]
    run: str
    original: bool
    wandb: Optional[str] = None
    noise: bool = False
    filter: bool = True
    waiting_for: Optional[str] = None
    note: Optional[str] = None
    published: Optional[list] = None

    @property
    def label(self) -> str:
        return f"{NETWORK_LABEL[self.network]}+{self.algo.upper()}"

    @property
    def run_dir(self) -> Path:
        return self.task.runs / self.run

    @property
    def checkpoint(self) -> Path:
        return self.run_dir / "best_model.zip"

    @property
    def result_dir(self) -> Path:
        return RESULTS / self.name

    @property
    def unknown(self) -> list[str]:
        return sorted(k for k, v in self.settings.items() if v == UNKNOWN)


class Paper:
    def __init__(self, path: Optional[Path] = None):
        self.path = path or CODE_ROOT / "configs" / "paper.yaml"
        raw = yaml.safe_load(self.path.read_text())
        self.wandb_project: str = raw["wandb_project"]
        self.episodes_per_bank: int = raw["episodes_per_bank"]
        self.tables: dict = raw["tables"]
        self.figures: dict = raw["figures"]
        self.tasks = {
            k: Task(id=k, **{**t, "bank": ROOT / t["bank"], "runs": ROOT / t["runs"]})
            for k, t in raw["tasks"].items()
        }
        self.cases = {k: self._case(k, dict(c), raw) for k, c in raw["cases"].items()}

        folders = [c.run_dir for c in self.cases.values()]
        if len(set(folders)) != len(folders):
            raise PaperError("two cases in paper.yaml use the same run folder")
        used = [c for t in self.tables.values() for row in t for c in row["cases"]]
        used += [c for f in self.figures.values() for c in f["cases"]]
        for name in used:
            self[name]

    def __getitem__(self, name: str) -> Case:
        if name not in self.cases:
            close = [c for c in self.cases if name in c]
            hint = f" Did you mean: {', '.join(close)}?" if close else " See ./run status."
            raise PaperError(f"no case called '{name}'.{hint}")
        return self.cases[name]

    def _case(self, name: str, c: dict, raw: dict) -> Case:
        task, network, algo = self.tasks[c.pop("task")], c.pop("network"), c.pop("algo")
        settings = {**raw["recipes"][c.pop("recipe")], **raw["networks"][task.id][network], **c.pop("change", {})}
        expected = COMMON | ALGO[algo] | NETWORK[network]
        if set(settings) != expected:
            raise PaperError(f"{name} in paper.yaml: missing {sorted(expected - set(settings))}, "
                             f"not used {sorted(set(settings) - expected)}")
        return Case(name=name, task=task, network=network, algo=algo, settings=settings,
                    original="run" in c, run=c.pop("run", name), **c)


def differences(settings: dict[str, Any], config: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Compare a case's settings with a model's saved config.

    Returns (differences, values the case lists as unknown but the model knows).
    """
    config = dict(config)
    heads = config.get("net_arch") or {}
    sizes = heads.get("pi") or []
    config.update(layers=len(sizes), nodes=sizes[0] if sizes else None)
    wrong, found = [], []
    if len({tuple(v) for v in heads.values()} | {(config["nodes"],) * len(sizes)}) != 1:
        wrong.append(f"layer sizes are {heads}")
    for key, want in settings.items():
        if key in NOT_IN_CHECKPOINT:
            continue
        have = config.get(key, "not saved")
        if want == UNKNOWN:
            found.append(f"{key} = {have}")
        elif isinstance(want, (int, float)) and isinstance(have, (int, float)):
            if abs(want - have) > 1e-9 * max(1.0, abs(want)):
                wrong.append(f"{key}: paper.yaml says {want}, the model has {have}")
        elif want != have:
            wrong.append(f"{key}: paper.yaml says {want}, the model has {have}")
    return wrong, found


def read_checkpoint(path: Path) -> tuple[dict, dict]:
    """Settings and training progress stored in a model file."""
    with zipfile.ZipFile(path) as z:
        config = json.loads(z.read("config.json"))
        state = json.loads(z.read("training_state.json")) if "training_state.json" in z.namelist() else {}
    return config, state


def check_model(case: Case, config: dict) -> list[str]:
    """Stop if a model isn't the one the case describes. Returns the values that were unknown."""
    wrong, found = differences(case.settings, config)
    if config.get("model_type", case.network) != case.network:
        wrong.insert(0, f"network: paper.yaml says {case.network}, the model has {config['model_type']}")
    if ("gae_lambda" in config) != (case.algo == "ppo"):
        wrong.insert(0, f"the model wasn't trained with {case.algo.upper()}")
    if wrong:
        raise PaperError(f"{case.name}: the model doesn't match paper.yaml:\n  " + "\n  ".join(wrong))
    return found


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if r.returncode:
        raise PaperError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def uncommitted() -> list[str]:
    """Changes to the code or case file that aren't committed."""
    return git("status", "--porcelain", "--", "src", "configs").splitlines()
