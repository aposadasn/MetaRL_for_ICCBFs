"""Save a training in progress, so it can carry on after an interruption.

`latest_model.zip` is a normal model file plus everything else training needs: optimizers,
random state, evaluation history and, for SAC, the replay buffer. It is replaced in one step,
so stopping during a save leaves the previous one intact. It's removed when training finishes.
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

NAME = "latest_model.zip"


class Progress:
    """Used by `learn()` in ppo.py and sac.py.

    The model provides `_extra_state()` (what `save()` leaves out), `_restore_extra(dict)` and
    `_restore_weights(dict)`.
    """

    def __init__(self, model, folder: str | None, total_timesteps: int, minutes: float):
        self.model, self.total, self.every = model, total_timesteps, 60 * minutes
        self.path = Path(folder) / NAME if folder else None
        self.last = time.monotonic()

    def resume(self, best_reward: float, eval_results: dict) -> tuple[float, dict]:
        """Continue an interrupted run if the folder has one. Returns its evaluation history."""
        if self.path is None or not self.path.exists():
            return best_reward, eval_results
        best_reward, eval_results = self.restore()
        print(f"Continuing from step {self.model.num_timesteps} of {self.total}", flush=True)
        self.last = time.monotonic()
        return best_reward, eval_results

    def save_if_due(self, best_reward: float, eval_results: dict) -> None:
        if self.path is not None and time.monotonic() - self.last >= self.every:
            self.save(best_reward, eval_results)
            self.last = time.monotonic()

    def finish(self) -> None:
        if self.path is not None and self.path.exists():
            self.model.save(self.path.with_name("final_model.zip"))  # before removing the only full save
            self.path.unlink()

    def save(self, best_reward: float, eval_results: dict) -> None:
        cuda = self.model.device.type == "cuda"
        extra = {
            "total_timesteps": self.total,
            "best_reward": best_reward,
            "eval_results": eval_results,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.model.device) if cuda else None,
            "numpy_rng": np.random.get_state(),
            "model": self.model._extra_state(),
        }
        tmp = self.path.with_suffix(".tmp")
        self.model.save(tmp)
        with zipfile.ZipFile(tmp, "a") as zf, zf.open("progress.pt", "w", force_zip64=True) as f:
            torch.save(extra, f)
        tmp.replace(self.path)

    def restore(self) -> tuple[float, dict]:
        """Load the saved state into the model. Stops if the settings changed."""
        model = self.model
        with zipfile.ZipFile(self.path) as zf:
            config = json.loads(zf.read("config.json"))
            state = json.loads(zf.read("training_state.json"))
            weights = torch.load(io.BytesIO(zf.read("policy.pt")), map_location=model.device, weights_only=True)
            # Written by this class in this run's own folder, and holds more than tensors.
            extra = torch.load(io.BytesIO(zf.read("progress.pt")), map_location="cpu", weights_only=False)
        mine: dict[str, Any] = json.loads(json.dumps(model._config))
        changed = sorted(k for k in mine.keys() | config.keys() if mine.get(k) != config.get(k))
        if extra["total_timesteps"] != self.total:
            changed.append("total_timesteps")
        if changed:
            raise ValueError(f"can't continue {self.path}: these settings changed: {', '.join(changed)}")
        model._restore_weights(weights)
        model._restore_extra(extra["model"])
        model.num_timesteps, model._n_updates = state["num_timesteps"], state["n_updates"]
        torch.set_rng_state(extra["torch_rng"])
        if extra["cuda_rng"] is not None and model.device.type == "cuda":
            torch.cuda.set_rng_state(extra["cuda_rng"], model.device)
        np.random.set_state(extra["numpy_rng"])
        return extra["best_reward"], extra["eval_results"]
