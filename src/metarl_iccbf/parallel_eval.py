"""What the three parallel evaluators share."""

from __future__ import annotations

import multiprocessing as mp
import queue
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from tqdm import tqdm


def run_chunks(worker: Callable, items: list, init: Callable, cfg: Any, n_workers: int, total: int, title: str) -> list:
    """worker(item) for every item, in parallel. An error, or a worker that dies, stops the evaluation."""
    ctx = mp.get_context("spawn")
    progress = ctx.Queue()
    with ProcessPoolExecutor(n_workers, mp_context=ctx, initializer=init, initargs=(progress, cfg)) as pool, \
            tqdm(total=total, desc=title, unit="ep", mininterval=5) as bar:
        futures = [pool.submit(worker, item) for item in items]
        try:
            while not all(f.done() for f in futures):
                if any(f.done() and f.exception() for f in futures):
                    break
                try:
                    bar.update(progress.get(timeout=0.2))
                except queue.Empty:
                    pass
            return [f.result() for f in futures]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def check_env(env: Any, expected: dict[str, Any] | None) -> None:
    """Stop unless the environment has these values (from configs/paper.yaml)."""
    wrong = []
    for name, want in (expected or {}).items():
        have = getattr(env, name)
        if not (have == want if isinstance(want, bool) else abs(have - want) <= 1e-3 * abs(want)):
            wrong.append(f"{name}: paper.yaml says {want}, the environment has {have}")
    if wrong:
        raise ValueError("the evaluation environment doesn't match paper.yaml: " + "; ".join(wrong))


def new_between(cfg: Any, episodes: int, steps: int, barriers: int) -> dict[str, np.ndarray]:
    """Arrays for what happens between control updates. Empty unless cfg.record_intersample."""
    if not cfg.record_intersample:
        return {}
    return {"h_between": np.full((episodes, steps, barriers), np.nan), "margins": np.full((episodes, steps, barriers), np.nan),
                "left_box": np.zeros((episodes, steps), dtype=np.int8)}


def save_between(arrays: dict[str, np.ndarray], env: Any, episode: int, step: int) -> None:
    if arrays:
        b = env.between
        arrays["h_between"][episode, step], arrays["margins"][episode, step], arrays["left_box"][episode, step] = b.h, b.margin, b.left_box


def merge_between(chunk_files: list, total: int) -> dict[str, np.ndarray]:
    """Put the chunks' arrays back in the bank's order."""
    out: dict[str, np.ndarray] = {}
    for file in chunk_files:
        with np.load(file) as d:
            for name in ("h_between", "margins", "left_box"):
                if name in d.files:
                    part = d[name]
                    out.setdefault(name, np.zeros((total, *part.shape[1:]), dtype=part.dtype))[d["idxs"]] = part
    return out
