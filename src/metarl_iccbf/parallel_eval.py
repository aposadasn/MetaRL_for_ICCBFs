"""What the three parallel evaluators share."""

from __future__ import annotations

import multiprocessing as mp
import queue
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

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
