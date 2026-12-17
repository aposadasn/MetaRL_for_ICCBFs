"""./run todo and ./run auto."""
from types import SimpleNamespace

import pytest

from metarl_iccbf.paper import auto, train
from metarl_iccbf.paper.cases import PaperError

GPUS = "0, GPU-a, 1433, 18\n1, GPU-b, 19, 0\n2, GPU-c, 45, 0\n3, GPU-d, 19, 30\n4, GPU-e, 900, 0\n5, GPU-f, [N/A], 0\n"


def test_idle_gpu_needs_no_process_little_memory_and_no_use():
    found = auto.parse_gpus(GPUS, "GPU-a, 100\nGPU-b, 200\n")
    assert [g.index for g in found if g.idle] == ["2"]


def test_gpu_must_be_idle_every_time(monkeypatch):
    looks = iter([["1", "2", "10"], ["2", "10"], ["1", "2", "10"]])
    monkeypatch.setattr(auto, "read_gpus", lambda: [auto.Gpu(i, 0, 0, 0) for i in next(looks)])
    assert auto.idle_gpus(looks=3, pause=0) == ["2", "10"]


def test_allowed_gpus(monkeypatch):
    monkeypatch.setattr(auto, "read_gpus", lambda: [auto.Gpu(i, 0, 0, 0) for i in "123"])
    assert auto.idle_gpus(["2", "7"], looks=1) == ["2"]


def test_list_is_trainable(paper):
    cases = auto.wanted(paper, optional=True)
    assert len({c.name for c in cases}) == len(cases)
    for case in cases:
        train.check_ready(case)


def test_every_new_model_is_listed(paper):
    assert {c.name for c in auto.wanted(paper, True)} == {c.name for c in paper.cases.values() if not c.original}


@pytest.fixture
def world(monkeypatch, paper, tmp_path):
    """Fake trainings: a case is in the state this dict says, and `start` is only recorded."""
    w = SimpleNamespace(state={}, progress={}, idle=["4", "5"], load=0.0, started=[], clock=1e6)
    monkeypatch.setattr(train, "state", lambda c: w.state.get(c.name, "trained" if c.original else "not trained"))
    monkeypatch.setattr(train, "progress", lambda c: w.progress.get(c.name, 0.0))
    monkeypatch.setattr(auto, "next_step", lambda c: {"not trained": "start", "stopped early": "continue",
                                                      "trained": "done", "training": "running"}[train.state(c)])
    monkeypatch.setattr(auto, "idle_gpus", lambda allowed: w.idle)
    monkeypatch.setattr(auto, "gpus_in_use", lambda cases: set())
    monkeypatch.setattr(auto, "ROOT", tmp_path)
    monkeypatch.setattr(auto.os, "getloadavg", lambda: (w.load, 0, 0))
    monkeypatch.setattr(auto.time, "monotonic", lambda: w.clock)

    class Process:
        def __init__(self, command, **_):
            self.code = None
            w.started.append((command[2], command[command.index("--gpu") + 1], self, command))
            w.state[command[2]] = "training"

        def poll(self):
            return self.code
    monkeypatch.setattr(auto.subprocess, "Popen", Process)
    w.auto = auto.Auto(paper, SimpleNamespace(optional=False, gpus=None, jobs=2, max_load=32, no_wandb=False))
    w.auto.commit = "abc"

    def step():
        w.auto.collect()
        waiting, obstacle = w.auto.waiting(), w.auto.obstacle()
        gpu = None if obstacle else w.auto.free_gpu()
        if waiting and gpu:
            w.auto.start(waiting[0], gpu)
        w.clock += 1000
        return obstacle
    w.step = step
    return w


def test_starts_in_order_on_different_gpus_and_respects_the_limit(world):
    world.step(), world.step()
    assert [s[:2] for s in world.started] == [("inspection_mamba2_noise", "4"), ("docking_mamba2_unfiltered", "5")]
    assert "2 trainings running" in world.step()
    assert len(world.started) == 2


def test_waits_for_cpu_and_for_the_last_start(world):
    world.load = 40
    assert "CPU is busy" in world.step()
    world.load = 1
    world.step()
    world.clock -= 1000 - 10
    assert "start up" in world.auto.obstacle()


def end(world, name, state, progress):
    world.state[name], world.progress[name] = state, progress
    next(s[2] for s in reversed(world.started) if s[0] == name).code = 0 if state == "trained" else 1


def test_interrupted_run_is_continued_first(world):
    world.step()
    end(world, "inspection_mamba2_noise", "stopped early", 0.4)
    world.step()
    assert world.started[-1][0] == "inspection_mamba2_noise" and "--continue" in world.started[-1][3]


def test_gives_up_after_failures_without_progress(world):
    for _ in range(2):
        world.step()
        assert world.started[-1][0] == "inspection_mamba2_noise"
        end(world, "inspection_mamba2_noise", "stopped early", 0.0)
    world.step()
    assert world.started[-1][0] == "docking_mamba2_unfiltered"


def test_run_stopped_by_hand_is_left_alone(world, monkeypatch):
    world.step()
    end(world, "inspection_mamba2_noise", "stopped early", 0.4)
    monkeypatch.setattr(world.auto, "stopped_by_hand", lambda c: c.name == "inspection_mamba2_noise")
    world.step()
    assert world.started[-1][0] == "docking_mamba2_unfiltered"


def test_only_stopped_runs_with_a_save_can_continue(paper, monkeypatch):
    monkeypatch.setattr(train, "state", lambda c: "trained")
    with pytest.raises(PaperError, match="can't be continued"):
        train.continue_training(paper["docking_mamba2_unfiltered"])
