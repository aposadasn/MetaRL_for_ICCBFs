"""Quick checks during training, and the full evaluation after it."""
import json

import numpy as np
import pytest
from test_auto import end, world  # noqa: F401
from test_matches_paper import case, write_model  # noqa: F401

from metarl_iccbf.paper import auto, checks, evaluate, train
from metarl_iccbf.paper.cases import PaperError

GOOD = dict(episodes=200, safe_pct=97.0, completion_pct=90.0, full_coverage_pct=None, fuel={"mean": 5.0, "std": 1.0, "unit": "m/s"})


@pytest.fixture
def running(case, monkeypatch):  # noqa: F811
    at = {"now": 0.0}
    monkeypatch.setattr(checks, "ROOT", case.task.runs)
    monkeypatch.setattr(train, "state", lambda c: "training")
    monkeypatch.setattr(train, "progress", lambda c: at["now"])
    return case, at


def test_a_check_is_due_early_and_then_every_tenth(running):
    case, at = running
    due = []
    for now in np.arange(0, 1, 0.01):
        at["now"] = float(now)
        if checks.is_due(case):
            due.append(round(float(now), 2))
            checks.save(case, at=float(now), **GOOD, doubts=[], model_steps=1)
    assert len(due) == 10 and due[0] == 0.02 and due[-1] >= 0.9


def test_a_failed_check_waits_for_the_next_tenth(running):
    case, at = running
    at["now"] = 0.31
    assert checks.is_due(case)
    checks.save(case, at=0.31, error="x")
    assert not checks.is_due(case)
    at["now"] = 0.41
    assert checks.is_due(case)


def test_no_check_of_a_finished_run(running, monkeypatch):
    case, at = running
    at["now"] = 0.5
    monkeypatch.setattr(train, "state", lambda c: "trained")
    assert not checks.is_due(case)


def test_only_real_faults_are_doubts(paper):
    filtered, unfiltered = paper["docking_lstm_mamba2_settings"], paper["docking_mamba2_unfiltered"]
    unsafe, still = {**GOOD, "safe_pct": 40.0}, {**GOOD, "fuel": {**GOOD["fuel"], "mean": 0.0}}
    assert checks.doubts(filtered, GOOD) == [] == checks.doubts(unfiltered, unsafe)
    assert "filter on" in checks.doubts(filtered, unsafe)[0]
    assert "thrusters" in checks.doubts(unfiltered, still)[0]


def test_check_saves_its_result_or_why_it_failed(running, monkeypatch):
    case, at = running
    at["now"] = 0.2
    monkeypatch.setattr(checks, "bank", lambda c: None)
    monkeypatch.setattr(checks, "run_evaluator", lambda c, model, *a: model.stat())
    monkeypatch.setattr(checks, "summarize", lambda *a: dict(GOOD))
    assert checks.check(case, 1)["model_steps"] == 5_000_000
    monkeypatch.setattr(checks, "summarize", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        checks.check(case, 1)
    first, second = checks.history(case)
    assert first["safe_pct"] == 97.0 and "ZeroDivisionError" in second["error"]
    assert "CHECK FAILED" in checks.describe(second) and "safe 97%" in checks.describe(first)
    assert [p.name for p in case.run_dir.glob("check_*")] == []


@pytest.mark.parametrize("name", ["cc_mamba2_ppo", "docking_mamba2_ppo", "inspection_mamba2_ppo"])
def test_quick_episodes_are_like_the_papers_but_not_the_same(name, paper, monkeypatch, tmp_path):
    case = paper[name]
    monkeypatch.setattr(checks, "ROOT", tmp_path)
    quick, full = np.load(checks.bank(case), allow_pickle=True), np.load(case.task.bank, allow_pickle=True)
    for key in full.files:
        if full[key].shape[:1] == (5000,) and full[key].dtype.kind == "f":
            assert quick[key].shape == (200, *full[key].shape[1:])
            low, high = full[key].min(axis=0), full[key].max(axis=0)
            room = 0.02 * (high - low) + 1e-9
            assert (quick[key] >= low - room).all() and (quick[key] <= high + room).all(), key
    key = "meta_params" if name.startswith("cc") else "m_vec"
    assert not np.isin(quick[key], full[key]).any()


# ---------------------------------------------------------------- full evaluation

def test_finished_model_still_needs_its_evaluation(case, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(type(case), "result_dir", property(lambda c: tmp_path / "results" / c.name))
    assert auto.next_step(case) == "evaluate"
    case.result_dir.mkdir(parents=True)
    (case.result_dir / "summary.json").write_text(json.dumps({"model_sha256": evaluate.file_hash(case.checkpoint)}))
    assert auto.next_step(case) == "done"
    write_model(case.checkpoint, case, 6_000_000)  # another model than the one that was evaluated
    assert auto.next_step(case) == "evaluate"
    with evaluate.only_one(case):
        assert auto.next_step(case) == "evaluating"
        with pytest.raises(PaperError, match="already being evaluated"), evaluate.only_one(case):
            pass
    assert auto.next_step(case) == "evaluate"


def test_evaluation_comes_right_after_the_training(world):  # noqa: F811
    world.step(), world.step()
    end(world, "inspection_mamba2_noise", "trained", 1.0)
    world.step()
    name, gpu, process, command = world.started[-1]
    assert (name, command[command.index("metarl_iccbf.paper") + 1]) == ("inspection_mamba2_noise", "eval")
    assert len(world.started) == 3 and world.alerts == []
    world.evaluated.add(name)
    process.code = 0
    world.step()
    assert world.alerts == ["inspection_mamba2_noise is trained and evaluated"]
    assert world.started[-1][0] == "docking_adv_mamba2_unfiltered"


def test_failed_evaluation_is_tried_twice_and_doesnt_stop_the_rest(world):  # noqa: F811
    world.step()
    end(world, "inspection_mamba2_noise", "trained", 1.0)
    for _ in range(2):
        world.step()
        assert world.started[-1][0] == "inspection_mamba2_noise"
        world.started[-1][2].code = 1
    world.step()
    assert world.alerts == ["inspection_mamba2_noise: evaluation failed"] * 2
    assert world.started[-1][0] == "docking_mamba2_unfiltered"


def test_quick_checks_run_one_at_a_time_and_alert_once_about_a_doubt(world, monkeypatch):  # noqa: F811
    name = "docking_mamba2_unfiltered"
    records = []
    monkeypatch.setattr(checks, "is_due", lambda c: c.name == name)
    monkeypatch.setattr(checks, "history", lambda c: records)
    monkeypatch.setattr(checks, "save", lambda c, **r: records.append(r))
    world.auto.quick_checks(), world.auto.quick_checks()
    assert [s[0] for s in world.started] == [name]
    for doubt in ([], ["it never uses its thrusters"], ["it never uses its thrusters"]):
        records.append({"at": 0.1, "model_steps": 1, "doubts": doubt, **GOOD})
        world.started[-1][2].code = 0
        world.auto.quick_checks()
    assert world.alerts == [f"{name} may have a problem"] and len(world.started) == 4
    world.started[-1][2].code = -9  # killed without a word
    world.auto.quick_checks()
    assert "error" in records[-1] and world.alerts[-1] == f"{name}: quick check failed"
