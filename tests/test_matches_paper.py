"""A run is only reused if it is exactly what configs/paper.yaml describes."""
import dataclasses
import json
import zipfile

import pytest
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv
from test_cases import model_config

from metarl_iccbf.paper import auto, train
from metarl_iccbf.paper.cases import PaperError

NAME = "docking_mamba2_unfiltered"
STEPS = 19_997_600  # 20M, in whole rollouts of 28 x 100 steps


def write_model(path, case, steps, **change):
    config = {**model_config(case), "act_space": {"shape": [case.action_size]}, **change}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("config.json", json.dumps(config))
        z.writestr("training_state.json", json.dumps({"num_timesteps": steps}))


@pytest.fixture
def case(paper, tmp_path):
    """A case with a correct, finished run."""
    c = paper[NAME]
    c = dataclasses.replace(c, task=dataclasses.replace(c.task, runs=tmp_path))
    c.run_dir.mkdir()
    (c.run_dir / "settings.yaml").write_text(yaml.safe_dump(train.record(c), sort_keys=False))
    write_model(c.run_dir / "best_model.zip", c, 5_000_000)
    write_model(c.run_dir / "final_model.zip", c, STEPS)
    return c


def test_correct_run_is_not_trained_again(case, monkeypatch):
    assert train.problems(case) == [] and auto.next_step(case) == "evaluate"
    monkeypatch.setattr(train, "ROOT", case.task.runs)
    for restart in (False, True):
        with pytest.raises(PaperError, match="already trained, and matches"):
            train.train(case, restart=restart)


def mismatch(case, text):
    assert auto.next_step(case) == "MISMATCH"
    assert any(text in p for p in train.problems(case)), train.problems(case)


def test_too_few_steps(case):
    write_model(case.run_dir / "final_model.zip", case, 19_000_000)
    mismatch(case, "trained for 19,000,000 steps, not 19,997,600")


def test_other_setting_in_the_model(case):
    write_model(case.run_dir / "final_model.zip", case, STEPS, gamma=0.9)
    mismatch(case, "final_model.zip: gamma: paper.yaml says 0.995, the model has 0.9")


def test_model_trained_with_the_filter(case):
    write_model(case.run_dir / "best_model.zip", case, STEPS, act_space={"shape": [4]})
    mismatch(case, "wrong filter setting")


@pytest.mark.parametrize("key, value", [("learning_rate", 1e-4), ("seed", 0), ("num_env", 12), ("noise", True),
                                        ("filter", True)])
def test_other_setting_when_it_was_started(case, key, value):
    path = case.run_dir / "settings.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), key: value}))
    mismatch(case, f"{key}: paper.yaml says")


def test_other_noise_level(case):
    noise = {**case.task.environment, "thrust_mag_noise_frac": 0.05}
    changed = dataclasses.replace(case, task=dataclasses.replace(case.task, environment=noise))
    mismatch(changed, "environment: paper.yaml says")


def test_damaged_or_missing_files(case):
    (case.run_dir / "final_model.zip").write_bytes(b"half a file")
    mismatch(case, "final_model.zip is damaged")
    write_model(case.run_dir / "final_model.zip", case, STEPS)
    (case.run_dir / "best_model.zip").unlink()
    mismatch(case, "best_model.zip is missing")
    (case.run_dir / "settings.yaml").unlink()
    mismatch(case, "no settings.yaml")


def test_interrupted_run_with_other_settings_is_not_continued(case, monkeypatch):
    (case.run_dir / "final_model.zip").rename(case.run_dir / "latest_model.zip")
    monkeypatch.setattr(train, "state", lambda c: "stopped early")
    assert auto.next_step(case) == "continue"
    write_model(case.run_dir / "latest_model.zip", case, 100, n_epochs=3)
    mismatch(case, "n_epochs")


def test_original_models_match(paper):
    cases = [c for c in paper.cases.values() if c.original and c.checkpoint.exists()]
    if not cases:
        pytest.skip("the original models aren't on this machine")
    assert {c.name: train.problems(c) for c in cases if train.problems(c)} == {}


@pytest.mark.parametrize("name", ["cc_mamba2_ppo", "docking_mamba2_ppo", "docking_adv_mamba2_unfiltered",
                                  "inspection_mamba2_ppo", "inspection_mamba2_noise", "inspection_adv_mamba2_noise",
                                  "inspection_mamba2_unfiltered", "inspection_mamba2_unfiltered_penalty200",
                                  "docking_mamba2_unfiltered_shaping10"])
def test_environments_have_the_noise_in_the_yaml(name, paper):
    case = paper[name]
    family, adversarial = case.task.family, case.task.adversarial
    fast = (case.speed or {}).get("fast_margin", False)
    if family == "cc":
        from metarl_iccbf.cruise_control.env import RLCBFcontrol
        env = DummyVecEnv([lambda: RLCBFcontrol(dt=0.1)])
    elif family == "docking":
        from metarl_iccbf.docking.env import RLCBFcontrol
        env = DummyVecEnv([lambda: RLCBFcontrol(dt=0.5, adversarial=adversarial, tof=100.0 if adversarial else 50.0,
                                                use_filter=case.filter, fast_margin=fast,
                                                progress_shaping=case.progress_shaping or 0.0,
                                                shaping_gamma=case.settings["gamma"])])
    else:
        from metarl_iccbf.inspection.env import InspectionEnv
        env = DummyVecEnv([lambda: InspectionEnv(enable_param_randomisation=True, enableNoise=case.noise, adversarial=adversarial,
                                                 enableCBFtunning=case.filter, use_filter=case.filter,
                                                 fast_margin=fast, violation_penalty=case.violation_penalty or 1.0)])
    train.check_environment(case, env)
    key = list(case.task.environment)[-1]
    env.set_attr(key, 2 * case.task.environment[key])
    with pytest.raises(PaperError, match=key):
        train.check_environment(case, env)
    if family != "cc":
        env.set_attr(key, case.task.environment[key])
        env.set_attr("fast_margin", not fast)
        with pytest.raises(PaperError, match="fast_margin"):
            train.check_environment(case, env)


def test_only_new_cases_train_faster(paper):
    for case in paper.cases.values():
        if case.original:
            assert case.speed is None
            continue
        kwargs = train.trainer(case)[1]
        assert kwargs["eval_workers"] == {"cc": 10, "docking": 10, "inspection": 5}[case.task.family]
        assert kwargs.get("fast_margin") is (None if case.task.family == "cc" else True)
        assert train.record(case)["speed"] == case.speed


def test_violation_penalty(paper):
    case = paper["inspection_mamba2_unfiltered_penalty200"]
    assert train.trainer(case)[1]["violation_penalty"] == 200.0
    assert train.record(case)["violation_penalty"] == 200.0
    assert "violation_penalty" not in case.environment  # evaluation doesn't use the reward
    for name in ("inspection_mamba2_unfiltered", "inspection_mamba2_noise"):  # unchanged, so their runs still match
        assert "violation_penalty" not in train.trainer(paper[name])[1]
        assert "violation_penalty" not in train.record(paper[name])
    from metarl_iccbf.inspection.env import InspectionEnv
    env = DummyVecEnv([lambda: InspectionEnv(enable_param_randomisation=True, enableNoise=True, use_filter=False,
                                             fast_margin=True)])
    with pytest.raises(PaperError, match="violation_penalty: paper.yaml says 200.0, the environment has 1.0"):
        train.check_environment(case, env)
    with pytest.raises(PaperError, match="only for inspection"):
        paper._case("x", {"task": "docking", "network": "mamba2", "algo": "ppo", "recipe": "docking_mamba2_ppo",
                          "violation_penalty": 5.0}, __import__("yaml").safe_load(paper.path.read_text()))


def test_progress_shaping(paper):
    case = paper["docking_mamba2_unfiltered_shaping10"]
    assert train.trainer(case)[1]["progress_shaping"] == 10.0
    assert train.record(case)["progress_shaping"] == 10.0
    assert "progress_shaping" not in case.environment
    for name in ("docking_mamba2_unfiltered", "docking_mamba2_ppo"):
        assert "progress_shaping" not in train.trainer(paper[name])[1]
        assert "progress_shaping" not in train.record(paper[name])
    from metarl_iccbf.docking.env import RLCBFcontrol
    env = DummyVecEnv([lambda: RLCBFcontrol(dt=0.5, use_filter=False, fast_margin=True)])
    with pytest.raises(PaperError, match="progress_shaping: paper.yaml says 10.0"):
        train.check_environment(case, env)
    env = DummyVecEnv([lambda: RLCBFcontrol(dt=0.5, use_filter=False, fast_margin=True, progress_shaping=10.0)])
    with pytest.raises(PaperError, match="shaping_gamma"):
        train.check_environment(case, env)
