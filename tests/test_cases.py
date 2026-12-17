"""configs/paper.yaml, and the checks that stop a wrong model or bank from being used."""
import copy
import inspect

import pytest

from metarl_iccbf.paper import train
from metarl_iccbf.paper.cases import Paper, PaperError, check_model
from metarl_iccbf.paper.evaluate import load_bank

NAMES = list(Paper().cases)


def model_config(case):
    """What a model trained exactly like the case would have saved."""
    s = {k: 1 if v == "unknown" else v for k, v in case.settings.items()}
    second = "vf" if case.algo == "ppo" else "qf"
    sizes = [s.pop("nodes")] * s.pop("layers")
    return {**s, "model_type": case.network, "net_arch": {"pi": sizes, second: list(sizes)}}


def test_all_original_models_are_listed(paper):
    assert sum(c.original for c in paper.cases.values()) == 24


@pytest.mark.parametrize("name", NAMES)
def test_trainer_accepts_every_setting(name, paper):
    fn, kwargs = train.trainer(paper[name])
    inspect.signature(fn).bind(**kwargs)
    assert "episode_len" not in kwargs
    assert kwargs["learning_rate"] == paper[name].settings["learning_rate"]


@pytest.mark.parametrize("name", NAMES)
def test_matching_model_is_accepted(name, paper):
    assert len(check_model(paper[name], model_config(paper[name]))) == sum(
        v == "unknown" and k in model_config(paper[name]) | {"layers": 0, "nodes": 0}
        and k not in ("seed", "num_env", "total_episodes", "learning_rate", "lr_type")
        for k, v in paper[name].settings.items())


@pytest.mark.parametrize("change", [{"gamma": 0.5}, {"batch_size": 14}, {"model_type": "gru"},
                                    {"net_arch": {"pi": [64, 64], "vf": [64, 32]}}, {"burn_in": None}])
def test_wrong_model_is_refused(change, paper):
    config = {**copy.deepcopy(model_config(paper["cc_mamba2_ppo"])), **change}
    with pytest.raises(PaperError, match="doesn't match"):
        check_model(paper["cc_mamba2_ppo"], config)


def test_wrong_algorithm_is_refused(paper):
    with pytest.raises(PaperError, match="SAC"):
        check_model(paper["docking_lstm_sac"], model_config(paper["docking_lstm_ppo"]))


@pytest.mark.parametrize("name, why", [("cc_mamba2_ppo", "original"), ("inspection_lstm_sac", "nobody recorded")])
def test_training_is_refused(name, why, paper):
    with pytest.raises(PaperError, match=why):
        train.check_ready(paper[name])


def test_cases_waiting_for_code_are_refused(paper):
    for case in paper.cases.values():
        if case.waiting_for:
            with pytest.raises(PaperError, match="can't run yet"):
                train.check_ready(case)


@pytest.mark.parametrize("name", ["cc_mamba2_ppo", "docking_mamba2_ppo", "inspection_mamba2_ppo"])
def test_banks_have_5000_episodes(name, paper):
    load_bank(paper[name], 5000)
    with pytest.raises(PaperError, match="5000 episodes"):
        load_bank(paper[name], 4999)


def test_misspelled_case_gives_a_hint(paper):
    with pytest.raises(PaperError, match="docking_mamba2_ppo"):
        paper["docking_mamba2"]
