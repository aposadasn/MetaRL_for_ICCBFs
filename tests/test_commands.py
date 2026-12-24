"""Train and evaluate for real, but briefly. Slow and needs a GPU: pytest -m slow"""
import os
import subprocess

import pytest
from conftest import ROOT

pytestmark = pytest.mark.slow
# Together these cover every trainer, network, algorithm and task.
CASES = ["cc_mamba2_ppo", "cc_lstm_ppo", "docking_mamba2_ppo", "docking_adv_gru_ppo", "docking_lstm_sac",
         "docking_lstm_mamba2_settings", "inspection_lstm_ppo", "inspection_adv_mamba2_ppo",
         "docking_adv_lstm_unfiltered", "inspection_mamba2_unfiltered", "inspection_adv_transformer_ppo",
         "docking_adv_mamba2_unfiltered_shaping50", "cc_transformer_ppo", "docking_adv_transformer_ppo",
         "docking_gru_shaping50", "docking_mamba2_seed1"]


@pytest.mark.parametrize("case", CASES)
def test_train_then_evaluate(case):
    for command in (["train", case, "--quick"], ["eval", case, "--quick-model", "--episodes", "3", "--workers", "1"]):
        r = subprocess.run([ROOT / "run", *command], capture_output=True, text=True, timeout=1800, env=dict(os.environ))
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


@pytest.mark.parametrize("case", ["cc_mamba2_ppo", "docking_mamba2_ppo", "inspection_mamba2_ppo"])
def test_margin_study(case):
    """Uses the paper's own models, so it's skipped where they aren't downloaded."""
    from metarl_iccbf.paper.cases import Paper
    if not Paper()[case].checkpoint.exists():
        pytest.skip("the model isn't here")
    r = subprocess.run([ROOT / "run", "margin", case, "--episodes", "2", "--workers", "1"], capture_output=True, text=True,
                       timeout=1800, env=dict(os.environ))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "violated between updates" in r.stdout
