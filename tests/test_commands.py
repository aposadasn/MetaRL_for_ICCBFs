"""Train and evaluate for real, but briefly. Slow and needs a GPU: pytest -m slow"""
import os
import subprocess

import pytest
from conftest import ROOT

pytestmark = pytest.mark.slow
# Together these cover every trainer, network, algorithm and task.
CASES = ["cc_mamba2_ppo", "cc_lstm_ppo", "docking_mamba2_ppo", "docking_adv_gru_ppo", "docking_lstm_sac",
         "docking_lstm_mamba2_settings", "inspection_lstm_ppo", "inspection_adv_mamba2_ppo",
         "docking_adv_lstm_unfiltered", "inspection_mamba2_unfiltered"]


@pytest.mark.parametrize("case", CASES)
def test_train_then_evaluate(case):
    for command in (["train", case, "--quick"], ["eval", case, "--quick-model", "--episodes", "3", "--workers", "1"]):
        r = subprocess.run([ROOT / "run", *command], capture_output=True, text=True, timeout=1800, env=dict(os.environ))
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
