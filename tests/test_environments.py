"""Each environment must still behave exactly as it did when the paper's models were trained."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
CASES = ["cc", "docking", "docking_adv", "inspection", "inspection_adv", "inspection_noise"]


@pytest.fixture(scope="module")
def running(tmp_path_factory):
    """Start all rollouts together. Each needs its own process: they share global solver state."""
    out = tmp_path_factory.mktemp("rollouts")
    env = dict(os.environ, PYTHONPATH=str(HERE.parent / "src"), CUDA_VISIBLE_DEVICES="")
    return {c: (subprocess.Popen([sys.executable, HERE / "rollout.py", c, out / f"{c}.npz"], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), out / f"{c}.npz")
            for c in CASES}


@pytest.mark.parametrize("case", CASES)
def test_same_as_reference(case, running):
    process, path = running[case]
    output = process.communicate(timeout=300)[0]
    assert process.returncode == 0, output
    new, ref = np.load(path), np.load(HERE / "reference" / f"{case}.npz")
    assert np.array_equal(new["D"], ref["D"]), "episodes end at different steps"
    for key, what in (("A", "actions"), ("O", "observations"), ("R", "rewards")):
        assert new[key].shape == ref[key].shape, what
        np.testing.assert_allclose(new[key], ref[key], rtol=1e-6, atol=1e-8, err_msg=what)
