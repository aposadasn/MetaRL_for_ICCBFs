"""Fuel, safety and completion on small examples worked out by hand."""
import numpy as np
import pytest
from scipy.io import savemat

from metarl_iccbf.paper.metrics import episode_metrics, summarize
from metarl_iccbf.paper.report import sig


def test_cruise_control(paper, tmp_path):
    # Episode 0 is safe for 3 steps. Episode 1 breaks the constraint at step 2 of 4.
    # Values after the last step must be ignored.
    savemat(tmp_path / "m.mat", dict(
        hs=np.array([[5, 4, 3, -9], [5, -1, 2, 2]], float)[:, :, None],
        uOpts=np.array([[1, -2, 3, 100], [1, 1, 1, 1]], float)[:, :, None], steps_taken=[3, 4]))
    m = episode_metrics(paper.tasks["cc"], tmp_path / "m.mat")
    assert m["safe"].tolist() == [100, 0]
    np.testing.assert_allclose(m["fuel"], [0.6, 0.4])
    np.testing.assert_allclose(m["fuel_until_violation"], [0.6, 0.2])
    s = summarize(paper.tasks["cc"], tmp_path / "m.mat")
    assert (s["safe_pct"], s["completion_pct"], s["episodes"]) == (50, None, 2)


def test_docking(paper, tmp_path):
    savemat(tmp_path / "m.mat", dict(
        hs=np.array([[1, 1], [1, -1]], float), uOptmag=np.array([[0.2, 0.2], [0.1, 0.3]]), steps_taken=[2, 2],
        m_vec=[1000.0, 2000.0], docked=[1, 0]))
    m = episode_metrics(paper.tasks["docking"], tmp_path / "m.mat")
    np.testing.assert_allclose(m["fuel"], [0.2, 0.1])  # kN / kg to m/s
    assert m["safe"].tolist() == [100, 0] and m["complete"].tolist() == [100, 0]


@pytest.mark.parametrize("distance, sun, safe", [(20, 1, 100), (14.9, 1, 0), (801, 1, 0), (20, -0.1, 0)])
def test_inspection(distance, sun, safe, paper, tmp_path):
    states = np.zeros((2, 2, 6))
    states[:, :, 0] = 20
    states[1, 1, 0] = distance
    h_sun = np.ones((2, 2))
    h_sun[1, 1] = sun
    savemat(tmp_path / "m.mat", dict(
        states=states, steps_taken=[2, 2], u_safe=np.tile([3.0, 4.0, 0.0], (2, 2, 1)), m_vec=[10.0, 20.0], h_sun=h_sun,
        num_inspected=[[50, 100], [50, 80]], R_C_vec=[10.0, 10.0], R_D_vec=[5.0, 5.0], R_MAX_vec=[800.0, 800.0]))
    m = episode_metrics(paper.tasks["inspection"], tmp_path / "m.mat")
    np.testing.assert_allclose(m["fuel"], [10, 5])
    assert m["safe"].tolist() == [100, safe]
    assert m["complete"].tolist() == [100, 80] and m["full_coverage"].tolist() == [100, 0]


@pytest.mark.parametrize("x, text", [(6.6, "6.60"), (0.4404, "0.440"), (98.84, "98.8"), (0, "0.00"), (100, "100"), (99.97, "100"), (1234.5, "1230")])
def test_rounding_like_the_paper(x, text):
    assert sig(x) == text
