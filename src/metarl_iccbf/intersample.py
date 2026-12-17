"""Watching the barriers between two control updates (reviewer Q6).

The environments only look at the state when the control is updated. With record_intersample=True
they also look at POINTS moments in between, without changing the trajectory. The end of each period
counts too: a state that is unsafe there became unsafe before it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POINTS = 20
FRACTIONS = np.arange(1, POINTS + 1) / (POINTS + 1)  # of the sampling period, both ends left out


@dataclass
class Between:
    """What happened during one sampling period."""

    h: np.ndarray       # lowest value of each barrier during the period, its end included
    margin: np.ndarray  # the margin each barrier's constraint was given
    left_box: bool      # did the state leave the box the margin was computed for?


def left_box(start: np.ndarray, path: np.ndarray, half_width: np.ndarray) -> bool:
    """path: one state per column."""
    return bool((np.abs(path - np.asarray(start).reshape(-1, 1)) > np.asarray(half_width).reshape(-1, 1)).any())
