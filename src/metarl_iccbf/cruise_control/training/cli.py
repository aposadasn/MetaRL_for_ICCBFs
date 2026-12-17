"""Command line for cruise control training.

Usage::

    python -m metarl_iccbf.cruise_control.training.cli --model mamba2 --num-env 28 --total-episodes 100000
"""

from metarl_iccbf.cruise_control.training.train import main

if __name__ == "__main__":
    main()
