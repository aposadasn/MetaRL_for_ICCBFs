import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
for path in (ROOT / "mosek.lic", ROOT / "media" / "mosek.lic"):
    if path.exists():
        os.environ.setdefault("MOSEKLM_LICENSE_FILE", str(path))


@pytest.fixture(scope="session")
def paper():
    from metarl_iccbf.paper.cases import Paper
    return Paper()
