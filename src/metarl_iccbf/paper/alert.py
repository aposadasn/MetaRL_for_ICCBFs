"""Send a W&B alert. W&B passes it on by email or Slack, as chosen in the W&B user settings."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

from metarl_iccbf.paper.cases import ROOT


def send(project: str, title: str, text: str, level: str = "ERROR") -> bool:
    """Runs on its own, with a time limit: a W&B problem must never stop `./run auto`."""
    try:
        return subprocess.run([sys.executable, "-m", "metarl_iccbf.paper.alert", project, title, text, level], cwd=ROOT,
                              check=False, stdin=subprocess.DEVNULL, capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def main() -> None:
    import wandb

    project, title, text, level = sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        # All alerts share one small run, apart from the trainings.
        run = wandb.init(project=project, id="auto-alerts", name="auto-alerts", resume="allow",
                         dir=os.environ.get("WANDB_DIR", tmp), settings=wandb.Settings(console="off"))
        run.alert(title=title[:63], text=text, level=level)  # W&B wants titles under 64 characters
        run.finish()


if __name__ == "__main__":
    main()
