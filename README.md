<p align="center">
  <img src="media/header.drawio.png" alt="Demo header" width="100%">
</p>

<p align="center">
  <b>Robust & fuel-efficient autonomy for spacecraft proximity operations</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Spacecraft%20RPO-blue">
  <img src="https://img.shields.io/badge/Safety-ICCBFs-green">
  <img src="https://img.shields.io/badge/Learning-Meta--RL-orange">
</p>

---

## Overview

This repository contains the reference implementation for **Meta-Reinforcement Learning–aided Input-Constrained Control Barrier Functions (ICCBFs)** applied to **safety-critical spacecraft proximity operations**, including:

- Cruise control for a chaser car following a constant speed target
- Approaching and docking with a rotating spacecraft
- Completing an on-orbit inspection task with keep-out, keep-in, and illumination constraints

The framework combines:
- **Empirical, input-aware safety guarantees** via ICCBFs  
- **Long-horizon performance awareness** via meta-learned class-𝒦 parameters  
- **Expansion of the viability kernel beyond conservative invariant sets** 
- - **Robustness to hidden parameters and noise** accomplished by using recurrent neural networks

The result is **non-greedy, fuel-efficient, robust, and safe autonomy** for realistic rendezvous and proximity operation missions.

---

## Demos (Real rollouts)

### Cruise Control (Input-constrained safety)
![Demo](media/CCGif.gif)


---

### Docking & Final Approach
![Demo](media/docking.gif)


---

### Autonomous Inspection (KOZ, KIZ, Sun constraints)

This is my favourite test case. The first result has no ICCBF tuning and achieves the inspection score very fast, but at a high fuel cost. The second one shows ICCBF tuning with MLP, which is not very successful. It lowers fuel consumption at the cost of an inspection score. The last one is where ICCBF is tuned by RNN Here, the RNN is able to both lower the fuel consumption while still satisfying full inspection 75% of the time. The inspection takes longer, of course, compared to the first case, but it reaches completion. This defines a nongreedy control barrier system.

![Demo](media/inspectionuRL.gif)
*Figure: ICCBF inspection trajectories where only the nominal control is determined by RL. No ICCBF tuning. Cyan indicates task completion; blue indicates in-progress inspection.*



![Demo](media/inspectionNN.gif)
*Figure: NN-tuned ICCBF inspection trajectories. Cyan indicates task completion; blue indicates in-progress inspection.*


![Demo](media/inspectionRNN.gif)
*Figure: RNN-tuned ICCBF inspection trajectories. Cyan indicates task completion; blue indicates in-progress inspection.*




---

## Installation

### Prerequisites

- Python 3.11 or 3.12
- NVIDIA GPU with driver ≥ 520 (RTX 3090 / 4090 / A100 all work)
- conda / miniconda **or** [uv](https://docs.astral.sh/uv/getting-started/installation/)

---

### Option A — conda (recommended for workstations)

```bash
# Clone the repository
git clone https://github.com/<your-username>/MetaRL_for_ICCBFs.git
cd MetaRL_for_ICCBFs

# Create env, install all deps, build CUDA extensions from source
bash setup_conda.sh

# Activate
conda activate metarl-iccbf
```

`setup_conda.sh` automatically:
1. Creates a Python 3.11 env with `cuda-nvcc=12.8` (matches `torch+cu128`)
2. Installs PyTorch from the official `whl/cu128` index
3. Builds `causal-conv1d` and `mamba-ssm` **from source** against the installed torch (avoids pre-built wheel ABI mismatches)
4. Installs all remaining project dependencies

> **Note:** `mosek` is installed but requires a separate licence to run its solvers. `mujoco-py` is omitted — it is deprecated and not used.

---

### Option B — uv

```bash
# Install dependencies
uv sync

# (Optional) Install gymnasium rendering extras (pygame, box2d)
uv sync --extra envs

# (Optional) Install dev tools (pytest, ruff)
uv sync --extra dev
```

If mamba-ssm needs to build from source (no matching wheel), set `CUDA_HOME`:

```bash
CUDA_HOME=/usr/local/cuda-12.8 uv sync
```

---

### Verify installation

```bash
# conda
conda activate metarl-iccbf
python -c "import metarl_iccbf; import mamba_ssm; import torch; print('All good')"

# uv
uv run python -c "import metarl_iccbf; import mamba_ssm; import torch; print('All good')"
```

---

## Running the paper's models

Every model in the paper is listed in `configs/paper.yaml` with its full settings, its files, and the table or figure it feeds. One command runs them:

```bash
./run status                          # every model: trained? evaluated?
./run show docking_mamba2_ppo         # one model's settings and files
./run train docking_lstm_mamba2_settings --gpu 5
./run eval docking_mamba2_ppo --gpu 4 # on the paper's 5000 episodes
./run queue CASE CASE ... --gpu 5     # train and evaluate several in order
./run report                          # build the tables and figures
./run todo                            # which models need retraining, and why
./run auto                            # find idle GPUs, then train and evaluate them all
./run check CASE --gpu 4              # quick evaluation of a model that is still training
./run margin --gpu 4                  # with and without the inter-sample margin (Table 9)
./run timing                          # time of a complete guidance step (Table 10)
```

It needs a [MOSEK](https://www.mosek.com) licence: put `mosek.lic` in the project folder or in `media/`, or set `MOSEKLM_LICENSE_FILE`. Git ignores the file. The command uses the `iccbf` conda environment; set `PYTHON` to use another one.

**Try it first.** `./run train CASE --quick` does one short learning step, and `./run eval CASE --episodes 8` evaluates a few episodes. Both save to `outputs/paper_quick/`, which the report never reads.

**Training** needs a clean commit. The run uses its own copy of that commit, so you can keep editing while it trains. Training logs to Weights & Biases unless you add `--no-wandb`. Long runs should go in `tmux`.

**Retraining everything on the list.** `./run auto` trains what `./run todo` lists, two at a time, on GPUs that nobody is using. Start it in `tmux`. Useful options: `--dry-run` shows what it would do, `--gpus 4,5` limits it to those GPUs, `--jobs 1` trains one at a time, and `--optional` adds the optional models. Ctrl-C stops the script but not the trainings, and you can start it again at any time. The list is `retrain` in `configs/paper.yaml`.

**If a training stops,** nothing much is lost. PPO saves its full state every 10 minutes and SAC every 30, in `latest_model.zip`. `./run auto` carries on from there by itself, or use `./run train CASE --continue`. `./run stop CASE` stops one on purpose.

**Repeating a run.** The seed in `configs/paper.yaml` sets everything random in a training: the network, the policy's actions, starting positions, vehicle parameters and noise. LSTM models repeat exactly on the CPU. Mamba2 models come out slightly different each time because of rounding on the GPU, and so does a run that was interrupted and continued. The paper's original models were trained before the simulations were seeded, so they can't be repeated exactly. Evaluations always repeat.

**Faster training.** New models train with `speed` in `configs/paper.yaml`; the paper's original models didn't. The evaluation during training runs its episodes side by side in worker processes instead of one after another. It is just as often, has the same number of episodes, and uses the same rule to choose the best model, and the episodes are the same except for the noise, which each episode now draws from a stream of its own. Docking and inspection also use a compiled version of the inter-sample margin, which is about 35 times faster and agrees with the old one to about 14 digits. A docking PPO update takes about half as long. Both are switches that are off by default: `eval_workers` in the trainers' `learn()` and `fast_margin` in the docking and inspection environments.

**Checks while training.** While `./run auto` is running, it evaluates each model in training on 200 quick episodes, after 2% of the training and then after every 10%. They are drawn like the paper's 5000 but are other episodes, and no model is ever chosen with them. A check only reads the saved model, so it can't change or stop the training. `./run status` shows the latest one, and `checks.jsonl` in the run folder has them all. You get an alert if a check fails, if a model with the filter is safe in less than 80% of the episodes, or if a model never uses its thrusters.

**Evaluation after training.** When a model is finished, `./run auto` evaluates it on the paper's 5000 episodes before it starts the next one, and sends you the result. It uses the commit that `auto` was started with, so you can keep editing.

**The inter-sample margin.** `./run margin` evaluates the models of Table 9 twice on the same 5000 episodes with the same noise, once with the margin and once with the margin set to zero. Nothing else differs. It also records each barrier at 20 moments between every two control updates, because a violation there can't be seen at the updates. It reports how many episodes were violated at any moment, how many of those can't be seen at the updates, the lowest barrier value, the fuel, and whether the violations are in the fastest episodes. Name cases to compare other models, and add `--episodes 40` for a quick test. Evaluations that are already finished are kept.

**Timing a guidance step.** `./run timing` runs real episodes in one process and times the policy, the ICCBF terms, the margin and the QP. It skips the first 200 steps and times the next 2000. The simulation isn't counted. Run it on the computer named in the paper, with nothing else running. That computer needs this code, the models, the episode banks in `outputs/data/` and the MOSEK licence. The result records which processor and graphics card were used.

**Crash alerts.** While `./run auto` is running, it sends a W&B alert if a training or an evaluation crashes, or if it crashes itself. Turn on email or Slack alerts in your W&B user settings, then try it with `./run auto --test-alert`.

**A finished model is never trained again, and a wrong one is never used.** A run counts as done only if its settings, filter, noise levels and number of training steps are exactly what `configs/paper.yaml` says. Otherwise it's marked `MISMATCH` with the reasons, and nothing continues, evaluates or replaces it until you correct the file or run `./run train CASE --restart`, which sets the old run aside. Before a long run starts, the noise levels are also read from the real training environments and compared.

**It stops instead of guessing** when a model or episode bank is missing, when a bank doesn't have 5000 episodes, or when a model's settings differ from `configs/paper.yaml`.

| What | Where |
|---|---|
| Trained models | `outputs/<task>/<run name>/best_model.zip`. New runs are named after their case, for example `outputs/docking/docking_mamba2_unfiltered/`, with the same name in Weights & Biases |
| How a new model was trained | `settings.yaml`, `run.json` (commit, GPU, dates) and `train.log` in the same folder |
| Quick checks during training | `checks.jsonl` in the same folder |
| Evaluation results | `outputs/paper_results/<case>/`: `summary.json` and `episodes.mat` |
| Margin study | `outputs/paper_results/margin/<case>/`: `on/`, `off/` and `comparison.json` |
| Step times | `outputs/paper_results/timing.json` |
| Tables and figures | `outputs/paper_results/report/` |

To add a model, add a case to `configs/paper.yaml` and commit it.

### Tests

```bash
python -m pytest           # about 20 seconds
python -m pytest -m slow   # trains and evaluates briefly; needs a GPU and several minutes
```

The fast tests include a check that each environment still behaves as it did when the paper's models were trained.

### Where the code is

Each task has the same files, in `src/metarl_iccbf/{cruise_control,docking,inspection}/`:

| File | Contents |
|---|---|
| `env.py` | the training and evaluation environment |
| `barriers.py` | the safety constraints |
| `dynamics.py` | equations of motion (docking and inspection; cruise control has them in `env.py`) |
| `plots.py` | trajectory figures |
| `make_bank.py` | creates a bank of evaluation episodes |
| `training/`, `evaluation/` | the trainer and evaluator |

The networks and the PPO and SAC training code are in `src/metarl_iccbf/recurrent_cleanrl/`, and the `./run` command is in `src/metarl_iccbf/paper/`.

---

## Key Contributions

- **Meta-RL tuning of ICCBF decay parameters**
  - Learns state-dependent class-𝒦 functions

- **Recoverability beyond conservative invariant sets**
  - Enables safe task completion from a subset of traditionally abandoned states

- **Fuel-aware autonomy**
  - Orders-of-magnitude reduction in total Δv for inspection and docking tasks

- **Inspection-aware safety**
  - Simultaneous handling of KOZ, KIZ, and Sun-angle constraints

---

## Representative Results

- Strong reduction in median and tail Δv consumption
- High rate of inspection completion rates for learned ICCBFs, with lower fuel consumption
- Improved robustness compared to untuned ICCBF and naive RL baselines

(`./run report` builds the paper's tables and figures.)

---

## Citation

If you use this code in your research, please cite our work:

```bibtex
@misc{wijayatunga2026metareinforcementlearningrobustnongreedy,
      title={Meta-Reinforcement Learning for Robust and Non-greedy Control Barrier Functions in Spacecraft Proximity Operations}, 
      author={Minduli C. Wijayatunga and Richard Linares and Roberto Armellin},
      year={2026},
      eprint={2602.07335},
      archivePrefix={arXiv},
      primaryClass={eess.SY},
      url={https://arxiv.org/abs/2602.07335}, 
}
```
