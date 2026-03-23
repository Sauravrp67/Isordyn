# Tutorial: reproduce the SmolVLA solver study

Run commands from the FlowProbe repository root. The paper figure images are in
`docs/img/`.

## Set up the environment

The measured environment is Linux x86-64, Python 3.13, CUDA-enabled PyTorch and
an NVIDIA GPU. Closed-loop experiments also require EGL, a C/C++ compiler,
FFmpeg and FFprobe.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install cmake==3.31.10
export PATH="$(python -c 'import cmake; print(cmake.CMAKE_BIN_DIR)'):$PATH"
python -m pip install -r requirements.txt
python -m pip check
```

## Download the model and data

```bash
python -m setup_assets
python -m setup_assets --prepare-data --download
```

The first command downloads the model and LIBERO assets. The second prepares the
demonstration observations used by the experiment configurations. To prepare
only one experiment, add:

```bash
--experiment <experiment> --scope paper
```

## Collect and analyze

For an experiment, run:

```bash
python run.py --experiment <experiment> --output runs
python analyze.py --runs runs/<experiment>/cases
```

Replace `<experiment>` with a name in the order below. The `runs/` directory is
gitignored and is created locally by collection. Analysis writes figures and
CSV tables beside the cases. Add `--resume` to a collection command to continue
after an interruption.

| Order | Experiment | Run after |
|---:|---|---|
| 1 | `solver-latency-accuracy` | — |
| 2 | `flow-progress` | `solver-latency-accuracy` |
| 3 | `trajectory-disagreement` | `flow-progress` |
| 4 | `physical-branching` | — |
| 5 | `closed-loop-solvers` | — |
| 6 | `rk2-stage-placement` | `solver-latency-accuracy` |
| 7 | `rk2-control-outcomes` | `closed-loop-solvers`, `rk2-stage-placement` |
| 8 | `arm-gripper-intervention` | `closed-loop-solvers`, `rk2-stage-placement` |
| 9 | `endpoint-sensitivity` | `rk2-stage-placement` |
| 10 | `stage-input-intervention` | `closed-loop-solvers`, `endpoint-sensitivity` |
| 11 | `independent-validation` | — |

`rk2-stage-placement` supplies data for later analyses; it has no separate
analysis command. After collecting `closed-loop-solvers` and
`rk2-stage-placement`, generate the derived action diagnostics with:

```bash
python analyze.py --diagnostic rk2-action-diagnostics \
  --workspace runs --output runs/rk2-action-diagnostics
```
