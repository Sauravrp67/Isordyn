# FlowProbe

Reproduction code for a study of numerical integration in frozen SmolVLA on LIBERO.

[Research report](report/integration.pdf) · [Tutorial](docs/Tutorial.md)

## Reproduce

Follow the tutorial to install dependencies and prepare the model, simulator, and
demonstration data. Then collect and analyze an experiment:

```bash
python run.py --experiment <experiment> --output runs
python analyze.py --runs runs/<experiment>/cases
```

The tutorial lists experiment names, dependencies, and execution order.

## Files

- `run.py` collects experiment cases.
- `analyze.py` generates figures and CSV tables from saved cases.
- `requirements.txt` installs the project dependencies.
- `policy.py` provides the frozen SmolVLA adapter and ODE solvers.
- `setup_assets.py` downloads model and LIBERO assets and prepares observations.
- `src/` contains experiment specifications, task cohorts, collection, and analysis.
- `src/libero_runtime.py` selects the configured LIBERO assets for collection.
- `configs/sources.py` records the pinned asset repositories.
- `report/` contains the research report.
