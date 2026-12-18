# iML 26/27 – Exercise 3: Limitations of Feature Effect Methods

Trains an MLP on two regression datasets (diamonds, Pakistan crop yields) and compares feature effect methods:
PFI, LOCO, PDP, ICE and ALE.

## Run

```bash
uv sync
uv run python scripts/run_experiment.py
```

The datasets are downloaded from OpenML on the first run. Plots are saved to `results/<dataset>/`.

## Structure

- `iml_limitations/` – data loading, model, and plot functions
- `scripts/run_experiment.py` – fits the model and creates all plots
- `results/` – generated plots
