"""Fit the model once per dataset and create all plots.

Usage (from the repository root)::

    uv run python scripts/run_experiment.py

The plots are saved to results/<dataset name>/.
"""

from collections.abc import Callable

from tqdm import tqdm

from iml_limitations import (
    get_models,
    load_diamonds,
    load_pak_crops,
    plot_ale,
    plot_data,
    plot_ice,
    plot_loco,
    plot_pdp,
    plot_pfi,
    random_search,
    sample,
    split,
)

SEED = 0
LOADERS: list[Callable] = [load_diamonds, load_pak_crops]


def main() -> None:
    for i, loader in enumerate(LOADERS, start=1):
        print(f"\n=== Dataset {i}/{len(LOADERS)}: {loader.__name__.removeprefix('load_')} ===")

        ds = loader()
        train, test = split(ds, seed=SEED)
        explain = sample(test, seed=SEED)
        print(f"[1/4] Loaded {len(ds.X)} rows, {len(ds.feature_names)} features: {', '.join(ds.feature_names)}")
        print(f"      train {len(train.X)} / test {len(test.X)} / explanation sample {len(explain.X)} rows")

        print("[2/4] Random search for the MLP (this is the slowest step) ...")
        model, params_grid = get_models(seed=SEED)["mlp"]
        fitted, scores, best_params = random_search(model, train, test, seed=SEED, **params_grid)
        unfitted = model.set_params(**best_params)  # LOCO refits this config without each feature
        print("      best parameters:")
        for name, value in best_params.items():
            value = f"{value:.2e}" if isinstance(value, float) else value
            print(f"        {name.rsplit('__', 1)[-1]} = {value}")

        print(
            f"[3/4] RMSE train {scores['train_rmse']:.0f}, test {scores['test_rmse']:.0f}, "
            f"baseline {scores['baseline_rmse']:.0f}, test R² {scores['test_r2']:.2f}"
        )

        # 4. Plots
        plots = {
            "data": lambda: plot_data(ds),
            "PFI": lambda: plot_pfi(explain, fitted),
            "PDP": lambda: plot_pdp(explain, fitted),
            "ALE": lambda: plot_ale(explain, fitted),
            "ICE": lambda: plot_ice(explain, fitted),
            "LOCO (refits the model per feature and seed)": lambda: plot_loco(train, test, unfitted),
        }
        print(f"[4/4] Creating {len(plots)} plots -> results/{ds.name}/")
        for name, make_plot in (bar := tqdm(plots.items(), desc="      plots", unit="plot", leave=False)):
            bar.set_postfix_str(name)
            make_plot()
            tqdm.write(f"      done: {name}")  # tqdm.write keeps the progress bar intact

        print(f"Finished {ds.name}")

    print("\nAll done. Plots are in results/.")


if __name__ == "__main__":
    main()
