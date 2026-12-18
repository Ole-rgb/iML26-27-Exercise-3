"""Fit the model once and create all plots.

Usage (from the repository root)::

    uv run python scripts/run_experiment.py

The plots are saved to results/<dataset name>/.
"""

from sklearn.base import clone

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


def main() -> None:

    data = [load_diamonds(), load_pak_crops()]

    for ds in data:
        train, test = split(ds, seed=SEED)
        explain = sample(test, seed=SEED)

        model, params_grid = get_models(seed=SEED)["mlp"]
        model, scores, best_params = random_search(model, train, test, seed=SEED, **params_grid)

        model.set_params(**best_params)
        fitted = clone(model).fit(train.X, train.y)
        
        print(
            f"Dataset: {train.name}\n"
            f"RMSE train {scores['train_rmse']:.0f}, test {scores['test_rmse']:.0f}, "
            f"baseline {scores['baseline_rmse']:.0f}, R² {scores['test_r2']:.2f}"
        )

        plot_data(ds)
        plot_pfi(explain, fitted)
        plot_pdp(explain, fitted)
        plot_ale(explain, fitted)
        plot_ice(explain, fitted)
        plot_loco(train, test, model)


if __name__ == "__main__":
    main()
