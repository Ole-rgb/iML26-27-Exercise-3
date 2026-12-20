"""Fit the model once per dataset and create all plots.

Usage (from the repository root)::

    uv run python scripts/run_experiment.py

The plots are saved to results/<dataset name>/.
"""

from iml_limitations import (
    get_models,
    load_diamonds,
    load_pak_crops,
    plot_ale,
    plot_data,
    plot_ice,
    plot_loco,
    plot_pdp,
    plot_pdp_by_group,
    plot_pfi,
    random_search,
    sample,
    split,
)

SEED = 0


def main() -> None:
    for load in [load_diamonds, load_pak_crops]:
        ds = load()
        train, test = split(ds, seed=SEED)
        explain = sample(test, seed=SEED)
        print(f"\n=== {ds.name}: {len(ds.X)} rows, features {', '.join(ds.feature_names)} ===")
        print(f"[1/3] Split: train {len(train.X)}, test {len(test.X)}, explanation sample {len(explain.X)} rows")

        print("[2/3] Random search for the MLP (slowest step) ...")
        model, params_grid = get_models(seed=SEED)["mlp"]
        fitted, scores, best_params = random_search(model, train, test, seed=SEED, **params_grid)
        model.set_params(**best_params)  # unfitted best config, LOCO refits it without each feature
        print(f"      best parameters: {best_params}")
        print(
            f"      RMSE train {scores['train_rmse']:.0f}, test {scores['test_rmse']:.0f}, "
            f"baseline {scores['baseline_rmse']:.0f}, test R² {scores['test_r2']:.2f}"
        )

        print(f"[3/3] Plots -> results/{ds.name}/")
        plot_data(ds)
        print("      data done")
        plot_pfi(explain, fitted)
        print("      PFI done")
        plot_pdp(explain, fitted)
        print("      PDP done")
        plot_ale(explain, fitted)
        print("      ALE done")
        plot_ice(explain, fitted)
        print("      ICE done")
        if ds.name == "pak_crops":
            plot_pdp_by_group(explain, fitted, "log_area_ha", "crop_group")
            print("      PDP per crop group done")
        plot_loco(train, test, model)
        print("      LOCO done")

    print("\nAll done. Plots are in results/.")


if __name__ == "__main__":
    main()
