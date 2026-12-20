import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator
from sklearn.inspection import PartialDependenceDisplay, partial_dependence

from iml_limitations.data import Dataset
from iml_limitations.plots._utils import make_grid, numeric_features, save


def plot_ice(data: Dataset, model: BaseEstimator, seed=0):
    """Centered ICE curves (at most 1000 rows) for the numeric features of a fitted model."""
    features = numeric_features(data.X)
    fig, axes = make_grid(len(features))
    for ax, feature in zip(axes.flat, features, strict=False):
        PartialDependenceDisplay.from_estimator(
            estimator=model,
            X=data.X,
            features=[feature],
            kind="individual",
            centered=True,
            subsample=1000,
            random_state=seed,
            percentiles=(0.01, 0.99),
            grid_resolution=50,
            n_jobs=-1,
            ax=ax,
        )
    fig.suptitle("Individual Conditional Expectation (ICE)", fontsize=16)
    save(fig, data.name, "ice.png")


def plot_pdp_by_group(data: Dataset, model: BaseEstimator, feature: str, group: str):
    """Centered PDP of ``feature``, computed separately for each level of ``group``.

    Each group's curve is the average of the centered ICE curves of its rows; the dashed line is the overall PDP.
    """
    r = partial_dependence(model, data.X, [feature], kind="individual", percentiles=(0.01, 0.99), grid_resolution=50)
    grid = r["grid_values"][0]
    ice = r["individual"][0]
    ice = ice - ice[:, :1]  # center like the other plots

    fig, ax = plt.subplots(figsize=(8, 5))
    groups = data.X.groupby(group, observed=True).indices
    colors = plt.get_cmap("tab20").colors[::2] + plt.get_cmap("tab20").colors[1::2]  # 20 distinct colors
    for color, (level, rows) in zip(colors, groups.items(), strict=False):
        ax.plot(grid, ice[rows].mean(axis=0), color=color, label=f"{level} ({len(rows)})")
    ax.plot(grid, ice.mean(axis=0), "k--", linewidth=2, label="all (PDP)")
    ax.set(xlabel=feature, ylabel="Centered partial dependence", title=f"PDP of {feature} per {group}")
    ax.legend(fontsize=8, ncol=2)
    save(fig, data.name, f"pdp_{feature}_by_{group}.png")
