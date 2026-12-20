from sklearn.base import BaseEstimator
from sklearn.inspection import PartialDependenceDisplay

from iml_limitations.data import Dataset
from iml_limitations.plots._utils import make_grid, numeric_features, save


def plot_ice(data: Dataset, model: BaseEstimator):
    """Centered ICE curves (plus their average) for the numeric features of a fitted model."""
    features = numeric_features(data.X)
    fig, axes = make_grid(len(features))
    for ax, feature in zip(axes.flat, features, strict=False):
        PartialDependenceDisplay.from_estimator(
            estimator=model,
            X=data.X,
            features=[feature],
            kind="individual",
            centered=True,
            subsample=200,
            random_state=0,
            percentiles=(0.01, 0.99),
            grid_resolution=50,
            n_jobs=-1,
            ax=ax,
        )
    fig.suptitle("Individual Conditional Expectation (ICE)", fontsize=16)
    save(fig, data.name, "ice.png")
