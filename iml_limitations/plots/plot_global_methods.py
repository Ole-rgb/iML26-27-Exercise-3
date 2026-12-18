import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from PyALE import ale
from PyALE._src.ALE_1D import plot_1D_continuous_eff
from sklearn.base import BaseEstimator, clone
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import mean_squared_error
import logging

from iml_limitations.data import Dataset
from iml_limitations.plots._utils import categorical_features, make_grid, numeric_features, plottable_features, save


def plot_pfi(data: Dataset, model: BaseEstimator, seed=0):
    """Permutation feature importance of a fitted model on the given (test) data."""
    pfi = permutation_importance(
        estimator=model,
        X=data.X,
        y=data.y,
        scoring="neg_mean_squared_error",
        n_repeats=10,
        n_jobs=-1,
        random_state=seed,
    )
    df = pd.DataFrame(pfi.importances.T, columns=data.X.columns)

    fig, ax = plt.subplots()
    sns.boxplot(data=df[df.mean().sort_values(ascending=False).index], orient="h", ax=ax)
    ax.set_title("Permutation Feature Importance (PFI)")
    ax.set_xlabel("Increase in test MSE when shuffled")
    save(fig, data.name, "pfi.png")


def plot_pdp(data: Dataset, model: BaseEstimator):
    """Partial dependence plots of a fitted model.

    Numeric features are centered curves, categorical features uncentered bars. Categorical
    features with too many levels to read (e.g. the 79 crops) are left out.
    """
    cats = categorical_features(data.X)
    features = plottable_features(data.X)
    fig, axes = make_grid(len(features))
    for ax, feature in zip(axes.flat, features, strict=False):
        is_cat = feature in cats
        PartialDependenceDisplay.from_estimator(
            estimator=model,
            X=data.X,
            features=[feature],
            categorical_features=[feature] if is_cat else None,
            kind="average",
            centered=not is_cat,
            percentiles=(0.01, 0.99),
            grid_resolution=50,
            n_jobs=-1,
            ax=ax,
        )
        if is_cat:
            ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Partial Dependence Plots (PDP)", fontsize=16)
    save(fig, data.name, "pdp.png")


def plot_ale(data: Dataset, model: BaseEstimator):
    """ALE plots of the numeric features of a fitted model, x-axis limited to the 1st-99th percentile.

    Categorical features are skipped (PyALE cannot handle pandas categoricals).
    The ALE effects are computed in parallel; plotting happens in the main process.
    """
    features = numeric_features(data.X)
    effects = Parallel(n_jobs=-1)(
        delayed(ale)(model=model, X=data.X, feature=[f], feature_type="continuous", grid_size=30, plot=False)
        for f in features
    )

    fig, axes = make_grid(len(features))
    for ax, feature, eff in zip(axes.flat, features, effects, strict=False):
        plot_1D_continuous_eff(eff, X=data.X, fig=fig, ax=ax)
        ax.set_xlim(data.X[feature].quantile(0.01), data.X[feature].quantile(0.99))
    save(fig, data.name, "ale.png")


def plot_2d_ale(data: Dataset, model: BaseEstimator, feature: tuple[str]):
    """2D ALE plot of a fitted model for a pair of features."""
    ale(model=model, X=data.X, feature=[*feature], grid_size=30)
    save(plt.gcf(), data.name, f"ale_{'_'.join(feature)}.png")


def plot_loco(
    train: Dataset, test: Dataset, model: BaseEstimator, loss_fn=mean_squared_error, n_repeats=5, seed=0
):
    """LOCO importance: refit the unfitted model on train without each feature, score on test.

    Repeated ``n_repeats`` times with a different model seed (weight init / early-stopping split);
    the boxplot shows the spread over repeats. Fitted on the training split only, scored on test.
    """
    seed_keys = [k for k in model.get_params() if k.endswith("random_state")]
    cols = list(train.X.columns)

    def _loss(rep, col):
        """Test loss of the model with seed ``seed + rep``, without ``col`` (all features if None)."""
        m = clone(model).set_params(**{k: seed + rep for k in seed_keys})
        X_tr = train.X if col is None else train.X.drop(columns=[col])
        X_te = test.X if col is None else test.X.drop(columns=[col])
        return loss_fn(test.y, m.fit(X_tr, train.y).predict(X_te))

    jobs = [(rep, col) for rep in range(n_repeats) for col in [None, *cols]]
    losses = dict(zip(jobs, Parallel(n_jobs=-1)(delayed(_loss)(rep, col) for rep, col in jobs), strict=True))
    scores = {col: [losses[rep, col] - losses[rep, None] for rep in range(n_repeats)] for col in cols}

    df = pd.DataFrame(scores)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df[df.mean().sort_values(ascending=False).index], orient="h", ax=ax)
    ax.axvline(0, linestyle="--", linewidth=1, color="black")
    ax.set_xlabel(f"LOCO Importance (increase in test MSE, {n_repeats} seeds)")
    ax.set_title("Leave-One-Covariate-Out (LOCO) Feature Importance")
    save(fig, test.name, "loco.png")
