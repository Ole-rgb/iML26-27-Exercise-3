from pathlib import Path

import matplotlib.pyplot as plt


def make_grid(n_features: int):
    """Figure with 2 columns and enough rows for n_features axes; empty axes are removed."""
    n_rows = -(-n_features // 2)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4 * n_rows))
    for ax in axes.flat[n_features:]:
        ax.remove()
    return fig, axes


def save(fig, name: str, filename: str) -> None:
    """Save fig to results/<name>/<filename> and close it."""
    out = Path("results") / name
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / filename, bbox_inches="tight")
    plt.close(fig)


def numeric_features(X):
    return [c for c in X.columns if X[c].dtype.name != "category"]


def categorical_features(X):
    return [c for c in X.columns if X[c].dtype.name == "category"]


def plottable_features(X, max_categories=15):
    """Features that fit on one plot axis: numeric ones and categoricals with few levels."""
    return [c for c in X.columns if X[c].dtype.name != "category" or X[c].nunique() <= max_categories]
