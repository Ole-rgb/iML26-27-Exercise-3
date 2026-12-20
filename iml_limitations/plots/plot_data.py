import seaborn as sns

from iml_limitations.data import Dataset, sample
from iml_limitations.plots._utils import plottable_features, save


def plot_data(data: Dataset, seed: int = 0) -> None:
    """Save a pair plot of the features and a target-vs-feature plot of the given dataset.

    Meant for exploring the whole (cleaned) dataset. Plots a random subset of 2000 rows to
    results/<dataset name>/.
    """
    subset = sample(data, n=2000, seed=seed)
    df = subset.X.assign(target=subset.y)

    grid = sns.pairplot(df[data.feature_names], plot_kws={"s": 5})
    grid.figure.suptitle("Pairwise Feature Relationships", fontsize=16)
    save(grid.figure, data.name, "pairplot.png")

    x_vars = plottable_features(data.X)
    grid = sns.pairplot(df, x_vars=x_vars, y_vars="target", plot_kws={"s": 5})
    for ax, feature in zip(grid.axes.flat, x_vars, strict=False):
        if data.X[feature].dtype.name == "category":
            ax.tick_params(axis="x", rotation=90)
    grid.figure.suptitle("Target vs. Features", fontsize=16)
    save(grid.figure, data.name, "target.png")
