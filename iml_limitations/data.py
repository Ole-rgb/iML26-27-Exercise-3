"""Load the datasets from OpenML."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# OpenML downloads are cached here, relative to the current working directory.
DATA_HOME = Path("data")


@dataclass(frozen=True)
class Dataset:
    """A regression dataset: name, features X, target y."""

    name: str
    X: pd.DataFrame
    y: pd.Series

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)


def split(data: Dataset, test_size: float = 0.3, seed: int = 0) -> tuple[Dataset, Dataset]:
    """Split a dataset into a training and a test dataset."""
    X_train, X_test, y_train, y_test = train_test_split(data.X, data.y, test_size=test_size, random_state=seed)
    return Dataset(data.name, X_train, y_train), Dataset(data.name, X_test, y_test)


def sample(data: Dataset, n: int = 5000, seed: int = 0) -> Dataset:
    """Random subset of at most n rows."""
    X = data.X.sample(n=min(n, len(data.X)), random_state=seed)
    return Dataset(data.name, X, data.y.loc[X.index])


def load_diamonds(data_home: str | Path = DATA_HOME) -> Dataset:
    """Diamonds (OpenML 46923). Target: price in US dollars."""
    bunch = fetch_openml(data_id=46923, as_frame=True, parser="liac-arff", data_home=data_home, target_column="price")
    X = bunch.data[["carat", "x", "y", "z", "depth", "table"]].astype(float)
    y = bunch.target.astype(float)
    return Dataset(name="diamonds", X=X, y=y)


def load_pak_crops(data_home: str | Path = DATA_HOME) -> Dataset:
    """Pakistan crop yields (OpenML 48267). Target: yield in kg per hectare."""
    bunch = fetch_openml(
        data_id=48267, as_frame=True, parser="liac-arff", data_home=data_home, target_column="yield_kg_per_ha"
    )
    df = bunch.frame
    X = pd.DataFrame(
        {
            "year": df["year"].astype(float),
            "log_area_ha": np.log1p(df["area_harvested_ha"].astype(float)),
            "crop_group": df["crop_group"].astype("category"),
            "crop": df["crop"].astype("category"),
            "area_flag": df["area_harvested_flag"].astype("category"),
        }
    )
    y = df["yield_kg_per_ha"].astype(float)
    return Dataset(name="pak_crops", X=X, y=y)
