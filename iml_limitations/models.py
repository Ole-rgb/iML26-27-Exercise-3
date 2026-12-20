"""The MLP model and its hyperparameter search."""

import numpy as np
from scipy.stats import loguniform
from sklearn.base import BaseEstimator
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def _mlp(**kwargs) -> Pipeline:
    """An MLP with standardized inputs and target."""
    preprocessing = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_include="category")),
            ("num", StandardScaler(), make_column_selector(dtype_exclude="category")),
        ]
    )

    return TransformedTargetRegressor(
        regressor=make_pipeline(preprocessing, MLPRegressor(**kwargs)),
        transformer=StandardScaler(),
    )


def get_models(seed: int = 0) -> tuple[dict[str, BaseEstimator], dict[str, list]]:
    """Return the unfitted MLP and its search space, keyed by model name."""
    return {
        "mlp": (
            _mlp(
                hidden_layer_sizes=(4, 4),
                max_iter=3000,
                alpha=0.5,
                early_stopping=True,
                validation_fraction=0.2,
                n_iter_no_change=30,
                random_state=seed,
            ),
            {
                "regressor__mlpregressor__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (64, 64), (128, 64)],
                "regressor__mlpregressor__alpha": loguniform(1e-5, 1e0),
                "regressor__mlpregressor__learning_rate_init": loguniform(1e-4, 1e-2),
            },
        ),
    }


def random_search(model, ds_train, ds_test, cv=3, n_iter=20, seed=0, **params):
    """Tune the model with random search; return the best model, its scores and parameters."""
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=params,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_mean_squared_error",  # same loss as PFI and LOCO
        n_jobs=-1,
        random_state=seed,
    )

    search.fit(ds_train.X, ds_train.y)
    best = search.best_estimator_

    pred_train = best.predict(ds_train.X)
    pred_test = best.predict(ds_test.X)
    baseline = np.full(len(ds_test.y), ds_train.y.mean())

    scores = {
        "train_rmse": root_mean_squared_error(ds_train.y, pred_train),
        "test_rmse": root_mean_squared_error(ds_test.y, pred_test),
        "baseline_rmse": root_mean_squared_error(ds_test.y, baseline),  
        "test_r2": r2_score(ds_test.y, pred_test),

    }

    return best, scores, search.best_params_
