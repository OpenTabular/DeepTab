"""``fit()`` must not depend on which rows the automatic validation split takes."""

import inspect
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from deeptab.configs import FTTransformerConfig, MLPConfig, PreprocessingConfig, TrainerConfig
from deeptab.core.exceptions import DataWarning
from deeptab.models import MLPLSS, FTTransformerRegressor, MLPClassifier, MLPRegressor

pytestmark = pytest.mark.integration

_N_ROWS = 50
_SEED = 2
_FIT: dict[str, Any] = {"accelerator": "cpu", "logger": False, "enable_progress_bar": False}


def _data(model_class, kind: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Return data whose column ``sparse`` is observed only in a row of the validation split."""
    rng = np.random.default_rng(0)
    is_classifier = model_class is MLPClassifier
    targets = rng.integers(0, 2, size=_N_ROWS) if is_classifier else rng.normal(size=_N_ROWS)
    # The split fit() draws with random_state=_SEED; classifiers stratify it on the labels.
    _, validation_rows = train_test_split(
        np.arange(_N_ROWS), test_size=0.2, random_state=_SEED, stratify=targets if is_classifier else None
    )
    frame = pd.DataFrame({"a": rng.normal(size=_N_ROWS)})
    if kind == "numerical":
        frame["sparse"] = np.nan
        frame.loc[validation_rows[0], "sparse"] = 3.5
    else:
        frame["sparse"] = pd.Series([np.nan] * _N_ROWS, dtype=object)
        frame.loc[validation_rows[0], "sparse"] = "foo"
    return frame, targets


@pytest.mark.parametrize("model_class", [MLPClassifier, MLPRegressor, MLPLSS, FTTransformerRegressor])
@pytest.mark.parametrize("kind", ["numerical", "categorical"])
@pytest.mark.parametrize("numerical_method", ["ple", "none"])
def test_fit_with_a_column_observed_only_in_the_validation_split(model_class, kind, numerical_method, tmp_path):
    features, targets = _data(model_class, kind)
    model_config = (
        FTTransformerConfig(d_model=8, n_heads=2, n_layers=1, transformer_dim_feedforward=16)
        if model_class is FTTransformerRegressor
        else MLPConfig(layer_sizes=[8])
    )
    model = model_class(
        model_config=model_config,
        preprocessing_config=PreprocessingConfig(numerical_method=numerical_method, output_dim=7),
        trainer_config=TrainerConfig(max_epochs=1, batch_size=16, checkpoint_path=str(tmp_path)),
        random_state=_SEED,
    )
    family: dict[str, Any] = {"family": "normal"} if model_class is MLPLSS else {}

    with pytest.warns(DataWarning, match="no observed value in the training data.*'sparse'") as caught:
        line = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
        model.fit(features, targets, **family, **_FIT)

    # The only observed value was in the validation partition, which now holds the training constant.
    validation_features = getattr(model._data_module, "X_val", None)
    assert isinstance(validation_features, pd.DataFrame)
    assert validation_features["sparse"].nunique(dropna=False) == 1
    assert features["sparse"].notna().sum() == 1
    # The column has the feature type it has for every other split.
    numerical_features = getattr(model._data_module, "num_feature_info", {})
    categorical_features = getattr(model._data_module, "cat_feature_info", {})
    assert "sparse" in (numerical_features if kind == "numerical" else categorical_features)
    # The warning is raised once and names the line that called fit(), in every estimator family.
    partition_warnings = [warning for warning in caught if "training data" in str(warning.message)]
    assert [(warning.filename, warning.lineno) for warning in partition_warnings] == [(__file__, line)]
    predictions = np.asarray(model.predict(features))
    assert len(predictions) == _N_ROWS
    assert np.isfinite(predictions.astype(float)).all()


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_per_column_numerical_method_applies_for_every_split(seed, tmp_path):
    """Whether the split leaves the column unobserved in training must not change its feature type."""
    rng = np.random.default_rng(0)
    targets = rng.normal(size=_N_ROWS)
    # The only observed value is in the validation partition for _SEED and in training otherwise.
    _, validation_rows = train_test_split(np.arange(_N_ROWS), test_size=0.2, random_state=_SEED)
    features = pd.DataFrame({"a": rng.normal(size=_N_ROWS), "sparse": np.nan})
    features.loc[validation_rows[0], "sparse"] = 3.5
    model = MLPRegressor(
        model_config=MLPConfig(layer_sizes=[8]),
        preprocessing_config=PreprocessingConfig(feature_preprocessing={"sparse": "standardization"}, output_dim=7),
        trainer_config=TrainerConfig(max_epochs=1, batch_size=16, checkpoint_path=str(tmp_path)),
        random_state=seed,
    )

    model.fit(features, targets, **_FIT)

    assert "sparse" in getattr(model._data_module, "num_feature_info", {})
    assert np.isfinite(np.asarray(model.predict(features), dtype=float)).all()


def test_column_without_any_observed_value_is_not_reported_as_a_split_effect(tmp_path):
    """A column that is empty in all the data is filled before the split and gets no second warning."""
    rng = np.random.default_rng(0)
    features = pd.DataFrame({"a": rng.normal(size=_N_ROWS), "empty": np.nan})
    model = MLPRegressor(
        model_config=MLPConfig(layer_sizes=[8]),
        trainer_config=TrainerConfig(max_epochs=1, batch_size=16, checkpoint_path=str(tmp_path)),
        random_state=_SEED,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(features, rng.normal(size=_N_ROWS), **_FIT)

    assert not [warning for warning in caught if "no observed value in the training data" in str(warning.message)]
