"""A TabTransformer estimator must learn from a table's only numerical column."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from deeptab.configs import PreprocessingConfig, TabTransformerConfig, TrainerConfig
from deeptab.models import TabTransformerClassifier, TabTransformerLSS, TabTransformerRegressor

pytestmark = pytest.mark.integration

_N_ROWS = 240
_FIT: dict[str, Any] = {"accelerator": "cpu", "logger": False, "enable_progress_bar": False}


def _table():
    rng = np.random.default_rng(0)
    features = pd.DataFrame({"x": rng.normal(size=_N_ROWS), "city": rng.choice(["a", "b", "c"], size=_N_ROWS)})
    return features, features["x"].to_numpy()


def _model(model_class, tmp_path, method="standardization"):
    return model_class(
        model_config=TabTransformerConfig(d_model=8, n_heads=2, n_layers=1),
        # One output per numerical column, so the model receives the column as a single scalar.
        preprocessing_config=PreprocessingConfig(numerical_method=method),
        trainer_config=TrainerConfig(
            max_epochs=15, batch_size=48, lr=1e-2, checkpoint_path=str(tmp_path / "checkpoints")
        ),
        random_state=0,
    )


@pytest.mark.parametrize(
    ("model_class", "fit_arguments"),
    [
        pytest.param(TabTransformerRegressor, {}, id="regressor"),
        pytest.param(TabTransformerClassifier, {}, id="classifier"),
        pytest.param(TabTransformerLSS, {"family": "normal"}, id="lss"),
    ],
)
@pytest.mark.parametrize("method", ["standardization", "minmax"])
def test_predictions_depend_on_the_only_numerical_column(model_class, fit_arguments, method, tmp_path):
    features, signal = _table()
    targets = (signal > 0).astype(int) if model_class is TabTransformerClassifier else signal
    model = _model(model_class, tmp_path, method)
    model.fit(features, targets, **fit_arguments, **_FIT)
    numerical_info = getattr(model._data_module, "num_feature_info", None)
    assert numerical_info is not None
    assert numerical_info["x"]["dimension"] == 1

    other = features.assign(x=features["x"].to_numpy()[::-1].copy())
    output = "predict_proba" if model_class is TabTransformerClassifier else "predict"
    predictions = np.asarray(getattr(model, output)(features), dtype=float)
    changed = np.asarray(getattr(model, output)(other), dtype=float)

    assert not np.allclose(predictions, changed)


def test_regressor_learns_a_target_that_equals_the_only_numerical_column(tmp_path):
    features, targets = _table()
    model = _model(TabTransformerRegressor, tmp_path)

    model.fit(features, targets, **_FIT)

    predictions = np.asarray(model.predict(features), dtype=float)
    assert 1 - np.mean((predictions - targets) ** 2) / np.var(targets) > 0.8


def test_saved_model_keeps_using_the_only_numerical_column(tmp_path):
    features, targets = _table()
    model = _model(TabTransformerRegressor, tmp_path)
    model.fit(features, targets, **_FIT)
    path = str(tmp_path / "model.deeptab")

    model.save(path)
    loaded = TabTransformerRegressor.load(path)

    np.testing.assert_allclose(loaded.predict(features), model.predict(features), rtol=1e-6, atol=1e-6)
    other = features.assign(x=features["x"].to_numpy()[::-1].copy())
    assert not np.allclose(loaded.predict(other), loaded.predict(features))
