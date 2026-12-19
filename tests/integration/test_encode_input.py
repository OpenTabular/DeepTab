"""``encode()`` must accept and reject the same inputs as ``predict()``."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from deeptab.configs import FTTransformerConfig, TrainerConfig
from deeptab.core.exceptions import (
    ColumnCountError,
    ColumnDtypeError,
    ColumnNameError,
    DuplicateColumnsError,
    EmptyDataError,
)
from deeptab.models import FTTransformerClassifier, FTTransformerLSS, FTTransformerRegressor

pytestmark = pytest.mark.integration

_N_ROWS = 100
_FIT: dict[str, Any] = {"accelerator": "cpu", "logger": False, "enable_progress_bar": False}
_MODEL_CLASSES = [FTTransformerClassifier, FTTransformerRegressor, FTTransformerLSS]


def _frames(column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a frame with one column of the given kind, and the same data in plain dtypes."""
    rng = np.random.default_rng(0)
    values = rng.normal(size=_N_ROWS)
    labels = rng.choice(["x", "y"], size=_N_ROWS)
    if column == "bool":
        flags = rng.random(_N_ROWS) > 0.5
        return pd.DataFrame({"a": values, "b": flags}), pd.DataFrame({"a": values, "b": flags.astype("int8")})
    with_missing = pd.Series(labels, dtype=object)
    with_missing[0] = np.nan
    plain = pd.DataFrame({"a": values, "b": with_missing})
    if column == "string-with-na":
        return pd.DataFrame({"a": values, "b": pd.array(with_missing.tolist(), dtype="string")}), plain
    if column == "object-with-none":
        return pd.DataFrame({"a": values, "b": with_missing.where(with_missing.notna(), None)}), plain
    assert column == "category"
    return (
        pd.DataFrame({"a": values, "b": pd.Categorical(labels)}),
        pd.DataFrame({"a": values, "b": pd.Series(labels, dtype=object)}),
    )


def _fitted(model_class, features, tmp_path):
    rng = np.random.default_rng(1)
    is_classifier = model_class is FTTransformerClassifier
    targets = rng.integers(0, 2, size=len(features)) if is_classifier else rng.normal(size=len(features))
    model = model_class(
        model_config=FTTransformerConfig(d_model=8, n_heads=2, n_layers=1, transformer_dim_feedforward=16),
        trainer_config=TrainerConfig(max_epochs=1, batch_size=32, checkpoint_path=str(tmp_path)),
        random_state=0,
    )
    family: dict[str, Any] = {"family": "normal"} if model_class is FTTransformerLSS else {}
    model.fit(features, targets, **family, **_FIT)
    return model


@pytest.mark.parametrize("model_class", _MODEL_CLASSES)
@pytest.mark.parametrize("column", ["bool", "string-with-na", "object-with-none", "category"])
def test_encode_coerces_its_input_like_predict(model_class, column, tmp_path):
    features, plain = _frames(column)
    model = _fitted(model_class, features, tmp_path)
    model.predict(features.iloc[:8])

    tokens = model.encode(features.iloc[:8])

    assert tokens.shape == (8, 2, 8)
    assert torch.isfinite(tokens).all()
    # The same rows in plain dtypes are the same input.
    torch.testing.assert_close(tokens, model.encode(plain.iloc[:8]))


@pytest.mark.parametrize("model_class", _MODEL_CLASSES)
@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda frame: frame.assign(extra=1.0), ColumnCountError),
        (lambda frame: frame[["a"]], ColumnCountError),
        (lambda frame: frame.rename(columns={"b": "c"}), ColumnNameError),
        (lambda frame: frame[["b", "a"]], ColumnNameError),
        (lambda frame: frame.assign(a=pd.Timestamp("2024-01-01")), ColumnDtypeError),
        (lambda frame: frame.set_axis(["a", "a"], axis=1), DuplicateColumnsError),
    ],
    ids=[
        "extra-column",
        "missing-column",
        "renamed-column",
        "reordered-columns",
        "datetime-column",
        "duplicate-labels",
    ],
)
def test_encode_rejects_the_columns_predict_rejects(model_class, change, error, tmp_path):
    features, _ = _frames("category")
    model = _fitted(model_class, features, tmp_path)
    changed = change(features.iloc[:8])

    with pytest.raises(error):
        model.predict(changed)
    with pytest.raises(error):
        model.encode(changed)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (lambda frame: frame.iloc[:0], EmptyDataError, r"passed to encode\(\) is empty"),
        (lambda frame: frame["a"].to_numpy(), ValueError, "Expected 2D array, got 1D array"),
    ],
    ids=["no-rows", "one-dimensional"],
)
def test_encode_rejects_input_without_rows_or_columns(change, error, message, tmp_path):
    features, _ = _frames("category")
    model = _fitted(FTTransformerRegressor, features, tmp_path)
    changed = change(features.iloc[:8])

    with pytest.raises(error):
        model.predict(changed)
    with pytest.raises(error, match=message):
        model.encode(changed)


def test_encode_on_a_model_that_was_only_built(tmp_path):
    """build_model() sets the input schema, so encode() checks its input before any training."""
    features, _ = _frames("category")
    targets = np.random.default_rng(1).normal(size=len(features))
    model = FTTransformerRegressor(
        model_config=FTTransformerConfig(d_model=8, n_heads=2, n_layers=1, transformer_dim_feedforward=16),
        trainer_config=TrainerConfig(max_epochs=1, batch_size=32, checkpoint_path=str(tmp_path)),
        random_state=0,
    )
    model.build_model(features, targets)

    tokens = model.encode(features.iloc[:8])

    assert tokens.shape == (8, 2, 8)
    with pytest.raises(ColumnCountError):
        model.encode(features.iloc[:8].assign(extra=1.0))


def test_encode_accepts_an_array_for_a_model_fitted_on_an_array(tmp_path):
    features = np.random.default_rng(0).normal(size=(_N_ROWS, 3)).astype(np.float32)
    model = _fitted(FTTransformerRegressor, features, tmp_path)

    tokens = model.encode(features[:8])

    assert tokens.shape == (8, 3, 8)
    with pytest.raises(ColumnCountError):
        model.encode(features[:8, :2])
