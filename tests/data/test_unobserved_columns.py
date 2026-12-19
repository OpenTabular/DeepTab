"""A column without observed values in the training partition must not break preprocessing."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from deeptab.configs import PreprocessingConfig
from deeptab.core.exceptions import DataWarning
from deeptab.core.preprocessing import build_preprocessor
from deeptab.core.sklearn_compat import fill_unobserved_columns
from deeptab.data import TabularDataModule

_N_ROWS = 50
_SEED = 2


def _validation_row() -> int:
    """Return a row the automatic split with ``_SEED`` puts into the validation partition."""
    _, validation_rows = train_test_split(np.arange(_N_ROWS), test_size=0.2, random_state=_SEED)
    return int(validation_rows[0])


def _frame(kind: str, observed_row: int) -> pd.DataFrame:
    """Return a frame whose column ``sparse`` is observed in one row only."""
    frame = pd.DataFrame({"a": np.random.default_rng(0).normal(size=_N_ROWS)})
    if kind == "numerical":
        frame["sparse"] = np.nan
        frame.loc[observed_row, "sparse"] = 3.5
    else:
        frame["sparse"] = pd.Series([np.nan] * _N_ROWS, dtype=object)
        frame.loc[observed_row, "sparse"] = "foo"
    return frame


def _datamodule(preprocessing_config: PreprocessingConfig | None = None) -> TabularDataModule:
    """Return a data module with the preprocessor an estimator builds from *preprocessing_config*."""
    return TabularDataModule(
        preprocessor=build_preprocessor(preprocessing_config, task="regression"),
        batch_size=16,
        shuffle=False,
        regression=True,
    )


def _partition(datamodule: TabularDataModule, name: str) -> pd.DataFrame:
    """Return the training (``X_train``) or validation (``X_val``) frame of *datamodule*."""
    frame = getattr(datamodule, name)
    assert isinstance(frame, pd.DataFrame)
    return frame


class TestFillUnobservedColumns:
    def test_frame_with_observed_values_is_returned_unchanged(self):
        frame = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", None]})
        result, filled = fill_unobserved_columns(frame)
        assert result is frame
        assert filled == []

    def test_unobserved_columns_are_filled_in_a_copy(self):
        frame = pd.DataFrame(
            {
                "kept": [1.0, np.nan, 3.0],
                "number": [np.nan, np.nan, np.nan],
                "label": pd.Series([None, None, None], dtype=object),
            }
        )
        result, filled = fill_unobserved_columns(frame)
        assert filled == ["number", "label"]
        assert (result["number"] == 0).all()
        assert (result["label"] == "missing").all()
        pd.testing.assert_series_equal(result["kept"], frame["kept"])
        # The caller's frame is not modified.
        assert bool(frame["number"].isna().all())
        assert bool(frame["label"].isna().all())

    def test_integer_column_labels_are_reported_as_given(self):
        frame = pd.DataFrame({0: [1.0, 2.0], 1: [np.nan, np.nan]})
        result, filled = fill_unobserved_columns(frame)
        assert filled == [1]
        assert (result[1] == 0).all()

    @pytest.mark.parametrize("dtype", ["float64", "float32", "Float64", "Int64"])
    def test_keep_dtype_fills_a_numeric_column_in_its_own_dtype(self, dtype):
        frame = pd.DataFrame({"number": pd.Series([None, None, None], dtype=dtype)})
        result, filled = fill_unobserved_columns(frame, keep_dtype=True)
        assert filled == ["number"]
        assert result["number"].dtype == frame["number"].dtype
        assert (result["number"] == 0).all()

    def test_numeric_column_becomes_integer_without_keep_dtype(self):
        """The fill for a column that is empty in all the data passed to fit() is unchanged."""
        frame = pd.DataFrame({"number": [np.nan, np.nan, np.nan]})
        result, _ = fill_unobserved_columns(frame)
        assert pd.api.types.is_integer_dtype(result["number"].dtype)

    def test_duplicate_labels_are_filled_by_position(self):
        frame = pd.DataFrame(np.array([[1.0, np.nan], [2.0, np.nan]]), columns=pd.Index(["a", "a"]))
        result, filled = fill_unobserved_columns(frame)
        assert filled == ["a"]
        assert result.iloc[:, 0].tolist() == [1.0, 2.0]
        assert result.iloc[:, 1].tolist() == [0, 0]


class TestTrainingPartitionWithoutObservedValues:
    @pytest.mark.parametrize("kind", ["numerical", "categorical"])
    def test_column_observed_only_in_the_validation_partition_is_filled_for_training(self, kind):
        frame = _frame(kind, _validation_row())
        targets = np.random.default_rng(1).normal(size=_N_ROWS)
        datamodule = _datamodule()

        with pytest.warns(DataWarning, match="no observed value in the training partition.*'sparse'"):
            datamodule.preprocess_data(frame, targets, random_state=_SEED)

        fill = 0 if kind == "numerical" else "missing"
        training_column = _partition(datamodule, "X_train")["sparse"]
        assert bool((training_column == fill).all())
        # The validation partition keeps what was observed.
        assert _partition(datamodule, "X_val")["sparse"].notna().sum() == 1
        # The column keeps its dtype and with it the feature type it has for
        # every other split: an integer fill would make a float column categorical.
        numerical, categorical, _ = datamodule.preprocessor.get_feature_info(verbose=False)
        assert training_column.dtype == frame["sparse"].dtype
        assert "sparse" in (numerical if kind == "numerical" else categorical)
        # Every reported feature is present in the data the model is trained on.
        reported = set(numerical) | set(categorical)
        assert reported == {"a", "sparse"}
        datamodule.setup("fit")
        train_batch = next(iter(datamodule.train_dataloader()))
        val_batch = next(iter(datamodule.val_dataloader()))
        for batch in (train_batch, val_batch):
            (numerical_tensors, categorical_tensors, _), _ = batch
            assert len(numerical_tensors) + len(categorical_tensors) == len(reported)

    @pytest.mark.parametrize("kind", ["numerical", "categorical"])
    def test_column_observed_in_the_training_partition_is_left_alone(self, kind):
        _, validation_rows = train_test_split(np.arange(_N_ROWS), test_size=0.2, random_state=_SEED)
        training_row = next(row for row in range(_N_ROWS) if row not in set(np.asarray(validation_rows).tolist()))
        frame = _frame(kind, training_row)
        targets = np.random.default_rng(1).normal(size=_N_ROWS)
        datamodule = _datamodule()

        with warnings.catch_warnings():
            warnings.simplefilter("error", DataWarning)
            datamodule.preprocess_data(frame, targets, random_state=_SEED)

        assert _partition(datamodule, "X_train")["sparse"].notna().sum() == 1

    def test_filled_numerical_column_accepts_a_numerical_method(self):
        """A per-column numerical method applies whichever rows the split takes."""
        frame = _frame("numerical", _validation_row())
        targets = np.random.default_rng(1).normal(size=_N_ROWS)
        datamodule = _datamodule(PreprocessingConfig(feature_preprocessing={"sparse": "standardization"}))

        with pytest.warns(DataWarning, match="no observed value in the training partition"):
            datamodule.preprocess_data(frame, targets, random_state=_SEED)

        numerical, _, _ = datamodule.preprocessor.get_feature_info(verbose=False)
        assert "sparse" in numerical

    def test_warning_names_the_label_the_caller_gave(self):
        """Non-string labels are replaced by positions for PreTab; the warning shows the original."""
        frame = _frame("numerical", _validation_row()).set_axis([7, 5], axis=1)
        targets = np.random.default_rng(1).normal(size=_N_ROWS)
        datamodule = _datamodule()

        with pytest.warns(DataWarning, match=r"no observed value in the training partition.*\['5'\]"):
            datamodule.preprocess_data(frame, targets, random_state=_SEED)

    def test_array_column_observed_only_in_the_validation_partition_is_filled(self):
        values = _frame("numerical", _validation_row()).to_numpy()
        targets = np.random.default_rng(1).normal(size=_N_ROWS)
        datamodule = _datamodule()

        with pytest.warns(DataWarning, match=r"no observed value in the training partition.*\['1'\]"):
            datamodule.preprocess_data(values, targets, random_state=_SEED)

        assert not np.isnan(values[:, 0]).any()
        assert np.isnan(values[:, 1]).sum() == _N_ROWS - 1  # the caller's array is not modified
        assert bool((np.asarray(datamodule.X_train)[:, 1] == 0).all())
        numerical, categorical, _ = datamodule.preprocessor.get_feature_info(verbose=False)
        assert len(numerical) + len(categorical) == 2

    def test_fitted_preprocessing_is_reused_without_filling(self):
        """With fit_preprocessing=False the fitted imputer fills the column, as in validation data."""
        targets = np.random.default_rng(1).normal(size=_N_ROWS)
        datamodule = _datamodule()
        observed = pd.DataFrame({"a": np.random.default_rng(0).normal(size=_N_ROWS), "sparse": 1.0})
        datamodule.preprocess_data(observed, targets, random_state=_SEED)

        with warnings.catch_warnings():
            warnings.simplefilter("error", DataWarning)
            datamodule.preprocess_data(
                _frame("numerical", _validation_row()), targets, random_state=_SEED, fit_preprocessing=False
            )

        assert bool(_partition(datamodule, "X_train")["sparse"].isna().all())
