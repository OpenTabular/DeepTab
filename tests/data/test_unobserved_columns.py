"""A column without observed values in the training partition must not break preprocessing."""

import inspect
import os
import types
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from deeptab.configs import PreprocessingConfig
from deeptab.core.exceptions import DataWarning
from deeptab.core.preprocessing import build_preprocessor
from deeptab.core.sklearn_compat import fill_unobserved_columns, fill_unobserved_training_columns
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

        with pytest.warns(DataWarning, match="no observed value in the training data.*'sparse'"):
            datamodule.preprocess_data(frame, targets, random_state=_SEED)

        fill = 0 if kind == "numerical" else "missing"
        training_column = _partition(datamodule, "X_train")["sparse"]
        assert bool((training_column == fill).all())
        # The validation partition gets the same constant: the preprocessor is
        # fitted on a constant column and could not scale the observed value.
        validation_column = _partition(datamodule, "X_val")["sparse"]
        assert bool((validation_column == fill).all())
        assert validation_column.dtype == training_column.dtype
        assert frame["sparse"].notna().sum() == 1  # the caller's frame is not modified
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

        with pytest.warns(DataWarning, match="no observed value in the training data"):
            datamodule.preprocess_data(frame, targets, random_state=_SEED)

        numerical, _, _ = datamodule.preprocessor.get_feature_info(verbose=False)
        assert "sparse" in numerical

    def test_warning_names_the_label_the_caller_gave(self):
        """Non-string labels are replaced by positions for PreTab; the warning shows the original."""
        frame = _frame("numerical", _validation_row()).set_axis([7, 5], axis=1)
        targets = np.random.default_rng(1).normal(size=_N_ROWS)
        datamodule = _datamodule()

        with pytest.warns(DataWarning, match=r"no observed value in the training data.*\['5'\]"):
            datamodule.preprocess_data(frame, targets, random_state=_SEED)

    def test_array_column_observed_only_in_the_validation_partition_is_filled(self):
        values = _frame("numerical", _validation_row()).to_numpy()
        targets = np.random.default_rng(1).normal(size=_N_ROWS)
        datamodule = _datamodule()

        with pytest.warns(DataWarning, match=r"no observed value in the training data.*\['1'\]"):
            datamodule.preprocess_data(values, targets, random_state=_SEED)

        assert bool((np.asarray(datamodule.X_train)[:, 1] == 0).all())
        assert bool((np.asarray(datamodule.X_val)[:, 1] == 0).all())
        numerical, categorical, _ = datamodule.preprocessor.get_feature_info(verbose=False)
        assert len(numerical) + len(categorical) == 2

    @pytest.mark.parametrize("container", ["frame", "array"])
    def test_explicit_partitions_are_filled_in_copies(self, container):
        """Explicit partitions reach the data module without a split, so it works on the caller's objects."""
        rng = np.random.default_rng(0)
        training = pd.DataFrame({"a": rng.normal(size=40), "sparse": np.nan})
        validation = pd.DataFrame({"a": rng.normal(size=10), "sparse": np.nan})
        validation.loc[0, "sparse"] = 52000.0
        if container == "array":
            training, validation = training.to_numpy(), validation.to_numpy()
        datamodule = _datamodule()

        with pytest.warns(DataWarning, match="no observed value in the training data.*in the validation data as well"):
            datamodule.preprocess_data(training, rng.normal(size=40), validation, rng.normal(size=10))

        assert bool((np.asarray(datamodule.X_train)[:, 1] == 0).all())
        assert bool((np.asarray(datamodule.X_val)[:, 1] == 0).all())
        assert int(pd.isna(np.asarray(training)[:, 1]).sum()) == 40
        assert int(pd.isna(np.asarray(validation)[:, 1]).sum()) == 9

    def test_validation_data_with_other_columns_is_left_alone(self):
        """Columns that cannot be matched by position are not touched; the column check reports them."""
        rng = np.random.default_rng(0)
        training = pd.DataFrame({"a": rng.normal(size=40), "sparse": np.nan})
        validation = pd.DataFrame({"sparse": rng.normal(size=10), "a": rng.normal(size=10)})

        with pytest.warns(DataWarning, match="no observed value in the training data") as caught:
            filled, untouched = fill_unobserved_training_columns(training, validation)

        assert "in the validation data as well" not in str(caught[0].message)
        assert untouched is validation
        assert bool((filled["sparse"] == 0).all())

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


def _call(callback):
    return callback()


def test_warning_names_the_caller_of_the_outermost_package_call():
    """A search calls fit() through another library; the warning still names the code that started it."""
    import deeptab

    # A function whose code object lies inside the package. It stands in for a public method
    # that reaches the data through a callback of another library, as the hyperparameter search does.
    inside_the_package = os.path.join(os.path.dirname(deeptab.__file__), "_stand_in.py")
    public_method = types.FunctionType(_call.__code__.replace(co_filename=inside_the_package), globals())
    training = pd.DataFrame({"a": [1.0, 2.0], "sparse": [np.nan, np.nan]})

    def other_library():
        return fill_unobserved_training_columns(training)

    with pytest.warns(DataWarning, match="no observed value in the training data") as caught:
        line = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
        public_method(other_library)

    assert [(warning.filename, warning.lineno) for warning in caught] == [(__file__, line)]
