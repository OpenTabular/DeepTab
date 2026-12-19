"""Small sklearn-compatibility helpers shared by estimator bases."""

from __future__ import annotations

import inspect
import os
from typing import Any

import numpy as np
import pandas as pd

from deeptab.core.exceptions import (
    ColumnDtypeError,
    column_count_error,
    column_dtype_error,
    column_name_error,
    duplicate_columns_error,
    empty_data_error,
    warn_data,
)


def ensure_dataframe(X: Any, context: str = "fit") -> pd.DataFrame:
    """Return ``X`` as a DataFrame, casting dtypes that sklearn preprocessing cannot handle.

    - 1-D arrays raise :exc:`ValueError` following sklearn convention.
    - Empty DataFrames raise :exc:`~deeptab.core.exceptions.EmptyDataError`.
    - Duplicate column names raise :exc:`~deeptab.core.exceptions.DuplicateColumnsError`.
    - ``bool`` columns are silently cast to ``int8``; they represent valid binary
      features but sklearn's ``SimpleImputer`` rejects the ``bool`` dtype.
    - ``category`` columns are silently cast to ``object`` so they are detected and
      preprocessed as categorical features (the underlying categories are kept).
    - pandas ``string`` columns (e.g. from ``DataFrame.convert_dtypes()``) are
      silently cast to ``object``, since scikit-learn's imputer cannot handle the
      ``pd.NA`` missing-value marker they use.
    - Python ``None`` and ``pd.NA`` in object columns are silently replaced with
      ``np.nan`` so missing values are recognized consistently regardless of which
      sentinel the input used.
    - Any remaining non-numeric, non-object column dtype raises
      :exc:`~deeptab.core.exceptions.ColumnDtypeError` naming each offending column.
    - For training data (``context="fit"``), columns where every value is NaN are
      filled with a constant (0 for numeric columns, a sentinel category for object
      columns) and issue a :class:`~deeptab.core.exceptions.DataWarning`. Validation
      and prediction inputs keep their NaN values so the imputer fitted on the
      training data fills them; a single-row prediction with a missing value would
      otherwise count as an all-NaN column. A column that is entirely NaN only in
      the training partition of an automatic validation split is filled later, by
      :meth:`~deeptab.data.datamodule.TabularDataModule.preprocess_data`.

    Parameters
    ----------
    X:
        Input data.  Converted to :class:`pandas.DataFrame` if necessary.
    context:
        Name of the calling method (used in error messages). Only ``"fit"``
        applies the all-NaN column fill.
    """
    # Reject 1-D input early: sklearn convention requires 2-D feature arrays.
    _arr = np.asarray(X) if not isinstance(X, pd.DataFrame | pd.Series) else X
    if getattr(_arr, "ndim", 2) == 1:
        raise ValueError(
            "Expected 2D array, got 1D array instead.\n"
            "Reshape your data either using array.reshape(-1, 1) if your data has "
            "a single feature or array.reshape(1, -1) if it contains a single sample."
        )

    df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

    if df.shape[0] == 0 or df.shape[1] == 0:
        raise empty_data_error(context)

    if not df.columns.is_unique:
        counts = df.columns.value_counts()
        dupes = sorted(str(c) for c, n in counts.items() if n > 1)
        raise duplicate_columns_error(dupes)

    # bool → int8: valid binary feature, but SimpleImputer rejects bool dtype
    bool_cols = [c for c, dt in df.dtypes.items() if dt is np.dtype(bool)]
    if bool_cols:
        df = df.copy()
        df[bool_cols] = df[bool_cols].astype("int8")

    # category → object: treat pandas categoricals as categorical features.
    # The dtype detector downstream keys off object/string dtype, so cast here
    # while preserving the underlying category values.
    cat_cols = [c for c, dt in df.dtypes.items() if isinstance(dt, pd.CategoricalDtype)]
    if cat_cols:
        if not bool_cols:
            df = df.copy()
        df = df.astype(dict.fromkeys(cat_cols, "object"))

    # string → object: pandas "string" columns mark missing values with pd.NA,
    # which SimpleImputer cannot compare. As object columns, the None → NaN step
    # below normalizes their missing values like any other categorical column.
    string_cols = [c for c, dt in df.dtypes.items() if isinstance(dt, pd.StringDtype)]
    if string_cols:
        df = df.astype(dict.fromkeys(string_cols, "object"))

    # None → NaN: object columns may mix Python's None and np.nan as missing-value
    # markers. SimpleImputer only recognizes np.nan by default, so a stray None
    # competes as if it were a real category value instead of being imputed.
    obj_cols = [c for c, dt in df.dtypes.items() if pd.api.types.is_object_dtype(dt)]
    if obj_cols:
        if not bool_cols and not cat_cols:
            df = df.copy()
        df[obj_cols] = df[obj_cols].where(df[obj_cols].notna(), np.nan)

    # Catch any other dtype that is neither numeric nor object/string
    bad_cols = [
        (str(c), dt)
        for c, dt in df.dtypes.items()
        if not (
            pd.api.types.is_numeric_dtype(dt) or pd.api.types.is_object_dtype(dt) or pd.api.types.is_string_dtype(dt)
        )
    ]
    if bad_cols:
        raise column_dtype_error(bad_cols)

    # Columns where every value is NaN carry no information to impute from, so fill
    # them with a constant here rather than leaving it to PreTab's own imputer, which
    # cannot compute a mean/median from zero observed values and simply drops the
    # column instead.
    all_nan_cols: list[Any] = []
    if context == "fit":
        df, all_nan_cols = fill_unobserved_columns(df)
    if all_nan_cols:
        warn_data(
            f"The following column(s) are entirely NaN and were imputed with a "
            f"constant: {[str(c) for c in all_nan_cols]}. Consider dropping them before calling fit().",
            stacklevel=4,
        )

    return df


def fill_unobserved_columns(df: pd.DataFrame, *, keep_dtype: bool = False) -> tuple[pd.DataFrame, list[Any]]:
    """Fill the columns of *df* that hold no observed value with a constant.

    PreTab's imputer cannot compute a statistic from zero observed values. It
    drops such a column from its output but still reports it as a feature, so
    the network is built for a column the data never contains. The data a
    preprocessor is fitted on must therefore have no such column.

    Parameters
    ----------
    df : pandas.DataFrame
        The data a preprocessor is about to be fitted on.
    keep_dtype : bool, default=False
        Whether a filled numeric column keeps its dtype. With ``False`` the
        column becomes the integer ``0``. With ``True`` it becomes ``0`` in its
        own dtype, so a float column stays a float column and PreTab infers
        the feature type it would infer from the column's observed values.

    Returns
    -------
    df : pandas.DataFrame
        *df* itself when every column has an observed value. Otherwise a copy
        in which each unobserved numeric column is ``0`` and each other
        unobserved column is the category ``"missing"``.
    filled : list
        Labels of the columns that were filled.
    """
    # Columns are addressed by position, so duplicate labels reach the
    # preprocessor's own check instead of failing here.
    positions = np.flatnonzero(np.asarray(df.isna().all(axis=0), dtype=bool))
    if positions.size == 0:
        return df, []
    df = df.copy()
    for position in positions:
        dtype = df.dtypes.iloc[position]
        if not pd.api.types.is_numeric_dtype(dtype):
            df.isetitem(position, "missing")
        elif keep_dtype:
            df.isetitem(position, pd.Series(0, index=df.index, dtype=dtype))
        else:
            df.isetitem(position, 0)
    return df, [df.columns[position] for position in positions]


def _fill_unobserved_array_columns(array: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Fill the columns of a 2-D *array* that hold no observed value; return their positions."""
    positions = np.flatnonzero(pd.isna(array).all(axis=0))
    if positions.size == 0:
        return array, []
    array = array.copy()
    array[:, positions] = 0 if np.issubdtype(array.dtype, np.number) else "missing"
    return array, positions.tolist()


def _stacklevel_of_caller() -> int:
    """Return the ``stacklevel`` at which :func:`warn_data` reports the code that called DeepTab.

    A warning about the training data is raised several calls below ``fit()``,
    at a depth that differs between the estimator families, so no fixed level
    names the line that called DeepTab.
    """
    package = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
    frame = inspect.currentframe()
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package):
        frame = frame.f_back
        level += 1
    return level


def fill_unobserved_training_columns(X: Any) -> Any:
    """Fill the columns of a training partition that hold no observed value.

    :func:`ensure_dataframe` fills the columns that are empty in all the data
    passed to ``fit()``. A column can still be empty in the training partition
    of an automatic validation split, when its observed values all fell into
    the validation partition. The preprocessor is fitted on the training
    partition, so such a column is filled here and named in a
    :class:`~deeptab.core.exceptions.DataWarning`.

    A numeric column is filled with ``0`` in its own dtype and every other
    column with the category ``"missing"``. Keeping the dtype keeps the feature
    type: a float column stays numerical whichever rows the split takes. The
    integer ``0`` would turn it into a categorical feature for that split only.

    Parameters
    ----------
    X : pandas.DataFrame or numpy.ndarray
        The training partition a preprocessor is about to be fitted on. Any
        other input is returned as it is.

    Returns
    -------
    pandas.DataFrame or numpy.ndarray
        *X* itself, or a copy with the unobserved columns filled.
    """
    if isinstance(X, pd.DataFrame):
        X, filled = fill_unobserved_columns(X, keep_dtype=True)
    elif isinstance(X, np.ndarray) and X.ndim == 2:
        X, filled = _fill_unobserved_array_columns(X)
    else:
        return X
    if filled:
        warn_data(
            f"The following column(s) have no observed value in the training partition and were "
            f"imputed with a constant there: {[str(c) for c in filled]}. Any observed values of "
            f"these columns are in the validation partition, which keeps them. Consider dropping "
            f"these columns, or split the data yourself (X_val) so that the training data observes them.",
            stacklevel=_stacklevel_of_caller(),
        )
    return X


def set_input_feature_attributes(estimator: Any, X: pd.DataFrame) -> None:
    """Set fitted-input attributes following sklearn conventions."""
    estimator.n_features_in_ = X.shape[1]
    estimator.input_columns_ = list(X.columns)

    if all(isinstance(column, str) for column in X.columns):
        estimator.feature_names_in_ = np.asarray(X.columns, dtype=object)
    elif hasattr(estimator, "feature_names_in_"):
        delattr(estimator, "feature_names_in_")


def validate_input_features(estimator: Any, X: Any) -> pd.DataFrame:
    """Validate prediction input against fitted feature count and names.

    Raises
    ------
    ColumnCountError
        If the number of columns differs from what was seen during fit.
    ColumnNameError
        If column names differ from what was seen during fit.
    """
    X_df = ensure_dataframe(X, context="predict")

    expected_n_features = getattr(estimator, "n_features_in_", None)
    if expected_n_features is not None and X_df.shape[1] != expected_n_features:
        raise column_count_error(expected_n_features, X_df.shape[1])

    expected_names = getattr(estimator, "feature_names_in_", None)
    if expected_names is not None:
        if not all(isinstance(column, str) for column in X_df.columns):
            raise column_name_error(
                missing=list(expected_names),
                extra=[],
            )
        expected = list(expected_names)
        actual = list(X_df.columns)
        if actual != expected:
            expected_set = set(expected)
            actual_set = set(actual)
            raise column_name_error(
                missing=sorted(expected_set - actual_set),
                extra=sorted(actual_set - expected_set),
            )

    return X_df
