"""Inference, encoding, and scoring logic for all DeepTab estimators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from sklearn.exceptions import NotFittedError as _SklearnNotFittedError
from sklearn.utils.validation import check_is_fitted
from torch.utils.data import DataLoader
from tqdm import tqdm

from deeptab.core.exceptions import not_fitted_error
from deeptab.core.sklearn_compat import validate_input_features

if TYPE_CHECKING:
    from deeptab.core.interfaces import IDataModule, ITaskModel


class _PredictMixin:
    """Inference, encoding, and internal scoring.

    Responsibilities
    ----------------
    * ``predict`` — abstract; overridden by each concrete estimator to
      return predictions in the expected sklearn shape.
    * ``_validate_predict_input`` — checks the model is fitted and that
      the input columns match those seen during ``fit``.
    * ``encode`` — returns dense embedding vectors from the model backbone
      for a given input DataFrame.
    * ``_score`` — internal helper behind the regressors' ``score()``; it
      applies a metric to the ``predict`` output of the current model.
    """

    if TYPE_CHECKING:
        # Attributes provided by SklearnBase when this mixin is composed.
        # Declared here for static type-checkers only; never initialised in this class.
        config: Any
        _best_model_path: str | None
        _task_model: ITaskModel | None
        _data_module: IDataModule | None

    def _resolve_predict_trainer(self, device):
        """Return the Lightning ``Trainer`` used to run inference.

        When *device* is ``None``, reuses the ``Trainer`` built at fit time
        (whichever accelerator it resolved to). When *device* is given (e.g.
        to force CPU inference around an accelerator-specific kernel bug), a
        lightweight, throwaway ``Trainer`` pinned to that device is built
        instead, so the request actually takes effect rather than being
        silently ignored.

        Parameters
        ----------
        device : str, torch.device, or None
            Device override. An invalid device string raises the same
            ``RuntimeError`` that :class:`torch.device` raises.

        Returns
        -------
        lightning.pytorch.Trainer
        """
        if device is None:
            return self._trainer  # type: ignore[attr-defined]

        resolved = torch.device(device)
        accelerator = "gpu" if resolved.type == "cuda" else resolved.type
        devices = [resolved.index if resolved.index is not None else 0] if resolved.type == "cuda" else 1

        import lightning as pl

        return pl.Trainer(
            accelerator=accelerator,
            devices=devices,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
        )

    def predict(self, X, embeddings=None, device=None):
        """Return predictions for input *X*.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            Input features.
        embeddings : array-like or None, optional
            Pre-computed external embeddings aligned with the rows of *X*.
        device : str or torch.device or None, optional
            Device override for inference (e.g. ``"cpu"`` to force CPU).
            When ``None`` the model's current device is used.

        Returns
        -------
        numpy.ndarray
            1-D array of shape ``(n_samples,)`` for classification and
            regression tasks.

        Raises
        ------
        NotImplementedError
            Always — this method must be overridden by each concrete subclass.
        """
        raise NotImplementedError("The 'predict' method is not implemented in the Parent class.")

    def _validate_predict_input(self, X, method="predict"):
        """Check the model is fitted and validate the input feature columns.

        Parameters
        ----------
        X : array-like or DataFrame
            Raw input to be passed to ``predict``.
        method : str, default="predict"
            Name of the calling method, included in the error message when
            the model is not fitted.

        Returns
        -------
        pandas.DataFrame
            The validated and coerced input, with columns verified against
            those seen during ``fit``.

        Raises
        ------
        deeptab.core.exceptions.NotFittedError
            If ``fit`` has not been called yet.
        deeptab.core.exceptions.ColumnCountError
            If the number of columns differs from ``n_features_in_``.
        """
        try:
            check_is_fitted(self)
        except _SklearnNotFittedError as exc:
            raise not_fitted_error(type(self).__name__, method) from exc
        return validate_input_features(self, X)

    def _score(self, X, y, embeddings, metric):
        """Evaluate *metric* on *X* / *y* using the estimator's current weights.

        ``fit()`` already restores the best checkpoint before returning, so the
        score reflects the same model that ``predict`` uses. The checkpoint file
        is not read again, so scoring neither depends on it still existing nor
        discards changes made to the model after fitting.

        Parameters
        ----------
        X : array-like or DataFrame
            Input features.
        y : array-like
            True target values.
        embeddings : array-like or None
            Pre-computed external embeddings aligned with *X*.
        metric : Callable[[array-like, array-like], float]
            A scoring callable that accepts ``(y_true, y_pred)`` and
            returns a scalar (lower = better for losses, higher = better
            for accuracy-style metrics).

        Returns
        -------
        float
            The metric value computed on the predictions.
        """
        predictions = self.predict(X, embeddings)

        return metric(y, predictions)

    def encode(self, X, embeddings=None, batch_size=64):
        """Return contextualized feature tokens from the fitted model backbone.

        Runs the backbone in evaluation mode without gradients and concatenates
        batches in input order. The model remains in evaluation mode afterward,
        as it does after ``predict``. No pooling or prediction head is applied.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            Input features to encode. They are coerced and checked against
            the columns seen during ``fit`` exactly as in ``predict``.
        embeddings : array-like or None, optional
            Pre-computed external embeddings aligned with the rows of *X*.
        batch_size : int, default=64
            Number of samples processed in each forward pass.

        Returns
        -------
        torch.Tensor of shape (n_samples, n_tokens, hidden_dim)
            Contextualized tokens without gradients. The token count includes
            the CLS token when enabled and any external embedding tokens.
            The final dimension is the backbone's output width, which can
            differ from ``d_model`` for recurrent models.

        Raises
        ------
        ValueError
            If the model has not been fitted, lacks an embedding layer, or
            has no supported contextualizing block, or if *X* is
            one-dimensional.
        deeptab.core.exceptions.ColumnCountError
            If the number of columns differs from ``n_features_in_``.
        deeptab.core.exceptions.ColumnNameError
            If the column names differ from ``feature_names_in_``.
        deeptab.core.exceptions.DataError
            For any other input that ``predict`` rejects: an empty table
            (``EmptyDataError``), duplicate column names
            (``DuplicateColumnsError``) or a column of an unsupported dtype,
            such as datetime (``ColumnDtypeError``).

        Notes
        -----
        Supported backbones include FTTransformer, TabTransformer, SAINT,
        Mambular, MambAttention, and TabulaRNN. They require an embedding layer
        and a contextualizing block named ``encoder``, ``mamba``, ``rnn``, or
        ``lstm``. MLP does not support encoding, even with embeddings enabled,
        because it lacks such a block. Models with cross-row attention, such
        as SAINT, can depend on batch composition even in evaluation mode.

        Examples
        --------
        >>> from deeptab.configs import FTTransformerConfig
        >>> from deeptab.models import FTTransformerClassifier
        >>> clf = FTTransformerClassifier(model_config=FTTransformerConfig(d_model=16, n_heads=4))
        >>> clf.fit(X_train, y_train)
        >>> tokens = clf.encode(X_test)
        >>> tokens.ndim
        3
        """
        if self._task_model is None or self._data_module is None:
            raise ValueError("The model or data module has not been fitted yet.")

        # Coerce and check X as predict() does, so both accept the same input
        # and reject the same column mismatches.
        X = validate_input_features(self, X, context="encode")
        encoded_dataset = self._data_module.preprocess_new_data(X, embeddings)
        data_loader = DataLoader(encoded_dataset, batch_size=batch_size, shuffle=False)

        self._task_model.eval()
        encoded_outputs = []
        with torch.no_grad():
            for batch in tqdm(data_loader):
                emb = self._task_model.estimator.encode(batch)  # type: ignore[union-attr]
                encoded_outputs.append(emb)

        return torch.cat(encoded_outputs, dim=0)
