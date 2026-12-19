import time
import warnings
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import lightning as pl
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from deeptab.configs import TrainerConfig
from deeptab.core.exceptions import invalid_data_error, not_fitted_error, unsupported_param_error
from deeptab.core.preprocessing import build_preprocessor
from deeptab.core.serialization import (
    _warn_extension,
    build_save_bundle,
    resolve_inference_accelerator,
    restore_base_state,
    restore_loaded_metadata,
    restore_retrieval_state,
)
from deeptab.core.sklearn_compat import ensure_dataframe, set_input_feature_attributes, validate_input_features
from deeptab.data.datamodule import TabularDataModule
from deeptab.distributions import get_distribution
from deeptab.metrics import get_default_metrics_dict
from deeptab.models._mixins.fit import _build_trainer_callbacks
from deeptab.models.base import SklearnBase, _validate_fit_inputs
from deeptab.training import TaskModel


def _as_numpy(value):
    """Return *value* as a NumPy array; tensors are moved to the CPU first."""
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _same_family_options(options: dict, stored: dict) -> bool:
    """Compare family options, treating arrays and tensors (e.g. quantile levels) by value.

    A plain ``options != stored`` raises for array values, because NumPy and
    torch cannot turn an element-wise comparison into a single truth value.
    """
    if options.keys() != stored.keys():
        return False
    for key, value in options.items():
        other = stored[key]
        if isinstance(value, np.ndarray | torch.Tensor) or isinstance(other, np.ndarray | torch.Tensor):
            if not np.array_equal(_as_numpy(value), _as_numpy(other)):
                return False
        elif value != other:
            return False
    return True


class SklearnBaseLSS(SklearnBase):
    """Distributional regression base class (LSS variant of SklearnBase).

    Inherits all sklearn compatibility, parameter management, serialization,
    HPO, and observability from ``SklearnBase``. Overrides ``build_model``,
    ``fit``, ``predict``, ``save``, and ``load`` to add LSS-specific concerns:
    distribution family selection, ``lss=True`` flag to ``TaskModel``, and
    distribution-transform post-processing in ``predict``.
    """

    def _configure_distribution(self, y, family=None, distributional_kwargs=None, *, allow_change=True):
        family = family or getattr(self, "family_name", "normal")
        if distributional_kwargs is None and family == getattr(self, "family_name", None):
            distributional_kwargs = getattr(self, "distributional_kwargs_", {})
        options = deepcopy(distributional_kwargs or {})
        if family == "categorical":
            count = len(np.unique(y))
            if options.get("num_classes", count) != count:
                raise ValueError("Categorical num_classes must match the number of target classes")
            options["num_classes"] = count
        elif family == "dirichlet":
            targets = np.asarray(y)
            if targets.ndim != 2 or targets.shape[1] < 2:
                raise ValueError(
                    "Dirichlet targets must have shape (n_samples, n_components) with at least two components"
                )
            count = targets.shape[1]
            if options.get("num_classes", count) != count:
                raise ValueError("Dirichlet num_classes must match the number of target components")
            options["num_classes"] = count
        if not allow_change:
            if family != getattr(self, "family_name", None) or not _same_family_options(
                options, getattr(self, "distributional_kwargs_", {})
            ):
                raise ValueError("Changing the distribution family or options requires rebuild=True")
            return
        self.family = get_distribution(family, **options)
        self.family_name = family
        self.distributional_kwargs_ = options

    def build_model(
        self,
        X,
        y,
        val_size: float = 0.2,
        X_val=None,
        y_val=None,
        random_state: int | None = 101,
        batch_size: int = 128,
        shuffle: bool = True,
        lr: float | None = None,
        lr_patience: int | None = None,
        lr_factor: float | None = None,
        weight_decay: float | None = None,
        train_metrics: dict[str, Callable] | None = None,
        val_metrics: dict[str, Callable] | None = None,
        dataloader_kwargs=None,
        family=None,
        distributional_kwargs=None,
        monitor: str | None = None,
        mode: str | None = None,
    ):
        """Builds the model using the provided training data.

        Parameters
        ----------
        X : DataFrame or array-like, shape (n_samples, n_features)
            The training input samples.
        y : array-like, shape (n_samples,) or (n_samples, n_targets)
            The target values (real numbers).
        val_size : float, default=0.2
            The proportion of the dataset to include in the validation split if `X_val` is None.
            Ignored if `X_val` is provided.
        X_val : DataFrame or array-like, shape (n_samples, n_features), optional
            The validation input samples. If provided, `X` and `y` are not split and this data is used for validation.
        y_val : array-like, shape (n_samples,) or (n_samples, n_targets), optional
            The validation target values. Required if `X_val` is provided.
        random_state : int or None, default=101
            Controls the shuffling applied to the data before applying the split.
        batch_size : int, default=128
            Number of samples per gradient update.
        shuffle : bool, default=True
            Whether to shuffle the training data before each epoch.
        lr : float or None, default=None
            Learning rate for the optimizer. Falls back to the active
            `TrainerConfig`'s value, or 1e-4 when no `TrainerConfig` is set.
        lr_patience : int or None, default=None
            Epochs without improvement before reducing the learning rate.
            ``None`` uses the active ``TrainerConfig`` value.
        lr_factor : float or None, default=None
            Learning-rate reduction factor. ``None`` uses the active
            ``TrainerConfig`` value.
        train_metrics : dict, default=None
            torch.metrics dict to be logged during training.
        val_metrics : dict, default=None
            torch.metrics dict to be logged during validation.
        weight_decay : float or None, default=None
            Weight decay (L2 penalty) coefficient. Falls back to the active
            `TrainerConfig`'s value, or 1e-6 when no `TrainerConfig` is set.
        dataloader_kwargs : dict or None, default=None
            Extra PyTorch DataLoader keyword arguments. ``None`` adds none.
        family : str, optional
            Distribution family. Reuses the selected family, or defaults to
            ``"normal"`` on a new estimator.
        distributional_kwargs : dict, optional
            Family constructor options, such as quantiles or mixture size.
            Reuses the selected options when omitted for the same family.

        Returns
        -------
        self : object
            The built distributional regressor. Its weights are untrained, so
            the estimator counts as unfitted (``predict()`` raises
            ``NotFittedError``) until ``fit()`` completes.
        """
        # The rebuilt network has untrained weights, so a previous fit() no
        # longer describes this estimator until it is fitted again.
        self._mark_unfitted()
        if dataloader_kwargs is None:
            dataloader_kwargs = {}
        self._configure_distribution(y, family, distributional_kwargs)

        # When trainer_config is active, resolve lr / scheduler params from it
        if self.trainer_config is not None:
            tc = self.trainer_config
            if lr is None:
                lr = tc.lr
            if lr_patience is None:
                lr_patience = tc.lr_patience
            if lr_factor is None:
                lr_factor = tc.lr_factor
            if weight_decay is None:
                weight_decay = tc.weight_decay

        # Re-sync preprocessor from current preprocessing_config state so that
        # direct mutations (e.g. clf.preprocessing_config.n_bins = 8) are
        # honoured on the next fit(), consistent with set_params() behaviour.
        # Rebuilt unconditionally (even without an explicit preprocessing_config)
        # because the task, unlike for classifiers/regressors, is only knowable
        # once the distribution family is set, just above.
        if self.preprocessing_config is not None:
            self._preprocessor_kwargs = self.preprocessing_config.to_preprocessor_kwargs()
        previous_preprocessor = self._preprocessor
        self._preprocessor = build_preprocessor(
            self.preprocessing_config,
            task="classification" if getattr(self, "family_name", None) == "categorical" else "regression",
            random_state=random_state,
            observability_config=getattr(self, "_observability_config", None),
        )
        if (
            self.preprocessing_config is None
            and self._preprocessor_kwargs
            and hasattr(previous_preprocessor, "get_params")
        ):
            # Without a preprocessing_config, set_params() applies flat
            # preprocessing parameters (e.g. cat_cutoff) to the current
            # preprocessor, as for classifiers and regressors. Carry them
            # over; the task, seed and verbosity are this fit's own. Without
            # flat parameters there is nothing to carry over: the current
            # preprocessor may then be a leftover, such as the fitted one a
            # load() restored after its preprocessing_config was removed.
            self._preprocessor.set_params(
                **{
                    name: value
                    for name, value in previous_preprocessor.get_params(deep=False).items()
                    if name not in ("task", "random_state", "verbose")
                }
            )

        X = ensure_dataframe(X)
        set_input_feature_attributes(self, X)
        self.classes_ = np.unique(y) if getattr(self, "family_name", None) == "categorical" else None
        if hasattr(y, "values"):
            y = y.values
        if X_val is not None:
            X_val = ensure_dataframe(X_val, context="validation")
            if y_val is not None and hasattr(y_val, "values"):
                y_val = y_val.values
        if self.family_name == "categorical":
            from deeptab.models.classifier_base import _encode_labels

            if self.classes_ is None:
                raise RuntimeError("Categorical class labels are unavailable")
            y = _encode_labels(y, self.classes_)
            if y_val is not None:
                y_val = _encode_labels(y_val, self.classes_, name="y_val")

        self._data_module = TabularDataModule(
            preprocessor=self._preprocessor,
            batch_size=batch_size,
            shuffle=shuffle,
            X_val=X_val,
            y_val=y_val,
            val_size=val_size,
            random_state=random_state,
            regression=getattr(self, "family_name", None) != "categorical",
            vector_targets=self.family_name == "dirichlet",
            **dataloader_kwargs,
        )
        self._data_module.input_columns_ = self.input_columns_

        _t_data = time.monotonic()
        self._data_module.preprocess_data(X, y, X_val, y_val, val_size=val_size, random_state=random_state)
        self._emit_data_created(val_size=val_size, started=_t_data)
        _t_model = time.monotonic()

        # After the first build, self._estimator holds the model *instance*
        # (assigned below). Resolve back to the class so repeated builds
        # (e.g. HPO trials or a refit) construct a fresh model correctly.
        _model_class = self._estimator if isinstance(self._estimator, type) else type(self._estimator)
        tc = self.trainer_config if self.trainer_config is not None else TrainerConfig()
        self._task_model = TaskModel(
            model_class=_model_class,  # type: ignore
            num_classes=self.family.param_count,
            family=self.family,
            config=self.config,
            feature_information=(
                self._data_module.num_feature_info,
                self._data_module.cat_feature_info,
                self._data_module.embedding_feature_info,
            ),
            lr=lr if lr is not None else getattr(self.config, "lr", None),
            lr_patience=(lr_patience if lr_patience is not None else getattr(self.config, "lr_patience", None)),
            lr_factor=lr_factor if lr_factor is not None else getattr(self.config, "lr_factor", None),
            weight_decay=(weight_decay if weight_decay is not None else getattr(self.config, "weight_decay", None)),
            lss=True,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            optimizer_type=(  # type: ignore[arg-type]
                self.trainer_config.optimizer_type if self.trainer_config is not None else self._optimizer_type
            ),
            optimizer_args=(
                getattr(self.trainer_config, "optimizer_kwargs", None) or self._optimizer_kwargs
                if self.trainer_config is not None
                else self._optimizer_kwargs
            ),
            scheduler_type=tc.scheduler_type,
            scheduler_kwargs=tc.scheduler_kwargs,
            monitor=tc.scheduler_monitor
            if tc.scheduler_monitor is not None
            else (monitor if monitor is not None else tc.monitor),
            mode=mode if mode is not None else tc.mode,
            scheduler_interval=tc.scheduler_interval,
            scheduler_frequency=tc.scheduler_frequency,
            no_weight_decay_for_bias_and_norm=tc.no_weight_decay_for_bias_and_norm,
        )

        self._built = True
        self._estimator = self._task_model.estimator
        self._emit_model_created(started=_t_model)

        return self

    def fit(
        self,
        X,
        y,
        family,
        val_size: float | None = None,
        X_val=None,
        y_val=None,
        max_epochs: int | None = None,
        random_state: int | None = None,
        batch_size: int | None = None,
        shuffle: bool | None = None,
        patience: int | None = None,
        monitor: str | None = None,
        mode: str | None = None,
        lr: float | None = None,
        lr_patience: int | None = None,
        lr_factor: float | None = None,
        weight_decay: float | None = None,
        checkpoint_path: str | None = None,
        distributional_kwargs=None,
        train_metrics: dict[str, Callable] | None = None,
        val_metrics: dict[str, Callable] | None = None,
        dataloader_kwargs=None,
        rebuild=True,
        **trainer_kwargs,
    ):
        """Trains the regression model using the provided training data. Optionally, a separate validation set can be
        used.

        Parameters
        ----------
        X : DataFrame or array-like, shape (n_samples, n_features)
            The training input samples.
        y : array-like, shape (n_samples,) or (n_samples, n_targets)
            The target values (real numbers).
        family : str
            The name of the distribution family to use for the loss function. Examples include 'normal'
            for regression tasks.
        val_size : float or None, default=None
            The proportion of the dataset to include in the validation split if `X_val` is None.
            Ignored if `X_val` is provided. Falls back to the active `TrainerConfig`'s
            value, or 0.2 when no `TrainerConfig` is set.
        X_val : DataFrame or array-like, shape (n_samples, n_features), optional
            The validation input samples. If provided, `X` and `y` are not split and this data is used for validation.
        y_val : array-like, shape (n_samples,) or (n_samples, n_targets), optional
            The validation target values. Required if `X_val` is provided.
        max_epochs : int or None, default=None
            Maximum number of epochs for training. Falls back to the active
            `TrainerConfig`'s value, or 100 when no `TrainerConfig` is set.
        random_state : int or None, default=None
            RNG seed for reproducibility. An explicit value here always wins
            over the ``random_state`` fixed at construction time. When both
            are ``None``, no reseeding happens, so any external
            ``set_seed``/``seed_context`` call already in effect is left
            untouched.
        batch_size : int or None, default=None
            Number of samples per gradient update. Falls back to the active
            `TrainerConfig`'s value, or 128 when no `TrainerConfig` is set.
        shuffle : bool or None, default=None
            Whether to shuffle the training data before each epoch. Falls back
            to the active `TrainerConfig`'s value, or `True` when no
            `TrainerConfig` is set.
        patience : int or None, default=None
            Number of epochs with no improvement on the validation loss to wait
            before early stopping. Falls back to the active `TrainerConfig`'s
            value, or 15 when no `TrainerConfig` is set.
        monitor : str or None, default=None
            The metric for early stopping and best checkpoint selection. Falls back to the active
            `TrainerConfig`'s value, or "val_loss" when no `TrainerConfig` is set.
            Plateau schedulers inherit it unless `scheduler_monitor` is explicit.
            Unknown or unavailable names raise `ValueError` before replacing fitted state.
        mode : str or None, default=None
            Whether the monitored metric should be minimized (`min`) or
            maximized (`max`). Falls back to the active `TrainerConfig`'s value,
            or "min" when no `TrainerConfig` is set.
            An explicit `scheduler_kwargs["mode"]` wins for the plateau scheduler only.
            Per-call overrides are resolved again on continuation without mutating config.
        lr : float or None, default=None
            Learning rate for the optimizer. Falls back to the active
            `TrainerConfig`'s value, or 1e-4 when no `TrainerConfig` is set.
        lr_patience : int or None, default=None
            Epochs without improvement before reducing the learning rate.
            ``None`` uses the active ``TrainerConfig`` value.
        lr_factor : float or None, default=None
            Learning-rate reduction factor. ``None`` uses the active
            ``TrainerConfig`` value.
        weight_decay : float or None, default=None
            Weight decay (L2 penalty) coefficient. Falls back to the active
            `TrainerConfig`'s value, or 1e-6 when no `TrainerConfig` is set.
        distributional_kwargs : dict, default=None
            any arguments taht are specific for a certain distribution.
        train_metrics : dict, default=None
            torch.metrics dict to be logged during training.
        val_metrics : dict, default=None
            torch.metrics dict to be logged during validation.
        checkpoint_path : str or None, default=None
            Path where the checkpoints are being saved. When given, it is used
            as-is (each run must use a distinct path to avoid collisions
            between concurrent fits). Falls back to the active
            `TrainerConfig`'s value, or "model_checkpoints" when no
            `TrainerConfig` is set; in that case each fit writes to its own
            uniquely named sub-directory so parallel/repeated fits never
            collide.
        dataloader_kwargs : dict or None, default=None
            Extra PyTorch DataLoader keyword arguments. ``None`` adds none.
        **trainer_kwargs : Additional keyword arguments for PyTorch Lightning's Trainer class.


        Returns
        -------
        self : object
            The fitted regressor.

        Notes
        -----
        ``rebuild=False`` retains weights, fitted preprocessing, distribution,
        class labels, and metrics while preparing fresh data and loaders.
        Each call starts a new trainer, optimizer, and scheduler rather than
        resuming their previous state. Explicit epoch, learning-rate,
        weight-decay, batch, and loader overrides are honored. Changing
        distribution options or
        replacing metrics requires ``rebuild=True``.

        Targets must be finite and valid for the selected distribution. Target
        dimensions are retained, including Dirichlet component columns. Input
        and distribution-configuration validation errors preserve the previous
        fitted estimator. Failures after rebuilding or training starts invalidate
        prediction until a successful fit. Supply both validation inputs with
        matching feature and target widths.

        Raises
        ------
        deeptab.core.exceptions.UnsupportedParamError
            If the unsupported ``sample_weight`` keyword is supplied. Rejection
            occurs before input validation or changes to estimator state.
        """
        if "sample_weight" in trainer_kwargs:
            raise unsupported_param_error("sample_weight", "weighted-loss fitting")

        # Resolve precedence: an explicit fit() argument always wins; a TrainerConfig
        # value is used only for arguments the caller left unset. TrainerConfig's own
        # field defaults are the single source of truth for "no config at all" too, so
        # there is no separate set of literals to keep in sync.
        tc = self.trainer_config if self.trainer_config is not None else TrainerConfig()
        if max_epochs is None:
            max_epochs = tc.max_epochs
        if batch_size is None:
            batch_size = tc.batch_size
        if val_size is None:
            val_size = tc.val_size
        if shuffle is None:
            shuffle = tc.shuffle
        if patience is None:
            patience = tc.patience
        if monitor is None:
            monitor = tc.monitor
        if mode is None:
            mode = tc.mode
        self._validate_monitoring(
            monitor=monitor,
            mode=mode,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            continuation=not rebuild,
            validation_enabled=X_val is not None or val_size > 0,
            trainer_kwargs=trainer_kwargs,
        )
        # An explicit checkpoint_path (fit() argument) must always be honored as-is.
        _checkpoint_path_explicit = checkpoint_path is not None
        if checkpoint_path is None:
            checkpoint_path = tc.checkpoint_path

        # Validate inputs before any preprocessing or model construction
        family = family or getattr(self, "family_name", "normal")
        _validate_fit_inputs(X, y, regression=True, family=family, X_val=X_val, y_val=y_val)
        y = np.asarray(y)
        if y_val is not None:
            y_val = np.asarray(y_val)

        prepared = None
        if not rebuild:
            self._validate_continuation_options(train_metrics=train_metrics, val_metrics=val_metrics)
            self._configure_distribution(y, family, distributional_kwargs, allow_change=False)
            if family == "categorical":
                from deeptab.models.classifier_base import _encode_labels

                if self.classes_ is None or not np.array_equal(np.unique(y), self.classes_):
                    raise invalid_data_error(
                        "Continuation requires the original categorical labels.",
                        "use rebuild=True to change the class labels or distribution head.",
                    )
                y = _encode_labels(y, self.classes_)
                if y_val is not None:
                    y_val = _encode_labels(y_val, self.classes_, name="y_val")
            prepared = self._prepare_continuation(
                X,
                y,
                regression=family != "categorical",
                X_val=X_val,
                y_val=y_val,
                embeddings=None,
                embeddings_val=None,
                val_size=val_size,
                random_state=self.random_state if random_state is None else random_state,
                batch_size=batch_size,
                shuffle=shuffle,
                stratify=False,
                dataloader_kwargs=dataloader_kwargs,
            )

        # An explicit fit() argument always wins over the random_state fixed at
        # construction time; only fall back to the latter when the caller left
        # the fit() argument unset.
        if random_state is None:
            random_state = self.random_state
        if random_state is not None:
            from deeptab.core.reproducibility import set_seed

            set_seed(random_state)

        self._configure_distribution(y, family, distributional_kwargs, allow_change=rebuild)
        self.is_fitted_ = False
        _run_dir_name = self._start_fit_run(X)

        if rebuild:
            self.build_model(
                X=X,
                y=y,
                val_size=val_size,
                X_val=X_val,
                y_val=y_val,
                random_state=random_state,
                batch_size=batch_size,
                shuffle=shuffle,
                lr=lr,
                lr_patience=lr_patience,
                lr_factor=lr_factor,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                weight_decay=weight_decay,
                dataloader_kwargs=dataloader_kwargs,
                monitor=monitor,
                mode=mode,
            )

        else:
            self._data_module = prepared
            self._configure_continuation(
                lr=lr,
                lr_patience=lr_patience,
                lr_factor=lr_factor,
                weight_decay=weight_decay,
                monitor=monitor,
                mode=mode,
            )

        # Attach the experiment-tracker loggers of the ObservabilityConfig (or
        # no logger at all, so Lightning writes no stray lightning_logs/),
        # unless the caller passed `logger=` explicitly.
        if "logger" not in trainer_kwargs:
            from deeptab.models._mixins.fit import _build_trainer_loggers

            trainer_kwargs["logger"] = _build_trainer_loggers(
                getattr(self, "_observability_config", None), _run_dir_name
            )

        early_stop_callback = EarlyStopping(
            monitor=monitor,
            min_delta=0.00,
            patience=patience,
            verbose=False,
            mode=mode,
            check_on_train_epoch_end=True if monitor.startswith("train_") else None,
        )

        checkpoint_callback = ModelCheckpoint(
            monitor=monitor,
            mode=mode,
            save_on_train_epoch_end=True if monitor.startswith("train_") else None,
            save_top_k=1,
            dirpath=self._checkpoint_dir(checkpoint_path, explicit=_checkpoint_path_explicit),
            filename="best_model",
        )

        # Initialize the trainer and train the model. Any caller-supplied
        # `callbacks=` (e.g. a custom LR logger, an Optuna pruning callback)
        # are merged with the built-in ones.
        self._trainer = pl.Trainer(
            max_epochs=max_epochs,
            callbacks=_build_trainer_callbacks([early_stop_callback, checkpoint_callback], trainer_kwargs),
            **trainer_kwargs,
        )

        # Warm up any data-aware initialization (e.g. NODE/ENODE's threshold
        # init) on a genuine training batch before Lightning's sanity check
        # runs. The sanity check evaluates in eval mode before any training
        # step, and data-aware init only fires in train mode (so it never
        # sees held-out validation data); without this warm-up, the sanity
        # check's forward pass would see uninitialized (NaN) parameters.
        self._task_model.train()  # type: ignore[union-attr]
        self._data_module.setup("fit")  # type: ignore[union-attr]
        with torch.no_grad():
            _warmup_feats, _ = next(iter(self._data_module.train_dataloader()))  # type: ignore[union-attr]
            self._task_model.estimator(*_warmup_feats)  # type: ignore[union-attr]

        _t_train = time.monotonic()
        self._emit_train_started(
            max_epochs=max_epochs, batch_size=batch_size, lr=lr, patience=patience, val_size=val_size
        )
        self._trainer.fit(self._task_model, self._data_module)  # type: ignore

        self._best_model_path = checkpoint_callback.best_model_path
        _best_epoch: int | None = None
        if self._best_model_path:
            torch.serialization.add_safe_globals([type(self.config)])
            checkpoint = torch.load(self._best_model_path, weights_only=False)
            self._task_model.load_state_dict(checkpoint["state_dict"])  # type: ignore
            _best_epoch = checkpoint.get("epoch")

        self._finish_fit_run(X, checkpoint_callback, best_epoch=_best_epoch, train_started=_t_train)
        return self

    def predict(self, X, raw=False, device=None):
        """Predicts target values for the given input samples.

        Parameters
        ----------
        X : DataFrame or array-like, shape (n_samples, n_features)
            The input samples for which to predict target values.


        Returns
        -------
        predictions : ndarray, shape (n_samples,) or (n_samples, n_outputs)
            The predicted target values.
        """
        X = self._validate_predict_input(X, method="predict")
        if self._task_model is None:
            raise not_fitted_error(type(self).__name__, "predict")

        self._emit_event("predict_started", n_samples=len(X))

        # Preprocess the data using the data module
        self._data_module.assign_predict_dataset(X)  # type: ignore[union-attr]

        # Set model to evaluation mode
        self._task_model.eval()

        # Perform inference using PyTorch Lightning's predict function
        predictions_list = self._resolve_predict_trainer(device).predict(self._task_model, self._data_module)  # type: ignore[union-attr, arg-type]

        # Concatenate predictions from all batches
        predictions = torch.cat(predictions_list, dim=0)  # type: ignore[arg-type]

        # Check if ensemble is used
        if getattr(self._estimator, "returns_ensemble", False):  # If using ensemble
            predictions = predictions.mean(dim=1)  # Average over ensemble dimension

        if not raw:
            result = self._task_model.family(predictions).cpu().numpy()  # type: ignore
        else:
            result = predictions.cpu().numpy()
        self._emit_event("predict_completed")
        return result

    def evaluate(self, X, y_true, metrics=None, distribution_family=None):
        """Evaluate the model on the given data using specified metrics.

        Parameters
        ----------
        X : array-like or pd.DataFrame of shape (n_samples, n_features)
            The input samples to predict.
        y_true : array-like of shape (n_samples,)
            The true target values.
        metrics : dict, optional
            A ``{name: callable}`` dictionary of metric functions with signature
            ``metric(y_true, y_pred) -> float``.  Each callable may be a
            :class:`~deeptab.metrics.DeepTabMetric` instance or any plain
            callable.  When a metric has ``needs_raw=True``, raw model logits
            are passed instead of transformed distribution parameters.
            If ``None``, the default metrics for the distribution family are
            used (see :func:`deeptab.metrics.get_default_metrics`).
        distribution_family : str, optional
            Distribution family key (e.g. ``"normal"``, ``"gamma"``).  Inferred
            from the fitted model when ``None``.

        Returns
        -------
        scores : dict
            ``{metric_name: score}`` dictionary.
        """
        # Infer distribution family from model settings if not provided
        if distribution_family is None:
            distribution_family = getattr(self, "family_name", None)
            if distribution_family is None:
                raise not_fitted_error(type(self).__name__, "evaluate")

        # Setup default metrics if none are provided
        if metrics is None:
            metrics = self.get_default_metrics(distribution_family)

        # Obtain both transformed and raw predictions up-front only when needed
        needs_any_raw = any(getattr(fn, "needs_raw", False) for fn in metrics.values())
        predictions_transformed = self.predict(X, raw=False)
        predictions_raw = self.predict(X, raw=True) if needs_any_raw else None

        y_true = np.asarray(y_true)
        if self.family_name == "categorical":
            from deeptab.models.classifier_base import _encode_labels

            if self.classes_ is None:
                raise RuntimeError("Categorical class labels are unavailable")
            y_true = _encode_labels(y_true, self.classes_)
        scores = {}
        for metric_name, metric_func in metrics.items():
            _needs_raw = getattr(metric_func, "needs_raw", False)
            preds = predictions_raw if (_needs_raw and predictions_raw is not None) else predictions_transformed
            try:
                scores[metric_name] = metric_func(y_true, preds)
            except Exception as exc:
                warnings.warn(f"Metric '{metric_name}' failed: {exc}", RuntimeWarning, stacklevel=2)
                scores[metric_name] = float("nan")

        return scores

    def get_default_metrics(self, distribution_family):
        """Return default evaluation metrics for the given distribution family.

        Delegates to :func:`deeptab.metrics.get_default_metrics_dict`, which
        returns a ``{name: DeepTabMetric}`` dictionary covering all supported
        distribution families.

        Parameters
        ----------
        distribution_family : str
            Distribution family key, e.g. ``"normal"``, ``"gamma"``.

        Returns
        -------
        dict
            ``{metric_name: callable}`` dictionary of metric functions.
        """
        family = getattr(self, "family", None)
        if distribution_family == getattr(self, "family_name", None) and family is not None:
            return get_default_metrics_dict("lss", family=family)
        return get_default_metrics_dict("lss", family=distribution_family)

    def score(self, X, y, metric="NLL"):
        """Return negative mean negative log-likelihood for sklearn scoring.

        Parameters
        ----------
        X : array-like or pd.DataFrame of shape (n_samples, n_features)
            The input samples to predict.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            The true target values against which to evaluate the predictions.
        metric : str, default="NLL"
            Only ``"NLL"`` is supported. Its sign is reversed so larger
            scores represent better fits, as expected by scikit-learn.

        Returns
        -------
        score : float
            Negative mean NLL evaluated on raw network parameters. For
            quantile models, this is the negative mean training loss.
        """
        if metric != "NLL":
            raise ValueError(f"Unsupported score metric: {metric!r}; use 'NLL'")
        predictions = self.predict(X, raw=True)
        if self.family_name == "categorical":
            from deeptab.models.classifier_base import _encode_labels

            if self.classes_ is None:
                raise RuntimeError("Categorical class labels are unavailable")
            y = _encode_labels(np.asarray(y), self.classes_)
        loss = self.family.compute_loss(
            torch.as_tensor(predictions, dtype=torch.float32),
            torch.as_tensor(np.asarray(y), dtype=torch.float32).squeeze(-1),
        )
        return -float(loss.detach().cpu())

    def encode(self, X, batch_size=64):
        """Return contextualized feature tokens from a fitted LSS backbone.

        Uses the shared encoding path in evaluation mode without gradients.
        The model remains in evaluation mode afterward. No pooling or
        distribution-parameter head is applied.

        Parameters
        ----------
        X : array-like or DataFrame
            Input data to be encoded.
        batch_size : int, optional, default=64
            Batch size for encoding.

        Returns
        -------
        torch.Tensor of shape (n_samples, n_tokens, hidden_dim)
            Contextualized tokens in input order, including a CLS token when
            enabled. The final dimension is the backbone's output width.

        Raises
        ------
        ValueError
            If the model or data module is not fitted, or the backbone has
            no supported contextualizing block.
        AttributeError
            If the backbone has no embedding layer.

        Notes
        -----
        Encoding requires an embedding layer and a contextualizing block,
        as in FTTransformerLSS, TabTransformerLSS, SAINTLSS, MambularLSS,
        MambAttentionLSS, and TabulaRNNLSS. MLPLSS does not support encoding.
        The second positional argument remains ``batch_size``.
        """
        # Ensure model and data module are initialized
        if self._task_model is None or self._data_module is None:
            raise ValueError("The model or data module has not been fitted yet.")
        if not hasattr(self._task_model.estimator, "embedding_layer"):  # type: ignore[union-attr]
            raise AttributeError(
                f"{type(self._task_model.estimator).__name__} does not have an embedding_layer."  # type: ignore[union-attr]
            )
        return super().encode(X, batch_size=batch_size)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | None = None) -> str:
        """Save the fitted model to *path*.

        The bundle written by this method can be restored with
        :meth:`load`.  It contains all state required for inference:
        the architecture/config, neural-network weights, fitted
        preprocessing state, feature schema and column order, task
        metadata, distribution family, classifier classes for
        categorical LSS models, and package versions for debugging
        reloads across environments.

        The bundle is built by :func:`~deeptab.core.serialization.build_save_bundle`,
        which is the single source of truth for artifact structure across all
        model variants.
        Retrieval models also retain transformed training features and targets
        as detached CPU tensors. Treat their artifacts as training-derived data;
        size grows with the candidate bank.

        Parameters
        ----------
        path : str or None, default=None
            Destination file path (e.g. ``"model.pt"``).  When ``None``
            and a run directory is active (i.e. an ``ObservabilityConfig``
            that creates a run dir was attached before ``fit()``), the model is
            saved to ``<run_dir>/artifacts/model.deeptab`` automatically.
            When no run dir is active either, raises ``ValueError``.

        Returns
        -------
        str
            The resolved path the bundle was written to.

        Raises
        ------
        ValueError
            If the model has not been fitted yet, or *path* is ``None``
            and no run directory is active.
            Also raised if a required candidate bank is missing or incompatible.

        Examples
        --------
        >>> model = MLPLSS()
        >>> model.fit(X_train, y_train, family="normal")
        >>> saved_path = model.save("my_lss_model.deeptab")
        >>> loaded = MLPLSS.load(saved_path)
        >>> predictions = loaded.predict(X_test)
        """
        return super().save(path)

    def _build_save_bundle(self) -> dict[str, Any]:
        """Return the artifact bundle written by :meth:`save`, including the distribution family."""
        return build_save_bundle(self, lss=True, family=self.family_name)

    @classmethod
    def load(cls, path: str, device: str = "cpu"):
        """Load and return a fitted model from *path*.

        Parameters
        ----------
        path : str
            Path to a file previously written by :meth:`save`.
        device : {"cpu", "cuda", "mps", "auto"}, default="cpu"
            Inference device for the reconstructed model. Defaults to ``"cpu"``
            regardless of what hardware it was trained on, so loading is
            reproducible across machines. Pass ``"cuda"``/``"mps"`` to pin a
            single accelerator device, or ``"auto"`` to explicitly opt into
            Lightning's automatic hardware selection; ``"auto"`` still uses a
            single device, never distributed multi-device inference.

        Returns
        -------
        estimator
            A fully reconstructed, ready-to-predict estimator of the same type
            that was saved. Exposes ``artifact_metadata_``,
            ``architecture_metadata_``, ``feature_schema_``, ``input_columns_``,
            ``task_info_``, ``classes_``, and ``versions_`` attributes after
            loading.

        Raises
        ------
        InvalidDeviceError
            If *device* is not one of the supported values.
        DeviceUnavailableError
            If *device* names hardware unavailable on this machine (e.g.
            ``"cuda"`` without a GPU).
        ValueError
            If required retrieval state is missing, malformed, or incompatible.
            Refit from the original data to replace older incomplete artifacts.

        Warnings
        --------
        Load only trusted artifacts. Reconstruction uses pickle-based objects;
        schema validation does not make an untrusted file safe to load.

        Examples
        --------
        >>> loaded = MLPLSS.load("my_lss_model.deeptab")
        >>> predictions = loaded.predict(X_test)
        >>> print(loaded.task_info_[\"family\"])
        'normal'
        """
        _warn_extension(path)
        map_location = resolve_inference_accelerator(device)[2]
        bundle = torch.load(path, weights_only=False, map_location=map_location)
        # Rebuild with the saved class's own loader, whichever class load() is
        # called on: an LSS artifact needs the LSS reconstruction and vice versa.
        return bundle.get("_class", cls)._load_from_bundle(bundle, device=device, path=path)

    @classmethod
    def _load_from_bundle(cls, bundle, device: str = "cpu", *, path: str | None = None):
        """Reconstruct distributional inference state from a loaded bundle."""
        accelerator, devices, _ = resolve_inference_accelerator(device)
        obj = bundle["_class"].__new__(bundle["_class"])
        restore_base_state(obj, bundle)
        obj.distributional_kwargs_ = deepcopy(bundle.get("distributional_kwargs", {}))
        if bundle["family"] in {"categorical", "dirichlet"}:
            obj.distributional_kwargs_.setdefault("num_classes", bundle["num_classes"])
        obj.family = get_distribution(bundle["family"], **obj.distributional_kwargs_)
        obj.family_name = bundle["family"]

        obj._data_module = TabularDataModule(
            preprocessor=bundle["preprocessor"],
            batch_size=bundle["batch_size"],
            shuffle=False,
            regression=bundle["regression"],
        )
        obj._data_module.num_feature_info = bundle["feature_info"]["num"]
        obj._data_module.cat_feature_info = bundle["feature_info"]["cat"]
        obj._data_module.embedding_feature_info = bundle["feature_info"]["emb"]
        obj._data_module.input_columns_ = bundle.get("input_columns")

        obj._task_model = TaskModel(
            model_class=bundle["model_class"],
            config=bundle["config"],
            feature_information=(
                bundle["feature_info"]["num"],
                bundle["feature_info"]["cat"],
                bundle["feature_info"]["emb"],
            ),
            num_classes=bundle["num_classes"],
            lss=bundle["lss"],
            family=obj.family,
            loss_fct=bundle.get("loss_fct"),
            optimizer_type=bundle["optimizer_type"],
            optimizer_args=bundle["optimizer_kwargs"],
            lr=bundle["lr"],
            lr_patience=bundle["lr_patience"],
            lr_factor=bundle["lr_factor"],
            weight_decay=bundle["weight_decay"],
            **(bundle.get("architecture_state") or {}),
        )
        obj._task_model.load_state_dict(bundle["task_model_state_dict"])
        restore_retrieval_state(obj._task_model, bundle)
        obj._task_model.eval()
        obj._estimator = obj._task_model.estimator

        obj._trainer = pl.Trainer(
            max_epochs=1,
            accelerator=accelerator,
            devices=devices,
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
        )
        restore_loaded_metadata(obj, bundle)
        obj._data_module.input_columns_ = obj.input_columns_

        return obj

    def optimize_hparams(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        time=100,
        max_epochs=200,
        prune_by_epoch=True,
        prune_epoch=5,
        fixed_params=None,
        custom_search_space=None,
        **optimize_kwargs,
    ):
        """Optimizes hyperparameters using Bayesian optimization with optional pruning.

        Parameters
        ----------
        X : array-like
            Training data.
        y : array-like
            Training labels.
        X_val, y_val : array-like, optional
            Validation data and labels.
        time : int
            The number of optimization trials to run.
        max_epochs : int
            Maximum number of epochs for training.
        prune_by_epoch : bool
            Whether to prune based on a specific epoch (True) or the best validation loss (False).
        prune_epoch : int
            The specific epoch to prune by when prune_by_epoch is True.
        **optimize_kwargs : dict
            Additional keyword arguments passed to the fit method.

        Returns
        -------
        best_hparams : list
            Best hyperparameters found during optimization.
        """

        return super().optimize_hparams(
            X,
            y,
            regression=False,
            X_val=X_val,
            y_val=y_val,
            time=time,
            max_epochs=max_epochs,
            prune_by_epoch=prune_by_epoch,
            prune_epoch=prune_epoch,
            fixed_params=fixed_params,
            custom_search_space=custom_search_space,
            **optimize_kwargs,
        )
