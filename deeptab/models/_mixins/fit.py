"""Model construction and training-loop logic for all DeepTab estimators."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from typing import TYPE_CHECKING, Any

import lightning as pl
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint, ModelSummary

from deeptab.configs import TrainerConfig
from deeptab.core.exceptions import DataError, invalid_data_error, unsupported_param_error
from deeptab.core.preprocessing import build_preprocessor
from deeptab.core.sklearn_compat import ensure_dataframe, set_input_feature_attributes, validate_input_features
from deeptab.training import pretrain_embeddings
from deeptab.training.optimizers import normalize_optimizer_kwargs
from deeptab.training.schedulers import get_scheduler

if TYPE_CHECKING:
    from deeptab.configs import PreprocessingConfig
    from deeptab.core.default_factories import DefaultDataModuleFactory, DefaultTaskModelFactory
    from deeptab.core.observability import ObservabilityConfig
    from deeptab.models._mixins.observability import _SupportsInfo


def _build_trainer_loggers(
    obs_config: ObservabilityConfig | None,
    run_dir_name: str | None = None,
) -> bool | list[Any]:
    """Return Lightning loggers derived from *obs_config*.

    Returns ``False`` (no logger) when no experiment trackers are configured
    so that Lightning never writes a spurious ``lightning_logs/`` directory.
    Returns a list of loggers when trackers are active.
    """
    if obs_config is None or not obs_config.experiment_trackers:
        return False  # suppress Lightning's default CSVLogger
    from deeptab.core.observability import build_lightning_loggers

    loggers = build_lightning_loggers(obs_config, run_dir_name=run_dir_name)
    return loggers if loggers else False


def _build_trainer_callbacks(builtin_callbacks: list[Callback], trainer_kwargs: dict[str, Any]) -> list[Callback]:
    """Merge DeepTab's built-in callbacks with the caller's ``callbacks=``.

    Caller-supplied callbacks are popped from *trainer_kwargs* so they do not
    collide with the built-in list as a duplicate ``pl.Trainer(callbacks=...)``
    keyword. A single ``Callback`` instance is accepted too, matching
    Lightning's own ``callbacks`` contract.

    A ``ModelSummary(max_depth=2)`` is added unless the caller disabled model
    summaries with Lightning's ``enable_model_summary=False`` or supplied a
    summary callback of their own. Lightning only skips its *default* summary
    for that flag, so an explicitly added one would otherwise always print.
    """
    user_callbacks = trainer_kwargs.pop("callbacks", None) or []
    if isinstance(user_callbacks, Callback):
        user_callbacks = [user_callbacks]
    callbacks = list(builtin_callbacks)
    enable_model_summary = trainer_kwargs.get("enable_model_summary")
    if (enable_model_summary is None or enable_model_summary) and not any(
        isinstance(callback, ModelSummary) for callback in user_callbacks
    ):
        callbacks.append(ModelSummary(max_depth=2))
    return [*callbacks, *user_callbacks]


class _FitMixin:
    # ---------------------------------------------------------------------------
    # Attributes provided by SklearnBase when this mixin is composed.
    # Declared here for static type-checkers only; never initialised in this class.
    # ---------------------------------------------------------------------------
    if TYPE_CHECKING:
        random_state: int | None
        trainer_config: TrainerConfig | None
        preprocessing_config: PreprocessingConfig | None
        config: Any
        input_columns_: list[str] | None
        _data_module_factory: DefaultDataModuleFactory
        _task_model_factory: DefaultTaskModelFactory
        _optimizer_type: str | None
        _optimizer_kwargs: dict | None
        _event_logger: _SupportsInfo | None

        def _emit_event(self, event: str, **kwargs: Any) -> None: ...

    """Model construction and training loop.

    Responsibilities
    ----------------
    * ``_build_model`` — creates and configures the ``IDataModule`` and
      ``ITaskModel`` collaborators using the injected factories.
    * ``fit`` — orchestrates data validation, model construction, Lightning
      Trainer setup, weight checkpointing, and best-weight restoration.
    * ``get_number_of_params`` — counts trainable / total parameters after a
      model has been built.
    * ``_pretrain`` — contrastive pre-training pass (optional, used for
      embedding warm-start).
    """

    # ------------------------------------------------------------------
    # Model construction
    # ------------------------------------------------------------------

    def _mark_unfitted(self) -> None:
        """Forget a previous ``fit()``: its fitted flag and its best checkpoint."""
        if getattr(self, "is_fitted_", False):
            self.is_fitted_ = False
        self._best_model_path = None

    def _revalidate_configs(self) -> None:
        """Validate the model and trainer configs again if their fields changed.

        Config constructors validate their fields, but ``set_params`` (e.g.
        ``trainer_config__max_epochs`` in a scikit-learn search) and attribute
        assignment change fields without that check. Configs that are not
        DeepTab configs are used as they are.

        Raises
        ------
        deeptab.core.exceptions.ConfigError
            If a changed field holds a value the config's constructor rejects.
        """
        for config in (self.config, self.trainer_config):
            revalidate = getattr(config, "_revalidate_if_changed", None)
            if callable(revalidate):
                revalidate()

    def _build_model(
        self,
        X,
        y,
        regression: bool,
        val_size: float = 0.2,
        X_val=None,
        y_val=None,
        embeddings=None,
        embeddings_val=None,
        num_classes: int | None = None,
        random_state: int | None = 101,
        batch_size: int = 128,
        shuffle: bool = True,
        stratify: bool = True,
        lr: float | None = None,
        lr_patience: int | None = None,
        lr_factor: float | None = None,
        weight_decay: float | None = None,
        train_metrics: dict[str, Callable] | None = None,
        val_metrics: dict[str, Callable] | None = None,
        dataloader_kwargs=None,
        loss_fct: Callable | None = None,
        sampler=None,
        monitor: str | None = None,
        mode: str | None = None,
    ):
        """Builds the model using the provided training data."""
        # Reject invalid config changes before the fitted model is discarded.
        self._revalidate_configs()
        # The rebuilt network has untrained weights, so a previous fit() no
        # longer describes this estimator until it is fitted again.
        self._mark_unfitted()
        if dataloader_kwargs is None:
            dataloader_kwargs = {}

        # When trainer_config is active, use its values for lr / weight_decay / scheduler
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

        # Collect scheduler/optimizer fields from TrainerConfig, or its own field
        # defaults when no TrainerConfig was supplied at all.
        _tc = self.trainer_config if self.trainer_config is not None else TrainerConfig()
        _scheduler_type = _tc.scheduler_type
        _scheduler_kwargs = _tc.scheduler_kwargs
        _scheduler_monitor = _tc.scheduler_monitor
        _scheduler_interval = _tc.scheduler_interval
        _scheduler_frequency = _tc.scheduler_frequency
        _no_wd_bn = _tc.no_weight_decay_for_bias_and_norm
        _optimizer_kwargs = _tc.optimizer_kwargs

        # Re-sync preprocessor from current preprocessing_config state so that
        # direct mutations (e.g. clf.preprocessing_config.n_bins = 8) are
        # honoured on the next fit(), consistent with set_params() behaviour.
        if self.preprocessing_config is not None:
            self._preprocessor_kwargs = self.preprocessing_config.to_preprocessor_kwargs()
            self._preprocessor = build_preprocessor(
                self.preprocessing_config,
                task="regression" if regression else "classification",
                random_state=random_state,
                observability_config=getattr(self, "_observability_config", None),
            )

        X = ensure_dataframe(X)
        set_input_feature_attributes(self, X)
        if hasattr(y, "values"):
            y = y.values
        if X_val is not None:
            X_val = ensure_dataframe(X_val, context="validation")
            if y_val is not None and hasattr(y_val, "values"):
                y_val = y_val.values

        self._data_module = self._data_module_factory.create(
            preprocessor=self._preprocessor,
            batch_size=batch_size,
            shuffle=shuffle,
            X_val=X_val,
            y_val=y_val,
            val_size=val_size,
            random_state=random_state,
            regression=regression,
            stratify=stratify,
            sampler=sampler,
            **dataloader_kwargs,
        )
        # Insert timer start for data module before preprocess_data call
        _t_data = time.monotonic()
        self._data_module.input_columns_ = self.input_columns_

        self._data_module.preprocess_data(
            X,
            y,
            X_val=X_val,
            y_val=y_val,
            embeddings_train=embeddings,
            embeddings_val=embeddings_val,
            val_size=val_size,
            random_state=random_state,
        )
        self._emit_data_created(val_size=val_size, started=_t_data)

        _t_model = time.monotonic()
        # After the first build, self._estimator holds the model *instance*
        # (assigned below). Resolve back to the class so repeated builds
        # (e.g. HPO trials or a refit) construct a fresh model correctly.
        _model_class = self._estimator if isinstance(self._estimator, type) else type(self._estimator)
        self._task_model = self._task_model_factory.create(
            model_class=_model_class,  # type: ignore
            config=self.config,
            feature_information=(
                self._data_module.num_feature_info,  # type: ignore[arg-type]
                self._data_module.cat_feature_info,  # type: ignore[arg-type]
                self._data_module.embedding_feature_info,  # type: ignore[arg-type]
            ),
            lr=lr if lr is not None else getattr(self.config, "lr", None),
            lr_patience=(lr_patience if lr_patience is not None else getattr(self.config, "lr_patience", None)),
            lr_factor=lr_factor if lr_factor is not None else getattr(self.config, "lr_factor", None),
            weight_decay=(weight_decay if weight_decay is not None else getattr(self.config, "weight_decay", None)),
            num_classes=num_classes,  # type: ignore[arg-type]
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            optimizer_type=(
                self.trainer_config.optimizer_type if self.trainer_config is not None else self._optimizer_type
            ),
            optimizer_args=_optimizer_kwargs if _optimizer_kwargs is not None else self._optimizer_kwargs,
            scheduler_type=_scheduler_type,
            scheduler_kwargs=_scheduler_kwargs,
            monitor=_scheduler_monitor
            if _scheduler_monitor is not None
            else (monitor if monitor is not None else _tc.monitor),
            mode=mode if mode is not None else _tc.mode,
            scheduler_interval=_scheduler_interval,
            scheduler_frequency=_scheduler_frequency,
            no_weight_decay_for_bias_and_norm=_no_wd_bn,
            loss_fct=loss_fct,
        )

        self._built = True
        self._is_pretrained = False
        self._estimator = self._task_model.estimator
        self._emit_model_created(started=_t_model)

        return self

    def _feature_group_counts(self) -> tuple[int | None, int | None]:
        """Return the numbers of numerical and categorical features of the data module."""
        dm = self._data_module
        n_num = len(dm.num_feature_info) if getattr(dm, "num_feature_info", None) is not None else None  # type: ignore[union-attr]
        n_cat = len(dm.cat_feature_info) if getattr(dm, "cat_feature_info", None) is not None else None  # type: ignore[union-attr]
        return n_num, n_cat

    def _emit_data_created(self, val_size: Any, started: float) -> None:
        """Emit the ``data.created`` lifecycle event for the freshly prepared data module."""
        dm = self._data_module
        n_num, n_cat = self._feature_group_counts()
        self._emit_event(
            "data.created",
            n_train=len(dm.y_train) if getattr(dm, "y_train", None) is not None else None,  # type: ignore[union-attr]
            n_val=len(dm.y_val) if getattr(dm, "y_val", None) is not None else None,  # type: ignore[union-attr]
            n_num_features=n_num,
            n_cat_features=n_cat,
            val_size=val_size,
            duration_min=round((time.monotonic() - started) / 60, 4),
        )

    def _emit_model_created(self, started: float) -> None:
        """Emit the ``model.created`` lifecycle event for the freshly built task model."""
        n_num, n_cat = self._feature_group_counts()
        self._emit_event(
            "model.created",
            backbone=type(self._estimator).__name__,
            n_params=sum(p.numel() for p in self._task_model.parameters() if p.requires_grad),  # type: ignore[union-attr]
            n_num_features=n_num,
            n_cat_features=n_cat,
            duration_min=round((time.monotonic() - started) / 60, 4),
        )

    def get_number_of_params(self, requires_grad=True):
        """Calculate the number of parameters in the model.

        Parameters
        ----------
        requires_grad : bool, optional
            If True, only count the parameters that require gradients (trainable parameters).
            If False, count all parameters. Default is True.

        Returns
        -------
        int
            The total number of parameters in the model.

        Raises
        ------
        ValueError
            If the model has not been built prior to calling this method.
        """
        if not self._built:
            raise ValueError("The model must be built before the number of parameters can be estimated")
        if requires_grad:
            return sum(p.numel() for p in self._task_model.parameters() if p.requires_grad)  # type: ignore
        return sum(p.numel() for p in self._task_model.parameters())  # type: ignore

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def _prepare_continuation(
        self,
        X,
        y,
        *,
        regression,
        X_val,
        y_val,
        embeddings,
        embeddings_val,
        val_size,
        random_state,
        batch_size,
        shuffle,
        stratify,
        dataloader_kwargs,
    ):
        """Prepare new compatible data using the existing fitted representation."""
        if not self._built or self._task_model is None or self._data_module is None:
            raise invalid_data_error("Continuation requires an already built model.", "fit with rebuild=True first.")
        try:
            X = validate_input_features(self, X)
            if X_val is not None:
                X_val = validate_input_features(self, X_val)
        except DataError as error:
            raise invalid_data_error(
                f"Incompatible continuation features: {error}", "use rebuild=True to change the feature schema."
            ) from error
        previous = self._data_module
        embedding_info = previous.embedding_feature_info or {}
        expected_embeddings = [info["dimension"] for info in embedding_info.values()]
        if X_val is None and embeddings_val is not None:
            raise invalid_data_error(
                "embeddings_val requires explicit validation data.", "supply X_val and y_val or omit embeddings_val."
            )
        for name, supplied, rows in [
            ("embeddings", embeddings, len(X)),
            ("embeddings_val", embeddings_val, len(X_val) if X_val is not None else None),
        ]:
            if rows is None:
                continue
            groups = supplied if isinstance(supplied, list) else [supplied] if supplied is not None else []
            if len(groups) != len(expected_embeddings):
                raise invalid_data_error(
                    f"{name} must retain all {len(expected_embeddings)} fitted embedding group(s).",
                    "supply compatible embeddings or use rebuild=True to change the representation.",
                )
            for group, width in zip(groups, expected_embeddings, strict=True):
                values = np.asarray(group)
                if values.shape != (rows, width) or not np.issubdtype(values.dtype, np.number):
                    raise invalid_data_error(
                        f"{name} requires numeric embedding groups with shape ({rows}, {width}).",
                        "supply row-aligned embeddings with the fitted widths, or use rebuild=True.",
                    )
                if not np.isfinite(values).all():
                    raise invalid_data_error(f"{name} must be finite.", "supply finite embedding values.")
        sampler = getattr(previous, "sampler", None)
        if sampler is not None and not isinstance(sampler, bool | str):
            raise unsupported_param_error("sample_weight", "continuation without rebuild=True")
        loader_options = dict(getattr(previous, "dataloader_kwargs", {}))
        loader_options.update(dataloader_kwargs or {})
        from deeptab.core.default_factories import DefaultDataModuleFactory

        factory = getattr(self, "_data_module_factory", None) or DefaultDataModuleFactory()
        # Continuation reuses the fitted representation, which lives on the
        # previous data module; self._preprocessor may already be an unfitted
        # replacement created by set_params() for the next full fit.
        fitted_preprocessor = getattr(previous, "preprocessor", None)
        prepared = factory.create(
            preprocessor=fitted_preprocessor if fitted_preprocessor is not None else self._preprocessor,
            batch_size=batch_size,
            shuffle=shuffle,
            regression=regression,
            X_val=X_val,
            y_val=y_val,
            val_size=val_size,
            random_state=random_state,
            stratify=stratify,
            sampler=sampler,
            vector_targets=getattr(self, "family_name", None) == "dirichlet"
            or getattr(previous, "vector_targets", False),
            **loader_options,
        )
        prepared.input_columns_ = self.input_columns_
        prepared.preprocess_data(
            X,
            y,
            X_val=X_val,
            y_val=y_val,
            embeddings_train=embeddings,
            embeddings_val=embeddings_val,
            val_size=val_size,
            random_state=random_state,
            fit_preprocessing=False,
        )
        prepared.setup("fit")
        for loader in (prepared.train_dataloader(), prepared.val_dataloader()):
            dataset = loader.dataset
            for tensors, metadata in [
                (dataset.num_features_list, previous.num_feature_info),
                (dataset.cat_features_list, previous.cat_feature_info),
                (dataset.embeddings_list, previous.embedding_feature_info),
            ]:
                widths = [info["dimension"] for info in (metadata or {}).values()]
                actual = [tensor.shape[1] for tensor in (tensors or [])]
                if actual != widths:
                    raise invalid_data_error(
                        f"Transformed continuation widths {actual} do not match the built model's widths {widths}.",
                        "use rebuild=True to change the fitted representation.",
                    )
        return prepared

    def _validate_monitoring(
        self, *, monitor, mode, train_metrics, val_metrics, continuation, validation_enabled, trainer_kwargs
    ):
        """Validate declared monitoring names, directions, and scheduler cadence."""
        tc = self.trainer_config if self.trainer_config is not None else TrainerConfig()
        monitor = tc.monitor if monitor is None else monitor
        mode = tc.mode if mode is None else mode
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max'; received {mode!r}.")
        if continuation:
            train_metrics = getattr(self._task_model, "train_metrics", {})
            val_metrics = getattr(self._task_model, "val_metrics", {})
        available = set()
        if trainer_kwargs.get("limit_train_batches", 1) != 0:
            available.update({"train_loss", "train_loss_epoch", "train_loss_step"})
            available.update(f"train_{name}" for name in (train_metrics or {}))
        if validation_enabled and trainer_kwargs.get("limit_val_batches", 1) != 0:
            available.add("val_loss")
            available.update(f"val_{name}" for name in (val_metrics or {}))
        if monitor not in available:
            raise ValueError(f"monitor {monitor!r} is not available; logged metrics are {sorted(available)}.")
        if tc.scheduler_type is None or tc.scheduler_type.lower() == "none":
            return
        if not issubclass(get_scheduler(tc.scheduler_type), torch.optim.lr_scheduler.ReduceLROnPlateau):
            return
        scheduler_monitor = tc.scheduler_monitor if tc.scheduler_monitor is not None else monitor
        scheduler_mode = (tc.scheduler_kwargs or {}).get("mode", mode)
        if scheduler_monitor not in available:
            raise ValueError(
                f"scheduler_monitor {scheduler_monitor!r} is not available; logged metrics are {sorted(available)}."
            )
        if scheduler_mode not in {"min", "max"}:
            raise ValueError(f"scheduler mode must be 'min' or 'max'; received {scheduler_mode!r}.")
        if tc.scheduler_interval == "step" and scheduler_monitor not in {"train_loss", "train_loss_step"}:
            raise ValueError(
                "A step plateau scheduler requires train_loss or train_loss_step; validation and other epoch metrics are unavailable at training steps."
            )
        if scheduler_monitor.startswith("val_"):
            validation_frequency = trainer_kwargs.get("check_val_every_n_epoch", 1)
            if (
                not isinstance(validation_frequency, int)
                or isinstance(validation_frequency, bool)
                or validation_frequency < 1
            ):
                raise ValueError("A validation plateau monitor requires a positive integer check_val_every_n_epoch.")
            if tc.scheduler_frequency % validation_frequency != 0:
                raise ValueError(
                    "A validation plateau monitor requires scheduler_frequency to be a multiple of check_val_every_n_epoch."
                )

    def _configure_continuation(self, *, lr, lr_patience, lr_factor, weight_decay, monitor=None, mode=None):
        """Apply settings for a new optimizer without replacing model weights."""
        tc = self.trainer_config if self.trainer_config is not None else TrainerConfig()
        values = {
            "lr": tc.lr if lr is None else lr,
            "lr_patience": tc.lr_patience if lr_patience is None else lr_patience,
            "lr_factor": tc.lr_factor if lr_factor is None else lr_factor,
            "weight_decay": tc.weight_decay if weight_decay is None else weight_decay,
            "optimizer_type": tc.optimizer_type,
            "optimizer_params": normalize_optimizer_kwargs(tc.optimizer_kwargs),
            "scheduler_type": tc.scheduler_type,
            "scheduler_kwargs": tc.scheduler_kwargs,
            "monitor": tc.scheduler_monitor
            if tc.scheduler_monitor is not None
            else (monitor if monitor is not None else tc.monitor),
            "mode": mode if mode is not None else tc.mode,
            "scheduler_interval": tc.scheduler_interval,
            "scheduler_frequency": tc.scheduler_frequency,
            "no_weight_decay_for_bias_and_norm": tc.no_weight_decay_for_bias_and_norm,
        }
        hyperparameters = getattr(self._task_model, "hparams", None)
        for name, value in values.items():
            setattr(self._task_model, name, value)
            if hyperparameters is not None:
                hyperparameters["optimizer_args" if name == "optimizer_params" else name] = value

    def _validate_continuation_options(self, *, train_metrics, val_metrics, loss_fct=None, sampler=None):
        """Reject training-object replacements that require a rebuilt task."""
        for name, value in {
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "loss_fct": loss_fct,
            "sampler": sampler,
        }.items():
            if value is not None:
                raise unsupported_param_error(name, "continuation without rebuild=True")

    def fit(
        self,
        X,
        y,
        regression: bool,
        val_size: float | None = None,
        X_val=None,
        y_val=None,
        embeddings=None,
        embeddings_val=None,
        num_classes: int | None = None,
        max_epochs: int | None = None,
        random_state: int | None = None,
        batch_size: int | None = None,
        shuffle: bool | None = None,
        stratify: bool | None = None,
        patience: int | None = None,
        monitor: str | None = None,
        mode: str | None = None,
        lr: float | None = None,
        lr_patience: int | None = None,
        lr_factor: float | None = None,
        weight_decay: float | None = None,
        checkpoint_path: str | None = None,
        dataloader_kwargs=None,
        train_metrics: dict[str, Callable] | None = None,
        val_metrics: dict[str, Callable] | None = None,
        rebuild: bool | None = None,
        loss_fct: Callable | None = None,
        sampler=None,
        **trainer_kwargs,
    ):
        """Trains the model using the provided training data.

        Parameters
        ----------
        X : DataFrame or array-like, shape (n_samples, n_features)
            The training input samples.
        y : array-like, shape (n_samples,) or (n_samples, n_targets)
            The target values.
        regression : bool
            Whether this is a regression task.
        val_size : float or None, default=None
            Proportion of the dataset for the validation split when ``X_val``
            is ``None``. Uses the active ``TrainerConfig`` value when omitted.
        X_val : DataFrame or array-like, optional
            Explicit validation features.
        y_val : array-like, optional
            Explicit validation targets.
        embeddings : array-like, optional
            Pre-computed embeddings for training samples.
        embeddings_val : array-like, optional
            Pre-computed embeddings for validation samples.
        num_classes : int or None, optional
            Number of target classes (classification only).
        max_epochs : int or None, default=None
            Maximum number of training epochs. Falls back to the active
            ``TrainerConfig``'s value, or 100 when no ``TrainerConfig`` is set.
        random_state : int or None, default=None
            RNG seed for reproducibility. An explicit value here always wins
            over the ``random_state`` fixed at construction time. When both
            are ``None``, ``fit()`` performs no reseeding, so any external
            :func:`~deeptab.core.reproducibility.set_seed` or
            :func:`~deeptab.core.reproducibility.seed_context` call already in
            effect is left untouched.
        batch_size : int or None, default=None
            Mini-batch size. Falls back to the active ``TrainerConfig``'s value,
            or 128 when no ``TrainerConfig`` is set.
        shuffle : bool or None, default=None
            Whether to shuffle training data each epoch. Falls back to the
            active ``TrainerConfig``'s value, or ``True`` when no
            ``TrainerConfig`` is set.
        stratify : bool or None, default=None
            Whether to stratify the validation split on ``y`` for classification
            tasks so the split keeps the same class proportions. Ignored for
            regression. Falls back to the active ``TrainerConfig``'s value, or
            ``True`` when no ``TrainerConfig`` is set.
        patience : int or None, default=None
            Early-stopping patience (epochs without validation improvement).
            Falls back to the active ``TrainerConfig``'s value, or 15 when no
            ``TrainerConfig`` is set.
        monitor : str or None, default=None
            Metric for early stopping and best checkpoint selection. Falls back to the active
            ``TrainerConfig``'s value, or ``"val_loss"`` when no
            ``TrainerConfig`` is set. Plateau schedulers inherit this value unless
            ``scheduler_monitor`` is explicitly configured. Unknown or unavailable
            names raise ``ValueError`` before replacing fitted state.
        mode : str or None, default=None
            Whether the monitored metric should be minimised (``"min"``) or
            maximised (``"max"``). Falls back to the active ``TrainerConfig``'s
            value, or ``"min"`` when no ``TrainerConfig`` is set.
            Plateau schedulers inherit it unless ``scheduler_kwargs["mode"]``
            is explicit. Overrides apply to this call only, including continuation.
        lr : float or None, optional
            Learning rate override.
        lr_patience : int or None, default=None
            LR scheduler patience override. ``None`` uses the active
            ``TrainerConfig`` value.
        lr_factor : float or None, default=None
            LR scheduler reduction factor override. ``None`` uses the active
            ``TrainerConfig`` value.
        weight_decay : float or None, optional
            Weight-decay (L2 penalty) override.
        checkpoint_path : str or None, default=None
            Directory for Lightning checkpoints. When given, it is used as-is
            (each run must use a distinct path to avoid collisions between
            concurrent fits). Falls back to the active ``TrainerConfig``'s
            value, or ``"model_checkpoints"`` when no ``TrainerConfig`` is
            set; in that case each fit writes to its own uniquely named
            sub-directory so parallel/repeated fits never collide.
        dataloader_kwargs : dict or None, default=None
            Extra kwargs forwarded to the PyTorch DataLoader. ``None`` adds none.
        train_metrics : dict or None, optional
            Metrics to log during training. Accepts ``torchmetrics.Metric`` instances
            (kept on-device, called as ``metric(preds, target)``) or ``DeepTabMetric``
            instances (NumPy-based, called as ``metric(y_true, y_pred)``).
        val_metrics : dict or None, optional
            Metrics to log during validation. Same accepted types as ``train_metrics``.
        rebuild : bool or None, default=None
            Whether to rebuild the model when already built. ``None`` (the
            default) rebuilds unless the current model was warm-started via
            :meth:`pretrain`, in which case it continues training the
            pretrained model instead of discarding it. Pass ``True``/``False``
            explicitly to override that behavior either way.
        loss_fct : Callable or None, optional
            Custom loss function override.
        sampler : {"balanced", True}, array-like, or None, optional
            Weighted-sampling specification.
        **trainer_kwargs
            Additional keyword arguments forwarded to ``pl.Trainer``.

        Returns
        -------
        self

        Notes
        -----
        Continuation keeps the fitted representation and neural task, but
        replaces data and loaders and creates fresh optimizer and scheduler
        state. Loss and metric replacements require rebuilding the task.

        Input-validation errors preserve the previous fitted estimator. Targets
        must be finite and validation inputs must be supplied together with
        matching feature and target widths. Failures after rebuilding or training
        starts invalidate prediction until a successful fit.

        Raises
        ------
        deeptab.core.exceptions.UnsupportedParamError
            If the unsupported ``sample_weight`` keyword is supplied. Rejection
            occurs before input validation or changes to estimator state.
        deeptab.core.exceptions.ConfigError
            If a field of the model or trainer config was changed after
            construction, through ``set_params`` or attribute assignment, to a
            value its constructor rejects. Rejection occurs before changes to
            estimator state.
        """
        if "sample_weight" in trainer_kwargs:
            raise unsupported_param_error("sample_weight", "weighted-loss fitting")
        self._revalidate_configs()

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
        if stratify is None:
            stratify = tc.stratify
        if patience is None:
            patience = tc.patience
        if monitor is None:
            monitor = tc.monitor
        if mode is None:
            mode = tc.mode
        effective_rebuild = rebuild if rebuild is not None else not self._is_pretrained
        self._validate_monitoring(
            monitor=monitor,
            mode=mode,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            continuation=not effective_rebuild,
            validation_enabled=X_val is not None or val_size > 0,
            trainer_kwargs=trainer_kwargs,
        )
        # An explicit checkpoint_path (fit() argument) must always be honored,
        # even when observability would otherwise pick a run directory.
        _checkpoint_path_explicit = checkpoint_path is not None
        if checkpoint_path is None:
            checkpoint_path = tc.checkpoint_path

        # Validate inputs before any preprocessing or model construction
        from deeptab.models.base import _validate_fit_inputs

        _validate_fit_inputs(X, y, regression=regression, X_val=X_val, y_val=y_val)
        y = np.asarray(y)
        if y_val is not None:
            y_val = np.asarray(y_val)

        if random_state is None:
            random_state = self.random_state
        prepared = None
        if not effective_rebuild:
            self._validate_continuation_options(
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                loss_fct=loss_fct,
                sampler=sampler,
            )
            prepared = self._prepare_continuation(
                X,
                y,
                regression=regression,
                X_val=X_val,
                y_val=y_val,
                embeddings=embeddings,
                embeddings_val=embeddings_val,
                val_size=val_size,
                random_state=random_state,
                batch_size=batch_size,
                shuffle=shuffle,
                stratify=stratify,
                dataloader_kwargs=dataloader_kwargs,
            )

        # From here on, fit() mutates estimator state (schema attributes,
        # _data_module, _task_model, etc.) before training can even start.
        # Mark the estimator as unfitted up front so a failure anywhere below
        # (build, training, checkpoint loading) leaves is_fitted_ honestly
        # False instead of a stale True from a previous successful fit() that
        # now points at corrupted internal state.
        self.is_fitted_ = False

        # An explicit fit() argument always wins over the random_state fixed at
        # construction time; only fall back to the latter when the caller left
        # the fit() argument unset.
        if random_state is None:
            random_state = self.random_state

        # Seed all RNGs so that weight init, dropout masks, and DataLoader
        # shuffling are all deterministic when a random_state is provided.
        # Leaving both the constructor and fit() random_state unset skips this
        # entirely, so it never clobbers an external set_seed()/seed_context().
        if random_state is not None:
            from deeptab.core.reproducibility import set_seed

            set_seed(random_state)

        _run_dir_name = self._start_fit_run(X)

        if rebuild is None:
            rebuild = not self._is_pretrained
        elif rebuild and self._is_pretrained:
            import warnings

            warnings.warn(
                "rebuild=True discards the embeddings warm-started by pretrain(); "
                "the model will be rebuilt from scratch. Pass rebuild=False (or omit "
                "rebuild) to continue training from the pretrained weights.",
                UserWarning,
                stacklevel=2,
            )

        # This fit() call consumes the pretrained state: it either continues
        # from it (below) or discards it via a rebuild, so later fit() calls
        # go back to the ordinary rebuild-by-default behavior.
        self._is_pretrained = False

        if rebuild:
            self._build_model(
                X=X,
                y=y,
                regression=regression,
                val_size=val_size,
                X_val=X_val,
                y_val=y_val,
                embeddings=embeddings,
                embeddings_val=embeddings_val,
                num_classes=num_classes,
                random_state=random_state,  # type: ignore[arg-type]
                batch_size=batch_size,
                shuffle=shuffle,
                stratify=stratify,
                lr=lr,
                lr_patience=lr_patience,
                lr_factor=lr_factor,
                weight_decay=weight_decay,
                dataloader_kwargs=dataloader_kwargs,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                loss_fct=loss_fct,
                sampler=sampler,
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

        # n_params computed in _build_model and emitted via model.created;
        # recalculate here for _log_run_metadata_to_mlflow and fit.completed.
        _n_params = sum(p.numel() for p in self._task_model.parameters() if p.requires_grad)  # type: ignore[union-attr]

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

        # Merge any caller-supplied `callbacks=` (e.g. a custom LR logger, an
        # Optuna pruning callback) with the built-in ones.
        self._trainer = pl.Trainer(
            max_epochs=max_epochs,
            callbacks=_build_trainer_callbacks([early_stop_callback, checkpoint_callback], trainer_kwargs),
            # Let an explicit `logger=` in trainer_kwargs override our default.
            logger=trainer_kwargs.pop(
                "logger",
                _build_trainer_loggers(getattr(self, "_observability_config", None), _run_dir_name),
            ),
            **trainer_kwargs,
        )
        self._task_model.train()  # type: ignore[union-attr]
        self._task_model.estimator.train()  # type: ignore[union-attr]

        # Warm up any data-aware initialization (e.g. NODE/ENODE's threshold
        # init) on a genuine training batch before Lightning's sanity check
        # runs. The sanity check evaluates in eval mode before any training
        # step, and data-aware init only fires in train mode (so it never
        # sees held-out validation data); without this warm-up, the sanity
        # check's forward pass would see uninitialized (NaN) parameters.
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
            # The checkpoint filename is fixed ("best_model"), so the epoch has
            # to come from the checkpoint payload itself rather than its name.
            _best_epoch = checkpoint.get("epoch")

        self._finish_fit_run(X, checkpoint_callback, best_epoch=_best_epoch, train_started=_t_train)
        return self

    def _start_fit_run(self, X: Any) -> str | None:
        """Start the run of one ``fit()`` call and emit ``fit.started``.

        Assigns a fresh run id and, when an ``ObservabilityConfig`` is attached,
        creates the per-run directory, writes ``config.yaml`` into it and
        (re-)builds the structured event logger so ``lifecycle.jsonl`` lands in
        that directory.

        Returns
        -------
        str or None
            The run-directory name used to group tracker output, or ``None``
            when no ``ObservabilityConfig`` is attached.
        """
        # Generate a short unique run id for this fit() call so that
        # concurrent/repeated runs are distinguishable in the event log.
        self._run_id = uuid.uuid4().hex[:8]
        self._fit_start_ms = time.monotonic()

        # Create a run directory whenever an ObservabilityConfig is present
        # so that ModelCheckpoint always writes into <run_dir>/checkpoints/
        # instead of the fallback global 'model_checkpoints/' directory.
        _obs_config = getattr(self, "_observability_config", None)
        _run_dir_name: str | None = None
        self._run_dir = None
        if _obs_config is not None:
            from deeptab.core.observability import create_run_dir, write_run_config

            self._run_dir, _run_dir_name = create_run_dir(_obs_config, self._run_id)
            # Write config.yaml to the run directory.
            try:
                write_run_config(self._run_dir, self.get_params())  # type: ignore[attr-defined]
            except Exception:  # noqa: S110
                pass
            # (Re-)build the per-run structured logger so lifecycle.jsonl
            # lands inside this run's directory.
            if _obs_config.structured_logging:
                from deeptab.core.observability import build_structlog_logger

                self._event_logger = build_structlog_logger(_obs_config, run_dir=self._run_dir)

        self._emit_event(
            "fit.started",
            model_class=type(self).__name__,
            n_samples=len(X),
            n_features=(
                X.shape[1] if hasattr(X, "shape") else (len(X.columns) if hasattr(X, "columns") else len(X[0]))
            ),
            random_state=getattr(self, "random_state", None),
        )
        return _run_dir_name

    def _checkpoint_dir(self, checkpoint_path: str, explicit: bool) -> str:
        """Return the directory ``ModelCheckpoint`` writes this run's best model to.

        An explicit checkpoint_path always wins and is used as-is. Otherwise,
        prefer the observability run directory when one exists; failing that,
        isolate each run under its own unique sub-directory of the default
        checkpoint_path (rather than writing directly into it) so that
        parametrized/back-to-back fits across different estimator classes
        never collide on the same "best_model" filename.
        """
        if explicit:
            return checkpoint_path
        if self._run_dir:
            return os.path.join(self._run_dir, "checkpoints")
        from deeptab.core.observability import timestamped_run_label

        return os.path.join(checkpoint_path, timestamped_run_label(self._run_id))

    def _emit_train_started(self, *, max_epochs: Any, batch_size: Any, lr: Any, patience: Any, val_size: Any) -> None:
        """Emit the ``train.started`` lifecycle event right before ``Trainer.fit``."""
        self._emit_event(
            "train.started",
            max_epochs=max_epochs,
            batch_size=batch_size,
            lr=lr,
            optimizer=getattr(self.trainer_config, "optimizer_type", None) if self.trainer_config is not None else None,
            patience=patience,
            val_size=val_size,
        )

    def _finish_fit_run(
        self, X: Any, checkpoint_callback: ModelCheckpoint, best_epoch: int | None, train_started: float
    ) -> None:
        """Complete a successful fit: lifecycle events, ``summary.json`` and MLflow metadata.

        Marks the estimator as fitted. Called once the best checkpoint has been
        restored into the task model.
        """
        _best_val_loss = (
            checkpoint_callback.best_model_score.item() if checkpoint_callback.best_model_score is not None else None
        )
        _n_params = sum(p.numel() for p in self._task_model.parameters() if p.requires_grad)  # type: ignore[union-attr]
        self._emit_event(
            "train.completed",
            best_epoch=best_epoch,
            best_val_loss=_best_val_loss,
            n_epochs_run=getattr(self._trainer, "current_epoch", None),
            duration_min=round((time.monotonic() - train_started) / 60, 4),
        )

        _total_duration_min = round((time.monotonic() - self._fit_start_ms) / 60, 4)

        # Write per-run summary.json BEFORE MLflow artifact logging so it
        # can be uploaded alongside config.yaml and lifecycle.jsonl.
        if self._run_dir is not None:
            from deeptab.core.observability import write_run_summary

            write_run_summary(
                self._run_dir,
                {
                    "run_id": self._run_id,
                    "model_class": type(self).__name__,
                    "n_params": _n_params,
                    "n_samples": len(X) if hasattr(X, "__len__") else None,
                    "best_val_loss": _best_val_loss,
                    "best_epoch": best_epoch,
                    "n_epochs_run": getattr(self._trainer, "current_epoch", None),
                    "duration_min": _total_duration_min,
                },
            )

        self.is_fitted_ = True
        self._log_run_metadata_to_mlflow(
            n_samples=len(X) if hasattr(X, "__len__") else None,
            n_features=getattr(self, "n_features_in_", None),
            n_train=getattr(getattr(self, "_data_module", None), "y_train", None),
            n_val=getattr(getattr(self, "_data_module", None), "y_val", None),
            n_params=_n_params,
            best_val_loss=_best_val_loss,
            best_epoch=best_epoch,
        )
        self._emit_event(
            "fit.completed",
            status="success",
            model_class=type(self).__name__,
            n_params=_n_params,
            best_val_loss=_best_val_loss,
            duration_min=_total_duration_min,
        )

    def _log_run_metadata_to_mlflow(
        self,
        n_samples: int | None,
        n_features: int | None,
        n_train: Any,
        n_val: Any,
        n_params: int,
        best_val_loss: float | None,
        best_epoch: int | None,
    ) -> None:
        """Log hyperparameters, dataset stats, tags, and run summary to MLflow.

        Called once at the end of ``fit()``.  Does nothing when MLflow is not
        in the active experiment trackers.
        """
        obs = getattr(self, "_observability_config", None)
        if obs is None or "mlflow" not in obs.experiment_trackers:
            return

        try:
            from lightning.pytorch.loggers import MLFlowLogger
        except ImportError:
            return

        # Find the MLFlowLogger that was active during this training run.
        mlflow_logger: Any = next(
            (lg for lg in (getattr(self._trainer, "loggers", None) or []) if isinstance(lg, MLFlowLogger)),
            None,
        )
        if mlflow_logger is None or mlflow_logger.run_id is None:
            return

        run_id: str = mlflow_logger.run_id
        client = mlflow_logger.experiment  # MlflowClient

        # ------------------------------------------------------------------
        # 1. Hyperparameters — model config + trainer config (flat, prefixed)
        # ------------------------------------------------------------------
        params: dict[str, str] = {}

        if is_dataclass(self.config):
            for f in dataclass_fields(self.config):
                v = getattr(self.config, f.name)
                if v is not None:
                    params[f"model/{f.name}"] = str(v)

        tc = getattr(self, "trainer_config", None)
        if tc is not None and is_dataclass(tc):
            for f in dataclass_fields(tc):
                v = getattr(tc, f.name)
                if v is not None:
                    params[f"trainer/{f.name}"] = str(v)

        # ------------------------------------------------------------------
        # 2. Dataset stats
        # ------------------------------------------------------------------
        dm = getattr(self, "_data_module", None)
        _n_train = len(n_train) if n_train is not None else None
        _n_val = len(n_val) if n_val is not None else None
        for k, v in {
            "data/n_samples": n_samples,
            "data/n_features": n_features,
            "data/n_train": _n_train,
            "data/n_val": _n_val,
            "data/n_num_features": len(dm.num_feature_info)
            if dm is not None and getattr(dm, "num_feature_info", None) is not None
            else None,  # type: ignore[union-attr]
            "data/n_cat_features": len(dm.cat_feature_info)
            if dm is not None and getattr(dm, "cat_feature_info", None) is not None
            else None,  # type: ignore[union-attr]
        }.items():
            if v is not None:
                params[k] = str(v)

        # ------------------------------------------------------------------
        # 3. Training summary
        # ------------------------------------------------------------------
        for k, v in {
            "train/n_params": n_params,
            "train/best_epoch": best_epoch,
            "train/best_val_loss": f"{best_val_loss:.6f}" if best_val_loss is not None else None,
        }.items():
            if v is not None:
                params[k] = str(v)

        # Log params in batches of 100 (MLflow API limit per call).
        import mlflow.entities  # type: ignore[import-untyped]

        items = list(params.items())
        for i in range(0, len(items), 100):
            batch = [mlflow.entities.Param(k, v) for k, v in items[i : i + 100]]
            client.log_batch(run_id, params=batch)

        # ------------------------------------------------------------------
        # 4. Tags — model class, deeptab version, task type
        # ------------------------------------------------------------------
        try:
            from deeptab._version import __version__ as _dtv
        except ImportError:
            _dtv = "unknown"

        for tag_key, tag_val in {
            "deeptab.model_class": type(self).__name__,
            "deeptab.version": _dtv,
            "deeptab.random_state": str(getattr(self, "random_state", None)),
        }.items():
            client.set_tag(run_id, tag_key, tag_val)

        # ------------------------------------------------------------------
        # 5. Run artifacts — config.yaml, lifecycle.jsonl, summary.json,
        #    and checkpoints from the per-run directory (when present).
        # ------------------------------------------------------------------
        import os

        _run_dir = getattr(self, "_run_dir", None)
        if _run_dir is not None:
            for fname in ("config.yaml", "config.json", "lifecycle.jsonl", "summary.json"):
                fpath = os.path.join(_run_dir, fname)
                if os.path.exists(fpath):
                    try:
                        client.log_artifact(run_id, fpath)
                    except Exception:  # noqa: S110
                        pass
            ckpt_dir = os.path.join(_run_dir, "checkpoints")
            if obs.mlflow_log_model and os.path.isdir(ckpt_dir):
                for ckpt in os.listdir(ckpt_dir):
                    try:
                        client.log_artifact(run_id, os.path.join(ckpt_dir, ckpt), artifact_path="checkpoints")
                    except Exception:  # noqa: S110
                        pass

    # ------------------------------------------------------------------
    # Pre-training
    # ------------------------------------------------------------------

    def _pretrain(
        self,
        base_model,
        train_dataloader,
        pretrain_epochs=5,
        k_neighbors=5,
        temperature=0.1,
        save_path="pretrained_embeddings.pth",
        regression=True,
        lr=1e-3,
        use_positive=True,
        use_negative=True,
        pool_sequence=True,
    ):
        """Run a contrastive pre-training pass to warm-start embeddings.

        Delegates to :func:`~deeptab.training.pretrain_embeddings`. Call
        this before :meth:`fit` when you want to initialise the backbone
        with representation learning before fine-tuning on the target task.

        Parameters
        ----------
        base_model :
            The backbone model to pre-train.
        train_dataloader : DataLoader
            DataLoader that yields batches of tabular features.
        pretrain_epochs : int, default=5
            Number of contrastive pre-training epochs.
        k_neighbors : int, default=5
            Number of nearest neighbours used to construct positive pairs.
        temperature : float, default=0.1
            Softmax temperature for the contrastive loss.
        save_path : str, default="pretrained_embeddings.pth"
            Path to save the pre-trained weights.
        regression : bool, default=True
            Whether the downstream task is regression.
        lr : float, default=1e-3
            Learning rate for the pre-training optimiser.
        use_positive : bool, default=True
            Whether to include positive-pair terms in the loss.
        use_negative : bool, default=True
            Whether to include negative-pair terms in the loss.
        pool_sequence : bool, default=True
            Whether to pool sequence-dimension embeddings before computing
            the contrastive loss.
        """
        pretrain_embeddings(
            base_model=base_model,
            train_dataloader=train_dataloader,
            pretrain_epochs=pretrain_epochs,
            k_neighbors=k_neighbors,
            temperature=temperature,
            save_path=save_path,
            regression=regression,
            lr=lr,
            use_positive=use_positive,
            use_negative=use_negative,
            pool_sequence=pool_sequence,
        )
