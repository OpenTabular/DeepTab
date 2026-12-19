from __future__ import annotations

import warnings
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import lightning as pl
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.base import clone as sklearn_clone
from sklearn.utils.multiclass import check_classification_targets

from deeptab.configs.core import BaseModelConfig, PreprocessingConfig, TrainerConfig
from deeptab.core.default_factories import DefaultDataModuleFactory, DefaultTaskModelFactory
from deeptab.core.exceptions import (
    ConfigWarning,
    DataError,
    column_count_error,
    column_name_error,
    invalid_data_error,
    multi_output_regression_error,
    target_nan_error,
    target_range_error,
    warn_config,
    warn_data,
    xy_length_mismatch_error,
)
from deeptab.core.inspection import InspectionMixin
from deeptab.core.interfaces import IDataModule, IDataModuleFactory, ITaskModel, ITaskModelFactory
from deeptab.core.preprocessing import build_preprocessor
from deeptab.models._mixins import (
    _FitMixin,
    _HyperparameterMixin,
    _ObservabilityMixin,
    _PredictMixin,
    _SerializationMixin,
)

if TYPE_CHECKING:
    from deeptab.core.observability import ObservabilityConfig


def _warn_on_misplaced_configs(model_config, preprocessing_config, trainer_config) -> None:
    """Warn when a config object is passed to the wrong constructor slot.

    The constructor duck-types each config, so a misplaced config (for example a
    ``TrainerConfig`` handed to ``model_config``) would otherwise be accepted
    silently and only fail later, inside ``fit()``, with an ``AttributeError``
    about a missing field. This emits an advisory ``ConfigWarning``
    when a recognisably wrong config type is detected, without raising, so that
    legitimate duck-typed test doubles keep working.
    """
    slots = (
        ("model_config", model_config, BaseModelConfig),
        ("preprocessing_config", preprocessing_config, PreprocessingConfig),
        ("trainer_config", trainer_config, TrainerConfig),
    )
    known_config_types = (BaseModelConfig, PreprocessingConfig, TrainerConfig)
    for slot_name, value, expected_cls in slots:
        if value is None:
            continue
        # Only warn when the value is clearly *another* known config type;
        # unknown duck-typed objects (mocks, test doubles) are left alone.
        if isinstance(value, known_config_types) and not isinstance(value, expected_cls):
            warn_config(
                f"{type(value).__name__} was passed as '{slot_name}', but '{slot_name}' "
                f"expects a {expected_cls.__name__}. Configs are not reordered for you, "
                f"so fit() cannot use this one in '{slot_name}'. Pass it as its matching "
                f"argument instead.",
                stacklevel=4,
            )


def _validate_target_array(y, *, name: str, regression: bool, family: str | None):
    """Validate targets without flattening their task-specific dimensions."""
    if y is None:
        raise invalid_data_error(
            f"This estimator requires {name} to be passed, but the target {name} is None.",
            f"supply {name} for this fit call.",
        )
    targets = np.asarray(y)
    if targets.ndim not in (1, 2):
        raise invalid_data_error(f"{name} must be a one- or two-dimensional target array.", "supply aligned targets.")
    classification = not regression or family == "categorical"
    if (classification or family is None) and targets.ndim == 2 and targets.shape[1] != 1:
        if regression and not classification:
            raise multi_output_regression_error(targets.shape)
        raise invalid_data_error(f"{name} must contain a single classification target column.", "supply class labels.")
    if classification:
        numeric = targets if np.issubdtype(targets.dtype, np.number) else None
    else:
        try:
            numeric = np.asarray(targets, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise invalid_data_error(
                f"Unknown label type: {name} requires numeric regression targets.", "supply finite numeric targets."
            ) from error
    if numeric is not None:
        if np.isnan(numeric).any():
            raise target_nan_error(name)
        if not np.isfinite(numeric).all():
            raise invalid_data_error(f"Input {name} contains infinity values.", "supply finite target values.")
    if classification:
        try:
            check_classification_targets(targets)
        except ValueError as error:
            raise invalid_data_error(str(error), "supply discrete classification labels.") from error
    if family is not None and numeric is not None:
        family_lower = family.lower()
        # Count families evaluate a Poisson/negative-binomial log-probability,
        # whose support is the non-negative integers.
        if family_lower in {"poisson", "negativebinom", "zip"} and (
            (numeric < 0).any() or (numeric != np.floor(numeric)).any()
        ):
            raise target_range_error(family, "non-negative integer")
        if family_lower == "tweedie" and (numeric < 0).any():
            raise target_range_error(family, "non-negative")
        if family_lower in {"gamma", "inversegamma", "lognormal"} and (numeric <= 0).any():
            raise target_range_error(family, "strictly positive")
        if family_lower == "beta" and ((numeric <= 0) | (numeric >= 1)).any():
            raise target_range_error(family, "unit-interval (0 < y < 1)")
    return targets


def _validate_fit_inputs(X, y, regression: bool, family: str | None = None, X_val=None, y_val=None) -> None:
    """Validate training and paired validation inputs before estimator mutation.

    Targets must be finite and valid for the task. Explicit validation features
    must match training width and, when the training frame carries string column
    names, the same ordered columns. Unnamed validation input (an array or a
    frame with positional labels) is rejected for a named training frame here,
    before any fitted state is replaced, rather than failing inside the fitted
    preprocessor once the model has been rebuilt.
    """
    from deeptab.core.sklearn_compat import ensure_dataframe

    targets = _validate_target_array(y, name="y", regression=regression, family=family)
    features = ensure_dataframe(X)
    if len(features) != len(targets):
        raise xy_length_mismatch_error(len(features), len(targets))
    if (X_val is None) != (y_val is None):
        raise invalid_data_error(
            "X_val and y_val must be supplied together.", "supply both validation inputs or neither."
        )
    if X_val is not None:
        validation_targets = _validate_target_array(y_val, name="y_val", regression=regression, family=family)
        validation_features = ensure_dataframe(X_val, context="validation")
        if len(validation_features) != len(validation_targets):
            raise xy_length_mismatch_error(len(validation_features), len(validation_targets))
        target_width = targets.shape[1] if targets.ndim == 2 else 1
        validation_width = validation_targets.shape[1] if validation_targets.ndim == 2 else 1
        if target_width != validation_width:
            raise invalid_data_error(
                f"y_val has {validation_width} target column(s); y has {target_width}.",
                "supply validation targets with the same target width as training targets.",
            )
        if validation_features.shape[1] != features.shape[1]:
            raise column_count_error(features.shape[1], validation_features.shape[1])
        training_columns = list(features.columns)
        validation_columns = list(validation_features.columns)
        if all(isinstance(name, str) for name in training_columns) and validation_columns != training_columns:
            raise column_name_error(
                missing=[name for name in training_columns if name not in validation_columns],
                extra=[str(name) for name in validation_columns if name not in training_columns],
            )
        if not regression or family == "categorical":
            classes = np.unique(targets)
            unseen = validation_targets[~np.isin(validation_targets, classes)]
            if unseen.size:
                raise invalid_data_error(
                    f"y_val contains label(s) {np.unique(unseen).tolist()} that were not seen during fit; "
                    f"known classes are {classes.tolist()}.",
                    "use validation labels from the training classes.",
                )
    if hasattr(X, "isna"):
        nan_rate = X.isna().mean()
        high_nan = nan_rate[nan_rate > 0.5].index.tolist()
        if high_nan:
            warn_data(
                f"Columns with >50% missing values: {[str(column) for column in high_nan]}. "
                "Consider dropping or imputing them before calling fit().",
                stacklevel=5,
            )


class SklearnBase(
    _ObservabilityMixin,
    _FitMixin,
    _PredictMixin,
    _SerializationMixin,
    _HyperparameterMixin,
    InspectionMixin,
    BaseEstimator,
):
    """Thin coordinator — all behaviour lives in the mixins.

    MRO:
        _ObservabilityMixin  →  _FitMixin  →  _PredictMixin
        → _SerializationMixin  →  _HyperparameterMixin
        → InspectionMixin  →  BaseEstimator

    Concrete estimators declare the architecture and its default config class
    via the ``_model_cls`` and ``_config_cls`` class attributes instead of
    passing them through ``__init__``. This keeps the constructor signature
    limited to the public, sklearn-introspectable parameters.
    """

    # Set by concrete estimator subclasses (e.g. ``_model_cls = MLP``).
    _model_cls: ClassVar[type | None] = None
    _config_cls: ClassVar[type | None] = None
    # Task resolved from the estimator's own type, passed to build_preprocessor()
    # rather than trusted from user input. Regression is the default so LSS
    # estimators (which subclass SklearnBase directly) resolve sensibly before
    # fit() knows the distribution family; SklearnBaseClassifier overrides this.
    _task: ClassVar[str] = "regression"

    def __init__(
        self,
        model_config=None,
        preprocessing_config=None,
        trainer_config=None,
        observability_config: ObservabilityConfig | None = None,
        random_state=None,
    ):
        model_cls = type(self)._model_cls
        config_cls = type(self)._config_cls
        if model_cls is None or config_cls is None:
            raise TypeError(
                f"{type(self).__name__} must define the '_model_cls' and "
                "'_config_cls' class attributes (the architecture class and its "
                "default config class)."
            )
        self.random_state = random_state
        self._preprocessor_arg_names = [
            "n_bins",
            "feature_preprocessing",
            "numerical_preprocessing",
            "categorical_preprocessing",
            "use_decision_tree_bins",
            "binning_strategy",
            "task",
            "cat_cutoff",
            "treat_all_integers_as_numerical",
            "degree",
            "scaling_strategy",
            "n_knots",
            "use_decision_tree_knots",
            "knots_strategy",
            "spline_implementation",
        ]

        if model_config is not None or preprocessing_config is not None or trainer_config is not None:
            # ---- New split-config path ----
            _warn_on_misplaced_configs(model_config, preprocessing_config, trainer_config)
            self.model_config = model_config
            self.preprocessing_config = (
                preprocessing_config if preprocessing_config is not None else PreprocessingConfig()
            )
            self.trainer_config = trainer_config if trainer_config is not None else TrainerConfig()

            if model_config is not None and hasattr(model_config, "get_params"):
                self._config_kwargs = model_config.get_params(deep=False)
                self.config = model_config
            else:
                self._config_kwargs = {}
                self.config = config_cls()

            if hasattr(self.preprocessing_config, "to_preprocessor_kwargs"):
                self._preprocessor_kwargs = self.preprocessing_config.to_preprocessor_kwargs()
            else:
                self._preprocessor_kwargs = {}
            self._preprocessor = build_preprocessor(
                self.preprocessing_config,
                task=type(self)._task,
                random_state=random_state,
                observability_config=observability_config,
            )

            self._optimizer_type = getattr(self.trainer_config, "optimizer_type", "Adam")
            self._optimizer_kwargs = {}
        else:
            # ---- No configs provided: fall back to defaults ----
            self.model_config = None
            self.preprocessing_config = None
            self.trainer_config = None

            self._config_kwargs = {}
            self.config = config_cls()

            self._preprocessor_kwargs = {}
            self._preprocessor = build_preprocessor(
                None, task=type(self)._task, random_state=random_state, observability_config=observability_config
            )

            self._optimizer_type = "Adam"
            self._optimizer_kwargs = {}

        self._estimator = model_cls
        self._task_model = None
        self._built = False
        # Set by pretrain(); makes the next fit() continue from the pretrained
        # weights by default instead of rebuilding a fresh model (#446).
        self._is_pretrained = False
        # Fitted attributes (_data_module, _trainer, _best_model_path) are
        # initialised here so fit() never *adds* new public attributes.
        # input_columns_ is a proper fitted attribute (trailing _) set only
        # in fit() via set_input_feature_attributes(); not initialised here.
        self._data_module: IDataModule | None = None
        self._trainer: pl.Trainer | None = None
        self._best_model_path: str | None = None
        # Dependency-inversion factories (underscore-prefixed: ignored by
        # sklearn's get_params/set_params; clones always get fresh defaults).
        # Set via direct attribute assignment to inject test doubles:
        #   estimator._data_module_factory = MyFactory()
        self._data_module_factory: IDataModuleFactory = DefaultDataModuleFactory()
        self._task_model_factory: ITaskModelFactory = DefaultTaskModelFactory()
        # Only wire up for a genuine ObservabilityConfig; like the model and
        # preprocessing configs above, an unexpected value is stored as-is and
        # validation is deferred rather than raising inside __init__.
        self._apply_observability_config(observability_config)

    def _apply_observability_config(self, observability_config: ObservabilityConfig | None) -> None:
        """Store and wire up an observability config (shared by __init__ and set_params).

        Only wires up backends for a genuine ObservabilityConfig; like the model
        and preprocessing configs, an unexpected value is stored as-is and
        validation is deferred rather than raising here.
        """
        self._observability_config: ObservabilityConfig | None = observability_config
        if observability_config is not None and hasattr(observability_config, "structured_logging"):
            self.configure_observability(observability_config)

    @property
    def config(self):
        """The instantiated model config object backing this estimator.

        Stored on the private ``_config`` attribute so it stays out of
        sklearn's ``get_params``/``__init__`` introspection (it is derived
        from ``model_config``/``_model_cls`` rather than a constructor
        parameter), while remaining readable and settable as ``estimator.config``.
        """
        return self._config

    @config.setter
    def config(self, value):
        self._config = value

    def get_params(self, deep=True):
        """Get parameters for this estimator."""
        if self.model_config is not None or self.preprocessing_config is not None or self.trainer_config is not None:
            # New split-config style
            params = {
                "model_config": self.model_config,
                "preprocessing_config": self.preprocessing_config,
                "trainer_config": self.trainer_config,
                "observability_config": getattr(self, "_observability_config", None),
                "random_state": self.random_state,
            }
            if deep:
                if self.model_config is not None and hasattr(self.model_config, "get_params"):
                    for k, v in self.model_config.get_params(deep=False).items():
                        params[f"model_config__{k}"] = v
                if self.preprocessing_config is not None and hasattr(self.preprocessing_config, "get_params"):
                    for k, v in self.preprocessing_config.get_params(deep=False).items():
                        params[f"preprocessing_config__{k}"] = v
                if self.trainer_config is not None and hasattr(self.trainer_config, "get_params"):
                    for k, v in self.trainer_config.get_params(deep=False).items():
                        params[f"trainer_config__{k}"] = v
            return params

        # No configs were supplied at construction time. `__init__` only ever
        # accepts `model_config`/`preprocessing_config`/`trainer_config`/
        # `random_state` as constructor arguments, so any additional overrides
        # applied via set_params() (e.g. `layer_sizes`) are surfaced here too
        # instead of being silently invisible to get_params() (GH #410).
        # __sklearn_clone__ (below) replays these through set_params() rather
        # than the constructor, so reporting them here does not break clone().
        return {
            "model_config": self.model_config,
            "preprocessing_config": self.preprocessing_config,
            "trainer_config": self.trainer_config,
            "observability_config": getattr(self, "_observability_config", None),
            "random_state": self.random_state,
            **self._config_kwargs,
            **self._preprocessor_kwargs,
        }

    def __sklearn_clone__(self):
        """Clone by replaying set_params() rather than calling cls(**get_params()).

        get_params() can report parameter overrides (e.g. ``layer_sizes`` applied
        through set_params()) that ``__init__`` does not accept as keyword
        arguments. scikit-learn's default clone builds the copy via
        ``type(self)(**self.get_params(deep=False))``, which would raise a
        ``TypeError`` in that case. Rebuilding from the real constructor
        arguments and replaying everything else through set_params() keeps
        clone() reliable for both the split-config and flat-kwargs styles
        (GH #410).
        """
        observability_config = cast(
            "ObservabilityConfig | None", sklearn_clone(getattr(self, "_observability_config", None), safe=False)
        )
        if self.model_config is not None or self.preprocessing_config is not None or self.trainer_config is not None:
            return type(self)(
                model_config=sklearn_clone(self.model_config) if self.model_config is not None else None,
                preprocessing_config=(
                    sklearn_clone(self.preprocessing_config) if self.preprocessing_config is not None else None
                ),
                trainer_config=sklearn_clone(self.trainer_config) if self.trainer_config is not None else None,
                observability_config=observability_config,
                random_state=self.random_state,
            )

        new_object = type(self)(
            observability_config=observability_config,
            random_state=self.random_state,
        )
        extra_params = {**self._config_kwargs, **self._preprocessor_kwargs}
        if extra_params:
            new_object.set_params(**extra_params)
        return new_object

    def set_params(self, **parameters):
        """Set the parameters of this estimator.

        Assigning ``model_config``, ``preprocessing_config`` or ``trainer_config``
        (a config object or ``None``) also updates the configuration ``fit()``
        trains with, so ``fit()`` and ``clone()`` follow ``get_params()``.

        On an estimator constructed without configs, flat preprocessing
        parameters adjust PreTab's defaults. The v1 names that PreTab 1.0
        renamed, such as ``numerical_preprocessing`` or ``n_bins``, are
        translated as the deprecated ``PreprocessingConfig`` fields of the same
        name; the others, such as ``cat_cutoff``, are passed on as they are.

        Raises
        ------
        ValueError
            If a key in ``parameters`` does not name a recognised parameter.
        deeptab.core.exceptions.ConfigError
            If ``PreprocessingConfig`` rejects the value of such a v1 name.
            The estimator is left unchanged.
        """
        if not parameters:
            return self

        if self.model_config is not None or self.preprocessing_config is not None or self.trainer_config is not None:
            # New split-config style
            direct_params = {}
            model_config_params = {}
            preprocessing_config_params = {}
            trainer_config_params = {}
            invalid_keys = []

            for k, v in parameters.items():
                if k.startswith("model_config__"):
                    model_config_params[k[len("model_config__") :]] = v
                elif k.startswith("preprocessing_config__"):
                    preprocessing_config_params[k[len("preprocessing_config__") :]] = v
                elif k.startswith("trainer_config__"):
                    trainer_config_params[k[len("trainer_config__") :]] = v
                elif k in (
                    "model_config",
                    "preprocessing_config",
                    "trainer_config",
                    "random_state",
                    "observability_config",
                ):
                    direct_params[k] = v
                else:
                    invalid_keys.append(k)

            if invalid_keys:
                raise ValueError(
                    f"Invalid parameter(s) {sorted(invalid_keys)} for estimator "
                    f"{type(self).__name__}. Check the list of available parameters "
                    "with `estimator.get_params().keys()`."
                )

            for k, v in direct_params.items():
                if k in ("model_config", "preprocessing_config", "trainer_config"):
                    self._set_config_param(k, v)
                elif k == "random_state":
                    self.random_state = v
                elif k == "observability_config":
                    self._apply_observability_config(v)

            if model_config_params and self.model_config is None:
                # No model_config yet: tune the default config that fit() builds
                # from, and expose it as model_config so that get_params() and
                # clone() report the tuned values.
                self.model_config = self.config
            if model_config_params and self.model_config is not None and hasattr(self.model_config, "set_params"):
                self.model_config.set_params(**model_config_params)
                self._config_kwargs = self.model_config.get_params(deep=False)
            if (
                preprocessing_config_params
                and self.preprocessing_config is not None
                and hasattr(self.preprocessing_config, "set_params")
            ):
                self.preprocessing_config.set_params(**preprocessing_config_params)
                self._preprocessor_kwargs = self.preprocessing_config.to_preprocessor_kwargs()
                self._preprocessor = build_preprocessor(
                    self.preprocessing_config,
                    task=type(self)._task,
                    random_state=self.random_state,
                    observability_config=getattr(self, "_observability_config", None),
                )
            if trainer_config_params and self.trainer_config is not None and hasattr(self.trainer_config, "set_params"):
                self.trainer_config.set_params(**trainer_config_params)
                self._optimizer_type = self.trainer_config.optimizer_type

            return self

        # Legacy flat-kwargs style. Unlike the split-config style above, these
        # keys map directly onto `self.config`'s own fields (there is no
        # nested config object to delegate to), so they are validated against
        # its dataclass fields and applied onto it directly. Previously they
        # only ever touched `_config_kwargs`, a bookkeeping dict that fit()
        # never reads, so set_params() silently had no effect on the model
        # actually built (GH #410).
        direct_keys = {"model_config", "preprocessing_config", "trainer_config", "random_state"}
        valid_config_fields = {f.name for f in dataclass_fields(self.config)} if is_dataclass(self.config) else set()
        valid_keys = valid_config_fields | set(self._preprocessor_arg_names) | direct_keys | {"observability_config"}
        invalid_keys = set(parameters) - valid_keys
        if invalid_keys:
            raise ValueError(
                f"Invalid parameter(s) {sorted(invalid_keys)} for estimator "
                f"{type(self).__name__}. Check the list of available parameters "
                "with `estimator.get_params().keys()`."
            )

        # Build the preprocessor the next fit() uses before any state changes,
        # so a rejected value leaves the estimator as it was. A new preprocessor
        # also leaves the one a previous fit() was fitted with untouched.
        preprocessor_params = {k: v for k, v in parameters.items() if k in self._preprocessor_arg_names}
        preprocessor_state = None
        if preprocessor_params:
            preprocessor_kwargs = {**self._preprocessor_kwargs, **preprocessor_params}
            preprocessor_state = (
                preprocessor_kwargs,
                self._build_flat_preprocessor(
                    preprocessor_kwargs,
                    random_state=parameters.get("random_state", self.random_state),
                    observability_config=parameters.get(
                        "observability_config", getattr(self, "_observability_config", None)
                    ),
                    announce=set(preprocessor_params),
                ),
            )

        if "observability_config" in parameters:
            self._apply_observability_config(parameters["observability_config"])

        if "random_state" in parameters:
            self.random_state = parameters["random_state"]
        # A config object set here is what fit() should train with, so the state
        # fit() reads from it is updated exactly as in the split-config branch.
        for k in ("model_config", "preprocessing_config", "trainer_config"):
            if k in parameters:
                self._set_config_param(k, parameters[k])

        config_params = {k: v for k, v in parameters.items() if k in valid_config_fields}

        if config_params:
            self._config_kwargs.update(config_params)
            for k, v in config_params.items():
                setattr(self.config, k, v)

        if preprocessor_state is not None:
            self._preprocessor_kwargs, self._preprocessor = preprocessor_state

        return self

    def _build_flat_preprocessor(
        self, preprocessor_kwargs: dict, *, random_state, observability_config, announce: set[str] | None = None
    ):
        """Build the preprocessor that flat preprocessing parameters describe.

        Like a default-constructed estimator's, it starts from PreTab's
        defaults. Flat names that PreTab accepts, such as ``cat_cutoff``, are
        passed on as they are. The others are v1 names that PreTab 1.0
        renamed, such as ``numerical_preprocessing`` or ``n_bins``; they are
        translated as the deprecated ``PreprocessingConfig`` fields of the same
        name.

        Parameters
        ----------
        preprocessor_kwargs : dict
            All flat preprocessing parameters of the estimator.
        random_state : int or None
            Seed of the preprocessor.
        observability_config : ObservabilityConfig or None
            Source of the preprocessor's verbosity.
        announce : set of str or None, default=None
            The names being set now. The notices ``PreprocessingConfig`` emits
            for v1 names are shown only if one of them is among these, so a
            name set earlier is not announced again by every later call.

        Raises
        ------
        deeptab.core.exceptions.ConfigError
            If ``PreprocessingConfig`` rejects the value of a v1 name.
        """
        preprocessor = build_preprocessor(
            None, task=type(self)._task, random_state=random_state, observability_config=observability_config
        )
        accepted = preprocessor.get_params(deep=False)
        renamed = {k: v for k, v in preprocessor_kwargs.items() if k not in accepted}
        translated: dict = {}
        if renamed:
            with warnings.catch_warnings():
                # Without n_bins or n_knots the width stays PreTab's default, so
                # the notice that PreprocessingConfig picks a width does not apply.
                warnings.filterwarnings(
                    "ignore", message="PreprocessingConfig: 'output_dim' was not set", category=FutureWarning
                )
                if not (announce and announce.intersection(renamed)):
                    warnings.simplefilter("ignore", ConfigWarning)
                translated = PreprocessingConfig(**renamed).to_preprocessor_kwargs()
            if renamed.get("n_bins") is None and renamed.get("n_knots") is None:
                translated.pop("output_dim", None)
        preprocessor.set_params(**{**translated, **{k: v for k, v in preprocessor_kwargs.items() if k in accepted}})
        return preprocessor

    def _restore_flat_preprocessor(self) -> None:
        """Make ``_preprocessor`` the one the flat preprocessing parameters describe.

        ``load()`` restores the fitted preprocessor of the saved model. For an
        estimator without a ``preprocessing_config`` that is not necessarily
        what its parameters describe, because ``set_params()`` prepares a new
        preprocessor and leaves the fitted one untouched. The next ``fit()``
        must use the parameters ``get_params()`` reports.
        """
        if self.preprocessing_config is None:
            self._preprocessor = self._build_flat_preprocessor(
                self._preprocessor_kwargs,
                random_state=self.random_state,
                observability_config=getattr(self, "_observability_config", None),
            )

    def _set_config_param(self, name, value):
        """Assign a config parameter and update the state ``fit()`` reads from it.

        ``__init__`` derives ``config``, ``_preprocessor``/``_preprocessor_kwargs``
        and ``_optimizer_type`` from ``model_config``, ``preprocessing_config`` and
        ``trainer_config``. A new config object re-derives that state; setting a
        config back to ``None`` restores the defaults of an estimator constructed
        without it. Objects that are not DeepTab configs are stored as they are.
        """
        previous = getattr(self, name)
        setattr(self, name, value)
        if value is None and previous is None:
            return
        if name == "model_config":
            if value is None:
                self.config = type(self)._config_cls()  # type: ignore[misc]
                self._config_kwargs = {}
            elif hasattr(value, "get_params"):
                self.config = value
                self._config_kwargs = value.get_params(deep=False)
        elif name == "preprocessing_config":
            if value is None or hasattr(value, "to_preprocessor_kwargs"):
                self._preprocessor_kwargs = value.to_preprocessor_kwargs() if value is not None else {}
                self._preprocessor = build_preprocessor(
                    value,
                    task=type(self)._task,
                    random_state=self.random_state,
                    observability_config=getattr(self, "_observability_config", None),
                )
        elif value is None:
            self._optimizer_type = "Adam"
        elif hasattr(value, "optimizer_type"):
            self._optimizer_type = value.optimizer_type

    def __sklearn_is_fitted__(self) -> bool:
        """sklearn hook: return True only after fit() has completed.

        Declaring this method prevents sklearn's ``check_is_fitted`` from
        inspecting attributes ending with ``_`` (e.g. ``input_columns_``,
        ``n_features_in_``) which exist even on unfitted estimators.
        """
        return bool(getattr(self, "is_fitted_", False))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_task_model"] = None
        state["_trainer"] = None
        state["_data_module"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._task_model = None
        self._trainer = None
        self._data_module = None
        self._built = False
        self._is_pretrained = False
        self.is_fitted_ = False
