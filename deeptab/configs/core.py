from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Any

import torch.nn as nn
from sklearn.base import BaseEstimator

from deeptab.core.exceptions import (
    ConfigWarning,
    IncompatibleParamsError,
    InvalidParamError,
    incompatible_params_error,
    invalid_param_error,
    warn_config,
)

# Valid choices for PreprocessingConfig fields (mirrors pretab.Preprocessor).
# Confirmed against Preprocessor(numerical_method=...) directly (not just the
# broader representation registry, which also lists standalone-only
# transformers PreTab does not accept here); see dev/debug/pretab_numerical_methods.py.
_VALID_NUMERICAL_PREPROCESSING: frozenset[str | None] = frozenset(
    {
        "box-cox",
        "bspline",
        "cubicspline",
        "custombin",
        "fourier",
        "ispline",
        "minmax",
        "mspline",
        "naturalspline",
        "none",
        "ple",
        "polynomial",
        "pspline",
        "quantile",
        "rbf",
        "relu",
        "robust",
        "sigmoid",
        "standardization",
        "tanh",
        "yeo-johnson",
        None,
    }
)
# Numerical methods that always require y (never fit without a target), vs.
# methods that never consume y, per pretab.list_representations(supervised=...).
_NUMERICAL_METHODS_ALWAYS_TARGET_AWARE: frozenset[str] = frozenset({"ple"})
_NUMERICAL_METHODS_NEVER_TARGET_AWARE: frozenset[str] = frozenset(
    {
        "box-cox",
        "custombin",
        "fourier",
        "minmax",
        "none",
        "polynomial",
        "pspline",
        "quantile",
        "robust",
        "standardization",
        "yeo-johnson",
    }
)
# Scalers PreTab can insert before the numerical method through ``scaling``
# (StandardScaler or MinMaxScaler), plus "none" to leave the step out. Other
# numerical methods such as "robust" or "quantile" are not scalers here and
# are rejected by PreTab at fit time. PreTab matches these names ignoring case
# and "-"/"_"/space separators, and also accepts the synonyms below (the
# scaler entries of pretab.compose.registry.NUMERICAL_ALIASES).
_VALID_SCALING: frozenset[str] = frozenset({"standardization", "minmax", "none"})
_SCALING_ALIASES: dict[str, str] = {
    "standard": "standardization",
    "standardize": "standardization",
    "standardscaler": "standardization",
    "std": "standardization",
    "zscore": "standardization",
    "minmaxscaler": "minmax",
    "passthrough": "none",
    "identity": "none",
    "raw": "none",
}
_VALID_BINNING_STRATEGY: frozenset[str | None] = frozenset({"uniform", "quantile", "kmeans", None})
_VALID_CATEGORICAL_METHOD: frozenset[str | None] = frozenset({"int", "one-hot", "pretrained", "none", None})
# placement_strategy validity is gated by target_aware, not by numerical_method:
# target_aware=False requires "uniform"/"quantile"; target_aware=True requires
# "cart" or "lightgbm". "lightgbm" requires the optional pretab[lightgbm]
# dependency; build_preprocessor's fit path translates PreTab's own missing-
# dependency error into an actionable DeepTab ImportError when it is absent.
_VALID_PLACEMENT_STRATEGY: frozenset[str | None] = frozenset({"uniform", "quantile", "cart", "lightgbm", None})
_PLACEMENT_STRATEGIES_ALWAYS_TARGET_AWARE: frozenset[str] = frozenset({"cart", "lightgbm"})
_PLACEMENT_STRATEGIES_NEVER_TARGET_AWARE: frozenset[str] = frozenset({"uniform", "quantile"})
_VALID_CAT_ENCODING: frozenset[str] = frozenset({"int", "one-hot", "linear"})
_VALID_MONITOR_MODE: frozenset[str] = frozenset({"min", "max"})
# PreTab's own named configuration bundles (Preprocessor(preset=...)); mirrors
# the set PreTab itself accepts.
_VALID_PRESET: frozenset[str | None] = frozenset({"standard", "expanded", "adaptive", None})
# DeepTab's own explicit default when output_dim (and its legacy aliases) are
# all omitted, matching PreTab's own preset="standard" starting point. Made
# explicit (rather than left to PreTab's internal default) so a future PreTab
# release cannot silently change DeepTab's resolved width.
_DEFAULT_OUTPUT_DIM = 7

__all__ = [
    "BaseModelConfig",
    "PreprocessingConfig",
    "TrainerConfig",
]


@dataclass
class BaseModelConfig(BaseEstimator):
    """Shared architecture hyperparameters for all DeepTab models.

    This class contains only architectural / structural configuration.
    Training-related parameters (``lr``, ``weight_decay``, ``max_epochs``, …)
    belong in :class:`~deeptab.configs.TrainerConfig`.
    Preprocessing parameters belong in
    :class:`~deeptab.configs.PreprocessingConfig`.

    Parameters
    ----------
    use_embeddings : bool, default=False
        Whether to use embedding layers for numerical/categorical features.
    embedding_activation : Callable, default=nn.Identity()
        Activation function applied to embeddings.
    embedding_type : str, default="linear"
        Type of embedding (``"linear"``, ``"plr"``, etc.).
    embedding_bias : bool, default=False
        Whether to add a bias term to embedding layers.
    layer_norm_after_embedding : bool, default=False
        Whether to apply layer normalisation after the embedding layer.
    d_model : int, default=32
        Embedding / model dimensionality.
    plr_lite : bool, default=False
        Whether to use the lightweight PLR embedding variant.
    n_frequencies : int, default=48
        Number of frequency components for PLR embeddings.
    frequencies_init_scale : float, default=0.01
        Initial scale for PLR frequency components.
    embedding_projection : bool, default=True
        Whether to apply a linear projection after embeddings.
    cls_position : int, default=0
        Position of an enabled CLS token: ``0`` prepends it and ``1`` appends it.
    batch_norm : bool, default=False
        Whether to use batch normalisation in the model body.
    layer_norm : bool, default=False
        Whether to use layer normalisation in the model body.
    layer_norm_eps : float, default=1e-5
        Epsilon for layer normalisation numerical stability.
    activation : Callable, default=nn.ReLU()
        Activation function used throughout the model body.
    cat_encoding : str, default="int"
        How categorical features are encoded at the model input
        (``"int"``, ``"one-hot"``, ``"linear"``).
    """

    # Embedding parameters
    use_embeddings: bool = False
    embedding_activation: Callable = nn.Identity()  # noqa: RUF009
    embedding_type: str = "linear"
    embedding_bias: bool = False
    layer_norm_after_embedding: bool = False
    d_model: int = 32
    plr_lite: bool = False
    n_frequencies: int = 48
    frequencies_init_scale: float = 0.01
    embedding_projection: bool = True
    cls_position: int = 0

    # Architecture parameters
    batch_norm: bool = False
    layer_norm: bool = False
    layer_norm_eps: float = 1e-05
    activation: Callable = nn.ReLU()  # noqa: RUF009
    cat_encoding: str = "int"

    def __post_init__(self) -> None:  # type: ignore[override]
        if self.d_model < 1:
            raise invalid_param_error(type(self).__name__, "d_model", self.d_model, "must be >= 1")
        if self.cls_position not in (0, 1):
            raise invalid_param_error(type(self).__name__, "cls_position", self.cls_position, "must be 0 or 1")
        if self.cat_encoding not in _VALID_CAT_ENCODING:
            raise invalid_param_error(
                type(self).__name__,
                "cat_encoding",
                self.cat_encoding,
                "must be one of the known encoding strategies",
                sorted(_VALID_CAT_ENCODING),
            )
        # --- Common optional fields present on many model configs ---
        cls_name = type(self).__name__
        n_layers = getattr(self, "n_layers", None)
        if n_layers is not None and n_layers < 1:
            raise invalid_param_error(cls_name, "n_layers", n_layers, "must be >= 1")

        n_heads = getattr(self, "n_heads", None)
        if n_heads is not None:
            if n_heads < 1:
                raise invalid_param_error(cls_name, "n_heads", n_heads, "must be >= 1")
            if self.d_model % n_heads != 0:
                raise incompatible_params_error(
                    cls_name,
                    f"d_model ({self.d_model}) must be divisible by n_heads ({n_heads}).",
                )

        for dropout_field in ("dropout", "attn_dropout", "ff_dropout", "head_dropout", "rnn_dropout"):
            val = getattr(self, dropout_field, None)
            if val is not None and not (0.0 <= val < 1.0):
                raise invalid_param_error(
                    cls_name,
                    dropout_field,
                    val,
                    "must be in [0, 1)",
                )

        # --- Embedding / frequency fields on BaseModelConfig itself ---
        if self.n_frequencies < 1:
            raise invalid_param_error(cls_name, "n_frequencies", self.n_frequencies, "must be >= 1")
        if self.frequencies_init_scale <= 0:
            raise invalid_param_error(cls_name, "frequencies_init_scale", self.frequencies_init_scale, "must be > 0")
        if self.layer_norm_eps <= 0:
            raise invalid_param_error(cls_name, "layer_norm_eps", self.layer_norm_eps, "must be > 0")

        # --- Cross-field: conflicting normalisation ---
        if self.batch_norm and self.layer_norm:
            warn_config(
                f"{cls_name}: both batch_norm=True and layer_norm=True are set. "
                "Using both simultaneously is unusual and may produce unexpected results. "
                "Consider enabling only one.",
                stacklevel=3,
            )

        # --- Mamba / RNN / Transformer optional integer fields ---
        for int_field in ("expand_factor", "d_conv", "d_state", "dim_feedforward", "transformer_dim_feedforward"):
            val = getattr(self, int_field, None)
            if val is not None and val < 1:
                raise invalid_param_error(cls_name, int_field, val, "must be >= 1")


def _canonical_scaling(value: Any) -> str | None:
    """Return the scaler name PreTab resolves *value* to.

    Parameters
    ----------
    value : Any
        A ``scaling`` value, or a ``numerical_method`` value to test for ``"none"``.

    Returns
    -------
    str or None
        ``"standardization"``, ``"minmax"`` or ``"none"``, or ``None`` when
        *value* is not a string naming one of them.
    """
    if not isinstance(value, str):
        return None
    squashed = value.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if squashed in _VALID_SCALING:
        return squashed
    return _SCALING_ALIASES.get(squashed)


def _resolve_legacy_alias(
    legacy_name: str,
    legacy_value: Any,
    canonical_name: str,
    canonical_value: Any,
) -> Any:
    """Resolve a deprecated field/canonical field pair to a single value.

    Returns *canonical_value* unchanged when the legacy field was not set.
    When the legacy field was set, it is honored (with a deprecation
    warning) as long as it does not conflict with an explicitly set
    canonical value; a conflict raises ``IncompatibleParamsError``.
    """
    if legacy_value is None:
        return canonical_value
    if canonical_value is not None and canonical_value != legacy_value:
        raise incompatible_params_error(
            "PreprocessingConfig",
            f"'{legacy_name}'={legacy_value!r} and '{canonical_name}'={canonical_value!r} disagree. "
            f"Set only '{canonical_name}'.",
        )
    warn_config(
        f"PreprocessingConfig.{legacy_name} is deprecated; use '{canonical_name}' instead. "
        f"'{legacy_name}={legacy_value!r}' is equivalent to '{canonical_name}={legacy_value!r}'.",
        stacklevel=4,
    )
    return legacy_value


@dataclass
class PreprocessingConfig(BaseEstimator):
    """Configuration for input feature preprocessing.

    Only fields accepted by PreTab 1.0's ``Preprocessor`` are documented below.
    DeepTab still accepts a small set of legacy constructor arguments from
    earlier releases for backward compatibility; passing one emits a warning
    (when it maps unambiguously to a field below) or raises an actionable
    error naming the correct replacement (when it does not). These legacy
    arguments are intentionally left undocumented here, since they carry no
    information beyond what the resulting warning or error message already
    states. Using ``None`` for any field below leaves the preprocessor's own
    default in effect.

    Parameters
    ----------
    numerical_method : str or None, default=None
        Strategy for transforming numerical features (e.g. ``"ple"``,
        ``"bspline"``, ``"quantile"``). ``None`` uses the preprocessor's
        built-in default.
    categorical_method : str or None, default=None
        Strategy for transforming categorical features (``"int"``,
        ``"one-hot"``, or ``"pretrained"``). ``None`` uses the preprocessor's
        built-in default.
    output_dim : int or None, default=None
        Output width for numerical representations (bins, knots, or expansion
        dimensions); ignored by representations that do not use it (e.g. plain
        scaling). ``None`` resolves to DeepTab's own explicit default of 7,
        emitting a one-time ``FutureWarning`` the first time this happens.
    target_aware : bool or None, default=None
        Whether numerical placement uses the target. ``False`` requires
        ``placement_strategy`` in ``{"uniform", "quantile"}``; ``True`` requires
        ``placement_strategy`` in ``{"cart", "lightgbm"}``.
    placement_strategy : str or None, default=None
        Strategy for placing bin edges or knots. Its valid values depend on
        ``target_aware``, not on ``numerical_method``: ``"uniform"`` or
        ``"quantile"`` when ``target_aware=False``; ``"cart"`` or ``"lightgbm"``
        when ``target_aware=True``. ``"lightgbm"`` requires the optional
        ``pretab[lightgbm]`` dependency; a clear install error is raised at fit
        time if it is missing.
    scaling : {"standardization", "minmax", "none"} or None, default=None
        Scaler applied to numerical features before the numerical method
        (``StandardScaler`` or ``MinMaxScaler``); ``"none"`` leaves the step
        out. Other transforms, such as ``"robust"`` or ``"quantile"``, are
        numerical methods: set them through ``numerical_method``. The step is
        skipped when it would repeat the numerical method, and it has no
        effect on columns whose method is ``"none"``. With
        ``numerical_method="none"`` and no ``feature_preprocessing`` entry
        that names another method, no column is scaled, which emits a
        ``ConfigWarning``.
    feature_preprocessing : dict[str, str] or None, default=None
        Per-column preprocessing override, mapping a column name to a method
        that replaces ``numerical_method``/``categorical_method`` for that
        column only (e.g. ``{"age": "cubicspline", "city": "pretrained"}``).
        Columns absent from the mapping fall back to the global defaults.
    task : str or None, default=None
        Task type for task-aware transformations (``"regression"`` or
        ``"classification"``). The task resolved from the estimator's own type
        always takes precedence over this field; setting a conflicting value
        here emits a ``ConfigWarning`` rather than being used.
    cat_cutoff : float or None, default=None
        Threshold for treating integer columns as categorical.
    treat_all_integers_as_numerical : bool or None, default=None
        When ``True``, integer columns are never converted to categorical.
    degree : int or None, default=None
        Polynomial / spline degree for numerical feature expansion.
    preset : {"standard", "expanded", "adaptive"} or None, default=None
        Named configuration bundle forwarded to PreTab's own ``preset``. A preset
        only fills in fields left at their defaults here; any field set explicitly
        (``numerical_method``, ``output_dim``, etc.) always wins. ``"standard"`` is
        the balanced baseline, ``"expanded"`` widens the numerical basis and
        one-hot encodes categoricals, and ``"adaptive"`` sizes each feature's width
        from the data. When a preset is set and ``output_dim`` (and its legacy
        aliases) are all left unset, DeepTab defers width resolution to the preset
        instead of forcing its own default of 7.
    """

    numerical_preprocessing: str | None = None
    categorical_preprocessing: str | None = None
    n_bins: int | None = None
    feature_preprocessing: dict[str, str] | None = None
    use_decision_tree_bins: bool | None = None
    binning_strategy: str | None = None
    task: str | None = None
    cat_cutoff: float | None = None
    treat_all_integers_as_numerical: bool | None = None
    degree: int | None = None
    scaling_strategy: str | None = None
    n_knots: int | None = None
    use_decision_tree_knots: bool | None = None
    knots_strategy: str | None = None
    spline_implementation: str | None = None
    numerical_method: str | None = None
    categorical_method: str | None = None
    output_dim: int | None = None
    target_aware: bool | None = None
    placement_strategy: str | None = None
    scaling: str | None = None
    preset: str | None = None

    def __post_init__(self) -> None:  # type: ignore[override]
        if self.numerical_preprocessing not in _VALID_NUMERICAL_PREPROCESSING:
            raise invalid_param_error(
                "PreprocessingConfig",
                "numerical_preprocessing",
                self.numerical_preprocessing,
                "must be one of the known preprocessing methods",
                sorted(x for x in _VALID_NUMERICAL_PREPROCESSING if x is not None),
            )
        if self.n_bins is not None and self.n_bins < 2:
            raise invalid_param_error("PreprocessingConfig", "n_bins", self.n_bins, "must be >= 2")
        if self.n_knots is not None and self.n_knots < 2:
            raise invalid_param_error("PreprocessingConfig", "n_knots", self.n_knots, "must be >= 2")
        for scaling_field in ("scaling_strategy", "scaling"):
            scaling_value = getattr(self, scaling_field)
            if scaling_value is not None and _canonical_scaling(scaling_value) is None:
                raise invalid_param_error(
                    "PreprocessingConfig",
                    scaling_field,
                    scaling_value,
                    "must name a scaler applied before the numerical method, or 'none' to leave it out. "
                    "To use another transform such as 'robust' or 'quantile', set numerical_method instead",
                    sorted(_VALID_SCALING),
                )
        if self.binning_strategy not in _VALID_BINNING_STRATEGY:
            raise invalid_param_error(
                "PreprocessingConfig",
                "binning_strategy",
                self.binning_strategy,
                "must be one of the known binning strategies",
                sorted(x for x in _VALID_BINNING_STRATEGY if x is not None),
            )
        if self.cat_cutoff is not None and not (0.0 < self.cat_cutoff < 1.0):
            raise invalid_param_error(
                "PreprocessingConfig",
                "cat_cutoff",
                self.cat_cutoff,
                "must be in the open interval (0, 1)",
            )
        if self.degree is not None and self.degree < 1:
            raise invalid_param_error("PreprocessingConfig", "degree", self.degree, "must be >= 1")
        if self.categorical_method not in _VALID_CATEGORICAL_METHOD:
            raise invalid_param_error(
                "PreprocessingConfig",
                "categorical_method",
                self.categorical_method,
                "must be one of the known categorical methods",
                sorted(x for x in _VALID_CATEGORICAL_METHOD if x is not None),
            )
        if self.output_dim is not None and self.output_dim < 1:
            raise invalid_param_error("PreprocessingConfig", "output_dim", self.output_dim, "must be >= 1")
        if self.placement_strategy not in _VALID_PLACEMENT_STRATEGY:
            raise invalid_param_error(
                "PreprocessingConfig",
                "placement_strategy",
                self.placement_strategy,
                "must be one of the known placement strategies",
                sorted(x for x in _VALID_PLACEMENT_STRATEGY if x is not None),
            )
        if self.preset not in _VALID_PRESET:
            raise invalid_param_error(
                "PreprocessingConfig",
                "preset",
                self.preset,
                "must be one of the known presets",
                sorted(x for x in _VALID_PRESET if x is not None),
            )
        if self.feature_preprocessing is not None:
            if not isinstance(self.feature_preprocessing, dict):
                raise invalid_param_error(
                    "PreprocessingConfig",
                    "feature_preprocessing",
                    self.feature_preprocessing,
                    "must be a dict mapping column names to a preprocessing method "
                    '(e.g. {"age": "cubicspline"}), not a single method string',
                )
            valid_feature_methods = (_VALID_NUMERICAL_PREPROCESSING | _VALID_CATEGORICAL_METHOD) - {None}
            for column, method in self.feature_preprocessing.items():
                if not isinstance(column, str):
                    raise invalid_param_error(
                        "PreprocessingConfig",
                        "feature_preprocessing",
                        {column: method},
                        "each key must be a column name (str)",
                    )
                if method not in valid_feature_methods:
                    raise invalid_param_error(
                        "PreprocessingConfig",
                        "feature_preprocessing",
                        {column: method},
                        f"method {method!r} for column {column!r} is not a known preprocessing method",
                        sorted(valid_feature_methods),
                    )

        # PreTab 1.0 removed this option outright; there is no equivalent to
        # fall back to, so a non-default value is always rejected.
        if self.spline_implementation is not None:
            raise incompatible_params_error(
                "PreprocessingConfig",
                "'spline_implementation' has no equivalent in PreTab 1.0 and is not "
                "accepted. Remove it; PreTab now selects its spline backend automatically.",
            )

        # Resolve each legacy/canonical field pair once, so `to_preprocessor_kwargs`
        # only ever emits canonical PreTab 1.0 names.
        self._resolved_numerical_method = _resolve_legacy_alias(
            "numerical_preprocessing", self.numerical_preprocessing, "numerical_method", self.numerical_method
        )
        self._resolved_categorical_method = _resolve_legacy_alias(
            "categorical_preprocessing", self.categorical_preprocessing, "categorical_method", self.categorical_method
        )
        # PreTab's "none" representation leaves categorical columns as raw,
        # unencoded strings/objects, which the tensor pipeline cannot consume.
        if self._resolved_categorical_method == "none":
            raise invalid_param_error(
                "PreprocessingConfig",
                "categorical_method",
                "none",
                "produces raw, unencoded string/object values for categorical columns, "
                "which crashes when converted to a tensor. Use 'int', 'one-hot', or "
                "'pretrained' instead ('categorical_preprocessing' is affected the same way).",
                sorted(x for x in _VALID_CATEGORICAL_METHOD if x not in (None, "none")),
            )
        self._resolved_scaling = _resolve_legacy_alias(
            "scaling_strategy", self.scaling_strategy, "scaling", self.scaling
        )
        # PreTab leaves the scaling step out for numerical_method="none", so a
        # scaler requested alongside it would silently do nothing. A per-column
        # method other than "none" can still use the scaler for its column.
        scaler_reaches_a_column = any(
            _canonical_scaling(method) != "none" for method in (self.feature_preprocessing or {}).values()
        )
        if (
            _canonical_scaling(self._resolved_numerical_method) == "none"
            and _canonical_scaling(self._resolved_scaling) in {"standardization", "minmax"}
            and not scaler_reaches_a_column
        ):
            warn_config(
                f"PreprocessingConfig: scaling={self._resolved_scaling!r} has no effect with "
                f"numerical_method={self._resolved_numerical_method!r}, which passes numerical columns "
                "through unchanged. "
                f"Set numerical_method={_canonical_scaling(self._resolved_scaling)!r} to scale them, "
                "or remove scaling.",
                stacklevel=4,
            )
        self._resolved_output_dim = self._resolve_output_dim()
        self._resolved_target_aware = self._resolve_target_aware()
        self._resolved_placement_strategy = self._resolve_placement_strategy()

        if (
            self._resolved_numerical_method in _NUMERICAL_METHODS_NEVER_TARGET_AWARE
            and self._resolved_target_aware is True
        ):
            raise incompatible_params_error(
                "PreprocessingConfig",
                f"numerical_method={self._resolved_numerical_method!r} does not support target-aware "
                "placement, but target_aware=True was requested. Remove target_aware or choose a "
                "target-aware-capable method.",
            )
        if (
            self._resolved_numerical_method in _NUMERICAL_METHODS_ALWAYS_TARGET_AWARE
            and self._resolved_target_aware is False
        ):
            raise incompatible_params_error(
                "PreprocessingConfig",
                f"numerical_method={self._resolved_numerical_method!r} always requires the target to fit "
                "(it cannot run unsupervised), but target_aware=False was requested. Remove target_aware "
                "or choose a different method.",
            )
        if (
            self._resolved_placement_strategy in _PLACEMENT_STRATEGIES_NEVER_TARGET_AWARE
            and self._resolved_target_aware is True
        ):
            raise incompatible_params_error(
                "PreprocessingConfig",
                f"placement_strategy={self._resolved_placement_strategy!r} requires target_aware=False, "
                "but target_aware=True was requested. Use 'cart' for target-aware placement instead.",
            )
        if (
            self._resolved_placement_strategy in _PLACEMENT_STRATEGIES_ALWAYS_TARGET_AWARE
            and self._resolved_target_aware is False
        ):
            raise incompatible_params_error(
                "PreprocessingConfig",
                f"placement_strategy={self._resolved_placement_strategy!r} requires target_aware=True, "
                "but target_aware=False was requested. Use 'uniform' or 'quantile' for unsupervised "
                "placement instead.",
            )

        # Remember which field values the resolved fields above were derived
        # from, so `to_preprocessor_kwargs` can tell when they went stale.
        self._resolved_from = self._field_values()

    def _field_values(self) -> tuple:
        """Return the current values of all public fields, in declaration order."""
        return tuple(getattr(self, f.name) for f in fields(self))

    def _resolve_output_dim(self) -> int | None:
        """Resolve `n_bins`/`n_knots` into `output_dim`, defaulting to 7 when unset."""
        legacy_values = {v for v in (self.n_bins, self.n_knots) if v is not None}
        if not legacy_values:
            if self.output_dim is not None:
                return self.output_dim
            if self.preset is not None:
                # A preset resolves its own width (e.g. "expanded" widens to 10,
                # "adaptive" sizes per feature); forcing DeepTab's own default
                # here would silently override that.
                return None
            warnings.warn(
                "PreprocessingConfig: 'output_dim' was not set; DeepTab now resolves "
                f"this to {_DEFAULT_OUTPUT_DIM} for representations that use it, instead of "
                "implicitly following PreTab's own internal default. Set 'output_dim' "
                "explicitly to silence this warning and pin the behavior.",
                FutureWarning,
                stacklevel=4,
            )
            return _DEFAULT_OUTPUT_DIM
        if len(legacy_values) > 1:
            raise incompatible_params_error(
                "PreprocessingConfig",
                f"'n_bins'={self.n_bins!r} and 'n_knots'={self.n_knots!r} disagree. Set only 'output_dim'.",
            )
        (legacy_value,) = legacy_values
        legacy_name = "n_bins" if self.n_bins is not None else "n_knots"
        return _resolve_legacy_alias(legacy_name, legacy_value, "output_dim", self.output_dim)

    def _resolve_target_aware(self) -> bool | None:
        """Resolve the decision-tree flags into `target_aware`."""
        legacy_values = {v for v in (self.use_decision_tree_bins, self.use_decision_tree_knots) if v is not None}
        if not legacy_values:
            return self.target_aware
        if len(legacy_values) > 1:
            raise incompatible_params_error(
                "PreprocessingConfig",
                f"'use_decision_tree_bins'={self.use_decision_tree_bins!r} and "
                f"'use_decision_tree_knots'={self.use_decision_tree_knots!r} disagree; there is no "
                "unambiguous 'target_aware' equivalent. Set only 'target_aware' instead.",
            )
        (legacy_value,) = legacy_values
        legacy_name = "use_decision_tree_bins" if self.use_decision_tree_bins is not None else "use_decision_tree_knots"
        return _resolve_legacy_alias(legacy_name, legacy_value, "target_aware", self.target_aware)

    def _resolve_placement_strategy(self) -> str | None:
        """Resolve `binning_strategy`/`knots_strategy` into `placement_strategy`."""
        legacy_values = {v for v in (self.binning_strategy, self.knots_strategy) if v is not None}
        if not legacy_values:
            return self.placement_strategy
        if len(legacy_values) > 1:
            raise incompatible_params_error(
                "PreprocessingConfig",
                f"'binning_strategy'={self.binning_strategy!r} and 'knots_strategy'={self.knots_strategy!r} "
                "disagree. Set only 'placement_strategy'.",
            )
        (legacy_value,) = legacy_values
        legacy_name = "binning_strategy" if self.binning_strategy is not None else "knots_strategy"
        if legacy_value not in _VALID_PLACEMENT_STRATEGY:
            raise incompatible_params_error(
                "PreprocessingConfig",
                f"'{legacy_name}'={legacy_value!r} has no supported 'placement_strategy' equivalent. "
                f"Use 'placement_strategy' with one of "
                f"{sorted(x for x in _VALID_PLACEMENT_STRATEGY if x is not None)}.",
            )
        return _resolve_legacy_alias(legacy_name, legacy_value, "placement_strategy", self.placement_strategy)

    def to_preprocessor_kwargs(self) -> dict:
        """Return canonical kwargs for ``pretab.Preprocessor(**...)``.

        Legacy field names are resolved to their canonical PreTab 1.0
        equivalents in ``__post_init__``; only canonical names are ever
        returned here, since PreTab 1.0 no longer accepts the legacy ones.

        Fields changed after construction, through ``set_params`` (e.g. the
        ``preprocessing_config__*`` parameters of a scikit-learn search) or by
        direct attribute assignment, are validated and resolved again first,
        so the returned kwargs always reflect the current field values.

        Returns
        -------
        dict
            Mapping of canonical PreTab field name → value for every resolved
            field that is not ``None``.
        """
        if self._field_values() != getattr(self, "_resolved_from", None):
            self.__post_init__()
        kwargs = {
            "numerical_method": self._resolved_numerical_method,
            "categorical_method": self._resolved_categorical_method,
            "output_dim": self._resolved_output_dim,
            "target_aware": self._resolved_target_aware,
            "placement_strategy": self._resolved_placement_strategy,
            "scaling": self._resolved_scaling,
            "feature_preprocessing": self.feature_preprocessing,
            "task": self.task,
            "cat_cutoff": self.cat_cutoff,
            "treat_all_integers_as_numerical": self.treat_all_integers_as_numerical,
            "degree": self.degree,
            "preset": self.preset,
        }
        return {k: v for k, v in kwargs.items() if v is not None}


@dataclass
class TrainerConfig(BaseEstimator):
    """Configuration for training loop, optimizer, and runtime execution.

    These settings are entirely separate from model architecture.  They control
    *how* a model is trained and executed, not *what* the model is.

    Parameters
    ----------
    max_epochs : int, default=100
        Maximum number of training epochs.
    batch_size : int, default=128
        Number of samples per gradient update.
    val_size : float, default=0.2
        Fraction of the training data held out for validation when no explicit
        validation set is provided.
    shuffle : bool, default=True
        Whether to shuffle training data before each epoch.
    stratify : bool, default=True
        Whether to stratify the validation split on ``y`` for classification
        tasks, so the train and validation sets keep the same class
        proportions. Has no effect on regression, where a continuous target
        cannot be stratified. Set to ``False`` to draw a purely random split.
    patience : int, default=15
        Number of epochs with no improvement on ``monitor`` before early stopping
        is triggered.
    monitor : str, default="val_loss"
        Metric name to monitor for early stopping and checkpoint selection.
    mode : str, default="min"
        Whether the monitored metric should be minimised (``"min"``) or
        maximised (``"max"``).
    lr : float, default=1e-4
        Learning rate for the optimizer.
    lr_patience : int, default=10
        Number of epochs with no improvement before the learning rate is reduced
        by ``lr_factor``.
    lr_factor : float, default=0.1
        Multiplicative factor applied to the learning rate when patience is
        exceeded.
    weight_decay : float, default=1e-6
        L2 regularisation coefficient (weight decay) for the optimizer.
        Ignored, with a ``ConfigWarning``, by optimizers that have no
        ``weight_decay`` argument (``LBFGS``, ``Rprop``, ``SparseAdam``).
    optimizer_type : str, default="Adam"
        Optimizer class name.  Must be a valid ``torch.optim`` class name or a
        name registered in the project's optimizer registry.
    optimizer_kwargs : dict or None, default=None
        Extra keyword arguments forwarded to the optimizer constructor.
    scheduler_type : str or None, default="ReduceLROnPlateau"
        LR-scheduler class name (case-insensitive), or ``None`` / ``"none"`` to
        disable the scheduler entirely.
    scheduler_kwargs : dict or None, default=None
        Extra keyword arguments forwarded to the scheduler constructor.
        ``factor`` and ``patience`` are synthesised from ``lr_factor`` and
        ``lr_patience`` for ``ReduceLROnPlateau`` when absent here.
        An explicit ``mode`` overrides the effective general direction for
        the plateau scheduler only.
    scheduler_monitor : str or None, default=None
        Metric name for a plateau scheduler to monitor. When ``None``, use
        the effective general monitor, including an explicit ``fit(monitor=...)``
        override. An explicit value affects only the scheduler.
    scheduler_interval : str, default="epoch"
        Lightning scheduling granularity: ``"epoch"`` or ``"step"``.
    scheduler_frequency : int, default=1
        How often the scheduler steps at the given interval.
        For validation plateau monitors, this must be a multiple of the
        trainer's positive integer ``check_val_every_n_epoch``.
    no_weight_decay_for_bias_and_norm : bool, default=False
        When ``True``, bias vectors and normalisation-layer scale/shift
        parameters receive zero weight decay.  Recommended for transformer-
        style models with ``LayerNorm``.
    checkpoint_path : str, default="model_checkpoints"
        Directory where PyTorch Lightning model checkpoints are saved.
    """

    max_epochs: int = 100
    batch_size: int = 128
    val_size: float = 0.2
    shuffle: bool = True
    stratify: bool = True
    patience: int = 15
    monitor: str = "val_loss"
    mode: str = "min"
    lr: float = 1e-4
    lr_patience: int = 10
    lr_factor: float = 0.1
    weight_decay: float = 1e-6
    optimizer_type: str = "Adam"
    optimizer_kwargs: dict | None = None
    scheduler_type: str | None = "ReduceLROnPlateau"
    scheduler_kwargs: dict | None = None
    scheduler_monitor: str | None = None
    scheduler_interval: str = "epoch"
    scheduler_frequency: int = 1
    no_weight_decay_for_bias_and_norm: bool = False
    checkpoint_path: str = "model_checkpoints"

    def __post_init__(self) -> None:  # type: ignore[override]
        if self.max_epochs < 1:
            raise invalid_param_error("TrainerConfig", "max_epochs", self.max_epochs, "must be >= 1")
        if self.batch_size < 1:
            raise invalid_param_error("TrainerConfig", "batch_size", self.batch_size, "must be >= 1")
        if self.lr <= 0:
            raise invalid_param_error("TrainerConfig", "lr", self.lr, "must be > 0")
        if self.weight_decay < 0:
            raise invalid_param_error("TrainerConfig", "weight_decay", self.weight_decay, "must be >= 0")
        if not (0.0 < self.val_size < 1.0):
            raise invalid_param_error(
                "TrainerConfig",
                "val_size",
                self.val_size,
                "must be in the open interval (0, 1)",
            )
        if self.mode not in _VALID_MONITOR_MODE:
            raise invalid_param_error(
                "TrainerConfig",
                "mode",
                self.mode,
                "must be 'min' or 'max'",
                ["min", "max"],
            )
        if self.lr_patience < 1:
            raise invalid_param_error("TrainerConfig", "lr_patience", self.lr_patience, "must be >= 1")
        if not (0.0 < self.lr_factor < 1.0):
            raise invalid_param_error(
                "TrainerConfig",
                "lr_factor",
                self.lr_factor,
                "must be in the open interval (0, 1)",
            )
        if self.patience >= self.max_epochs:
            warn_config(
                f"TrainerConfig: patience={self.patience} >= "
                f"max_epochs={self.max_epochs}. "
                "Early stopping will never trigger before training ends. "
                "Consider reducing patience or increasing max_epochs.",
                stacklevel=3,
            )
        if self.lr_patience >= self.max_epochs:
            warn_config(
                f"TrainerConfig: lr_patience={self.lr_patience} >= "
                f"max_epochs={self.max_epochs}. "
                "The learning rate scheduler will never reduce the LR before training ends. "
                "Consider reducing lr_patience or increasing max_epochs.",
                stacklevel=3,
            )
        if self.scheduler_interval not in {"epoch", "step"}:
            raise invalid_param_error(
                "TrainerConfig",
                "scheduler_interval",
                self.scheduler_interval,
                "must be 'epoch' or 'step'",
                ["epoch", "step"],
            )
        if self.scheduler_frequency < 1:
            raise invalid_param_error(
                "TrainerConfig",
                "scheduler_frequency",
                self.scheduler_frequency,
                "must be >= 1",
            )
