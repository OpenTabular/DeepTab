"""Serialization helpers for model weights and fitted estimator artifacts."""

from __future__ import annotations

import copy
import platform
import warnings
from dataclasses import fields, is_dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
import torch

from deeptab.core.exceptions import device_unavailable_error, invalid_device_error

RECOMMENDED_EXTENSION = ".deeptab"
ARTIFACT_FORMAT_VERSION = 3
RETRIEVAL_STATE_VERSION = 1


def _warn_extension(path: str) -> None:
    """Emit a warning when *path* does not use the recommended ``.deeptab`` extension.

    This is a soft advisory only — any path is still accepted.

    Parameters
    ----------
    path : str
        The file path passed to :meth:`save` or :meth:`load`.
    """
    if not str(path).endswith(RECOMMENDED_EXTENSION):
        warnings.warn(
            f"DeepTab artifacts should use the '{RECOMMENDED_EXTENSION}' extension "
            f"(e.g. 'model.deeptab'). "
            f"Got: '{path}'. "
            f"The file will still be saved/loaded correctly, but using '{RECOMMENDED_EXTENSION}' "
            "makes the artifact type unambiguous and future-proof.",
            UserWarning,
            stacklevel=3,
        )


def save_state_dict(model: torch.nn.Module, path: str) -> None:
    """Save a module state dict to disk."""
    torch.save(model.state_dict(), path)


def load_state_dict(model: torch.nn.Module, path: str, device: str | torch.device = "cpu") -> torch.nn.Module:
    """Load a module state dict and move the module to ``device``."""
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    return model


INFERENCE_DEVICES = ("cpu", "cuda", "mps", "auto")


def _device_is_available(device: str) -> bool:
    """Check whether *device* (a concrete, non-"auto" device name) can be used."""
    if device == "cpu":
        return True
    if device == "cuda":
        return torch.cuda.is_available()
    if device == "mps":
        return torch.backends.mps.is_available()
    return False


def resolve_inference_accelerator(device: str) -> tuple[str, int, str]:
    """Translate a ``load()``/``InferenceModel`` ``device`` argument into the
    values needed to safely reconstruct a model on the loading machine.

    A model reloaded from disk must not silently inherit whatever hardware happens
    to be visible on the loading machine: the trainer created during
    :meth:`load` is used for every subsequent ``predict()`` call, so an unpinned
    ``accelerator="auto"`` with a multi-GPU host can start distributed inference
    the caller never asked for. ``devices`` is therefore always pinned to a single
    device, even for ``"auto"``, since automatic selection only chooses which
    accelerator type to use, never how many devices.

    Parameters
    ----------
    device : {"cpu", "cuda", "mps", "auto"}
        Requested inference device.

    Returns
    -------
    tuple[str, int, str]
        ``(accelerator, devices, map_location)``: ``accelerator``/``devices`` are
        ready to pass to ``lightning.Trainer``; ``map_location`` is the concrete
        device name to pass to ``torch.load`` so weights saved on one device (e.g.
        a training GPU) can always be deserialized safely, regardless of what
        hardware the saved artifact was produced on.

    Raises
    ------
    InvalidDeviceError
        If *device* is not one of the supported values.
    DeviceUnavailableError
        If a concrete device (``"cuda"``/``"mps"``) is requested but not available
        on this machine.
    """
    if device not in INFERENCE_DEVICES:
        raise invalid_device_error(device, INFERENCE_DEVICES)
    if device == "auto":
        map_location = next((candidate for candidate in ("cuda", "mps") if _device_is_available(candidate)), "cpu")
        return "auto", 1, map_location
    if not _device_is_available(device):
        raise device_unavailable_error(device)
    return device, 1, device


def collect_version_metadata() -> dict[str, Any]:
    """Collect package versions that are useful when debugging saved artifacts."""
    packages = {
        "deeptab": "deeptab",
        "torch": "torch",
        "lightning": "lightning",
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit-learn": "scikit-learn",
        "pretab": "pretab",
        "torchmetrics": "torchmetrics",
        "scipy": "scipy",
    }
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _package_version(distribution) for name, distribution in packages.items()},
    }


def build_artifact_metadata(
    *,
    estimator: Any,
    model_class: type,
    config: Any,
    data_module: Any,
    preprocessor: Any,
    preprocessor_kwargs: dict[str, Any] | None,
    task: str,
    regression: bool,
    lss: bool,
    family: str | None,
    num_classes: int | None,
    classes_: Any = None,
) -> dict[str, Any]:
    """Build the standard metadata block stored with fitted estimators."""
    feature_schema = build_feature_schema_metadata(data_module)
    return {
        "format_version": ARTIFACT_FORMAT_VERSION,
        "architecture": build_architecture_metadata(model_class=model_class, config=config, estimator=estimator),
        "feature_schema": _simplify(feature_schema),
        "preprocessing": build_preprocessing_metadata(
            preprocessor, preprocessor_kwargs, feature_info=feature_schema.get("feature_info")
        ),
        "task": build_task_metadata(
            task=task,
            regression=regression,
            lss=lss,
            family=family,
            num_classes=num_classes,
            classes_=classes_,
        ),
        "versions": collect_version_metadata(),
    }


def build_architecture_metadata(*, model_class: type, config: Any, estimator: Any = None) -> dict[str, Any]:
    """Describe the architecture from central registry/config state."""
    architecture_name = model_class.__name__
    metadata = {
        "name": architecture_name,
        "class_name": architecture_name,
        "module": model_class.__module__,
        "registry": None,
        "config_class": type(config).__name__ if config is not None else None,
        "config_module": type(config).__module__ if config is not None else None,
        "config": _simplify(config),
    }

    try:
        from deeptab.core.registry import MODEL_REGISTRY

        registry_info = MODEL_REGISTRY.get(architecture_name)
        if registry_info is not None:
            metadata["registry"] = {
                "name": registry_info.name,
                "status": registry_info.status,
                "import_path": registry_info.import_path,
            }
    except Exception:
        metadata["registry"] = None

    if estimator is not None:
        metadata["estimator_class"] = type(estimator).__name__
        metadata["estimator_module"] = type(estimator).__module__
    return metadata


def build_feature_schema_metadata(data_module: Any) -> dict[str, Any]:
    """Serialize feature order, groups, and preprocessing-derived schema."""
    num_info = getattr(data_module, "num_feature_info", None) or {}
    cat_info = getattr(data_module, "cat_feature_info", None) or {}
    emb_info = getattr(data_module, "embedding_feature_info", None) or {}
    input_columns = getattr(data_module, "input_columns_", None)

    schema = getattr(data_module, "schema", None)
    schema_dict = schema.to_dict() if schema is not None and hasattr(schema, "to_dict") else None

    return {
        "column_order": _simplify(input_columns),
        "feature_groups": {
            "numerical": _simplify(list(num_info.keys())),
            "categorical": _simplify(list(cat_info.keys())),
            "embedding": _simplify(list(emb_info.keys())),
        },
        "feature_info": {
            "num": _simplify(num_info),
            "cat": _simplify(cat_info),
            "emb": _simplify(emb_info),
        },
        "schema": schema_dict,
    }


def build_preprocessing_metadata(
    preprocessor: Any,
    preprocessor_kwargs: dict[str, Any] | None = None,
    feature_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe the fitted preprocessing object stored in the artifact."""
    spec, fingerprint = _resolve_preprocessor_spec_and_fingerprint(preprocessor)
    return {
        "class_name": type(preprocessor).__name__ if preprocessor is not None else None,
        "module": type(preprocessor).__module__ if preprocessor is not None else None,
        "kwargs": _simplify(preprocessor_kwargs or {}),
        "fitted_state_persisted": preprocessor is not None,
        "spec": spec,
        "fingerprint": fingerprint,
        "feature_widths": _resolve_feature_widths(feature_info),
    }


def _resolve_preprocessor_spec_and_fingerprint(preprocessor: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Best-effort ``to_spec()``/``fingerprint_`` snapshot for diagnostics and future migration tooling.

    Looked up defensively (not every object stored as ``preprocessor`` is a fitted
    PreTab ``Preprocessor``, e.g. in tests) so an artifact still saves successfully
    either way; this does not change how the preprocessor itself is restored on load.
    """
    if preprocessor is None:
        return None, None
    spec = None
    to_spec = getattr(preprocessor, "to_spec", None)
    if callable(to_spec):
        try:
            spec = _simplify(to_spec())
        except Exception:
            spec = None
    try:
        fingerprint = getattr(preprocessor, "fingerprint_", None)
    except Exception:
        fingerprint = None
    return spec, fingerprint


def _resolve_feature_widths(feature_info: dict[str, Any] | None) -> dict[str, Any]:
    """Flatten the num/cat/emb feature-info groups into ``{feature_name: output_width}``."""
    widths: dict[str, Any] = {}
    if not feature_info:
        return widths
    for group in ("num", "cat", "emb"):
        for name, info in (feature_info.get(group) or {}).items():
            if isinstance(info, dict) and "dimension" in info:
                widths[name] = info["dimension"]
    return widths


def build_task_metadata(
    *,
    task: str,
    regression: bool,
    lss: bool,
    family: str | None,
    num_classes: int | None,
    classes_: Any = None,
) -> dict[str, Any]:
    """Describe target/task semantics persisted with an estimator."""
    return {
        "task": task,
        "regression": regression,
        "lss": lss,
        "family": family,
        "num_classes": num_classes,
        "classes_": _simplify(classes_),
    }


_PREPROCESSOR_ARG_NAMES: list[str] = [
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


def build_retrieval_state(task_model: Any, feature_schema: dict[str, Any]) -> dict[str, Any] | None:
    """Snapshot candidate inputs and targets without device or trainer references."""
    if not hasattr(task_model.estimator, "predict_with_candidates"):
        return None
    if task_model.train_features is None or task_model.train_targets is None:
        raise ValueError("Retrieval candidate bank is missing. Refit with the original training data before saving.")
    return {
        "version": RETRIEVAL_STATE_VERSION,
        "features": tuple(
            [feature.detach().cpu().clone() for feature in group] if group is not None else None
            for group in task_model.train_features
        ),
        "targets": task_model.train_targets.detach().cpu().clone(),
        "row_count": len(task_model.train_targets),
        "feature_schema": feature_schema,
        "feature_dtypes": tuple(
            [str(feature.dtype) for feature in group] if group is not None else None
            for group in task_model.train_features
        ),
        "target_dtype": str(task_model.train_targets.dtype),
    }


def _validate_retrieval_state(state: Any, bundle: dict[str, Any]) -> dict[str, Any]:
    if (
        not isinstance(state, dict)
        or type(state.get("version")) is not int
        or state["version"] != RETRIEVAL_STATE_VERSION
    ):
        raise ValueError(
            "Retrieval candidate bank is missing or unsupported. Refit with the original training data and save a new artifact."
        )
    schema = bundle.get("feature_schema")
    if not isinstance(schema, dict) or state.get("feature_schema") != schema:
        raise ValueError("Retrieval candidate bank schema does not match the artifact schema.")
    task_info = bundle.get("task_info")
    if not isinstance(task_info, dict) or state.get("task_info") != _simplify(task_info):
        raise ValueError("Retrieval candidate bank task mapping does not match the artifact.")
    for name in ("regression", "lss", "family", "num_classes", "classes_"):
        if task_info.get(name) != _simplify(bundle.get(name)):
            raise ValueError("Retrieval candidate bank class mapping or task configuration is incompatible.")
    information = schema.get("feature_info")
    if not isinstance(information, dict) or information != _simplify(bundle.get("feature_info")):
        raise ValueError("Retrieval candidate bank feature information is incompatible with the model.")
    rows = state.get("row_count")
    targets = state.get("targets")
    if type(rows) is not int or rows < 1:
        raise ValueError("Retrieval candidate bank row_count must be a positive integer.")
    if (
        not isinstance(targets, torch.Tensor)
        or targets.layout != torch.strided
        or targets.ndim not in {1, 2}
        or targets.shape[0] != rows
    ):
        raise ValueError("Retrieval candidate bank targets must align with its rows.")
    if (
        targets.device.type not in {"cpu", "cuda", "mps"}
        or targets.dtype == torch.bool
        or targets.is_complex()
        or str(targets.dtype) != state.get("target_dtype")
        or not torch.isfinite(targets).all()
    ):
        raise ValueError("Retrieval candidate bank target dtype or values are invalid.")
    if not bundle.get("regression", True):
        classes = bundle.get("classes_")
        if (
            classes is None
            or targets.numel() != rows
            or not torch.equal(targets, targets.round())
            or (targets < 0).any()
            or (targets >= len(classes)).any()
        ):
            raise ValueError("Retrieval candidate bank targets do not match the encoded classifier labels.")
        expected_dtype = torch.int64 if len(classes) > 2 else torch.float32
        expected_shape = (rows,) if len(classes) > 2 else (rows, 1)
    else:
        expected_dtype = torch.float32
        expected_shape = (
            rows,
            bundle["num_classes"] if bundle.get("lss") and bundle.get("family") == "dirichlet" else 1,
        )
    if targets.dtype != expected_dtype or tuple(targets.shape) != expected_shape:
        raise ValueError("Retrieval candidate bank target dtype or width does not match the task.")
    features = state.get("features")
    dtypes = state.get("feature_dtypes")
    if (
        not isinstance(features, (tuple, list))
        or len(features) != 3
        or not isinstance(dtypes, (tuple, list))
        or len(dtypes) != 3
    ):
        raise ValueError("Retrieval candidate bank must contain three ordered feature groups and their dtypes.")
    for group, declared_dtypes, name in zip(features, dtypes, ("num", "cat", "emb"), strict=True):
        expected = information.get(name)
        if not isinstance(expected, dict):
            raise ValueError("Retrieval candidate bank feature schema is invalid.")
        if group is None:
            if expected or name != "emb" or declared_dtypes is not None:
                raise ValueError("Retrieval candidate bank is missing a required feature group.")
            continue
        if (
            not isinstance(group, (tuple, list))
            or len(group) != len(expected)
            or not isinstance(declared_dtypes, (tuple, list))
            or len(declared_dtypes) != len(group)
        ):
            raise ValueError("Retrieval candidate bank feature group counts do not match the schema.")
        for feature, dtype, description in zip(group, declared_dtypes, expected.values(), strict=True):
            if (
                not isinstance(description, dict)
                or type(description.get("dimension")) is not int
                or description["dimension"] < 1
            ):
                raise ValueError("Retrieval candidate bank feature dimensions in the schema are invalid.")
            if (
                not isinstance(feature, torch.Tensor)
                or feature.layout != torch.strided
                or feature.ndim != 2
                or feature.shape[0] != rows
                or feature.shape[1] != description.get("dimension")
            ):
                raise ValueError(
                    "Retrieval candidate bank feature dimensions or row alignment do not match the schema."
                )
            expected_dtype = (
                torch.float32
                if name != "cat"
                or any(value in description.get("preprocessing", "") for value in ("onehot", "pretrained"))
                else torch.int64
            )
            if (
                feature.device.type not in {"cpu", "cuda", "mps"}
                or feature.dtype != expected_dtype
                or str(feature.dtype) != dtype
                or not torch.isfinite(feature).all()
            ):
                raise ValueError("Retrieval candidate bank feature dtype or values are invalid.")
    return state


def restore_retrieval_state(task_model: Any, bundle: dict[str, Any]) -> None:
    """Restore the required candidate bank before exposing a loaded estimator."""
    if not hasattr(task_model.estimator, "predict_with_candidates"):
        return
    state = _validate_retrieval_state(bundle.get("retrieval_state"), bundle)
    task_model.train_features = tuple(
        [feature.detach().to(task_model.device).clone() for feature in group] if group is not None else None
        for group in state["features"]
    )
    task_model.train_targets = state["targets"].detach().to(task_model.device).clone()


def build_save_bundle(
    estimator: Any,
    *,
    lss: bool,
    family: str | None,
) -> dict[str, Any]:
    """Build the complete save bundle for a fitted estimator.

    This is the single source of truth for what gets written to disk by
    :meth:`~deeptab.models.base.SklearnBase.save` and
    :meth:`~deeptab.models.lss_base.SklearnBaseLSS.save`.  Both the standard
    estimator base and the LSS base delegate to this function, ensuring a
    consistent artifact structure across all model variants.

    Parameters
    ----------
    estimator : fitted estimator
        The estimator whose state should be serialized.  Must have
        ``is_fitted_`` set to ``True`` and a non-``None`` ``task_model``.
    lss : bool
        Whether the estimator is a distributional (LSS) model.
    family : str or None
        Distribution family name for LSS models; ``None`` otherwise.

    Returns
    -------
    bundle : dict
        A plain dictionary ready to be passed to ``torch.save(bundle, path)``.

    Raises
    ------
    ValueError
        If the estimator has not been fitted.
    RuntimeError
        If ``task_model`` is unexpectedly ``None`` after fitting.

    Notes
    -----
    The bundle always contains the following top-level keys:

    * ``_class`` — the Python class of the estimator (used to reconstruct
      the object on load).
    * ``artifact_metadata`` — the full structured metadata block produced by
      :func:`build_artifact_metadata`, including architecture, feature schema,
      preprocessing, task, and version information.
    * ``task_model_state_dict`` — the Lightning module weights.
    * ``network_config`` — the model config the network was built with, which
      ``load()`` rebuilds it from. ``config`` holds the estimator's current
      config, which :meth:`set_params` may have changed after ``fit()``.
    * ``loss_fct`` — the fitted loss module (or ``None`` for LSS models, whose
      loss is derived from ``family``), so the exact loss the model was
      trained with (including any class weights) is restored on load instead
      of being re-derived from ``num_classes``.
    * ``preprocessor`` — the fitted preprocessing object.
    * ``feature_info`` — numerical, categorical, and embedding feature dicts.
    * ``classes_``, ``n_features_in_``, ``feature_names_in_`` — sklearn-style
      fitted attributes.
    * ``architecture_state``: extra constructor kwargs needed to rebuild an
      architecture that randomizes part of its own shape at construction
      time (e.g. NDTF's per-tree depth), or ``None`` for architectures that
      don't define :meth:`get_architecture_state`.
        * ``retrieval_state``: a separately versioned CPU snapshot of required
            transformed candidate feature groups and targets, with row count, schema,
            dtype declarations, task configuration and class mapping; ``None`` for
            models that do not use candidates. Runtime search indexes are rebuilt
            from candidate inputs rather than serialized.

    Examples
    --------
    This function is used internally by ``save()``; typical users should call
    ``model.save(path)`` directly rather than using this helper:

    >>> model = MLPClassifier()
    >>> model.fit(X_train, y_train)
    >>> model.save("my_model.pt")           # internally calls build_save_bundle
    >>> loaded = MLPClassifier.load("my_model.pt")
    """
    if not getattr(estimator, "is_fitted_", False):
        raise ValueError("Model must be fitted before saving.")
    if estimator._task_model is None:
        raise RuntimeError("_task_model is unexpectedly None after fitting.")

    if lss:
        task = (
            "classification"
            if getattr(estimator, "family_name", None) == "categorical"
            else "distributional_regression"
        )
    else:
        task = "regression" if estimator._data_module.regression else "classification"

    # set_params() may already have swapped estimator._preprocessor for an
    # unfitted one configured for the next fit(); the artifact needs the
    # preprocessor the data module was actually fitted with.
    fitted_preprocessor = getattr(estimator._data_module, "preprocessor", None)
    if fitted_preprocessor is None:
        fitted_preprocessor = estimator._preprocessor
    # Likewise, set_params() may have changed the model config or preprocessing
    # settings since the network was built. The weights and the metadata need
    # the values the network was built with; the estimator's own parameters
    # are saved below as they are, for get_params(), clone() and refitting.
    network_config = getattr(estimator, "_built_config", None)
    if network_config is None:
        network_config = estimator.config
    network_preprocessor_kwargs = getattr(estimator, "_built_preprocessor_kwargs", None)
    if network_preprocessor_kwargs is None:
        network_preprocessor_kwargs = getattr(estimator, "_preprocessor_kwargs", {})

    artifact_metadata = build_artifact_metadata(
        estimator=estimator,
        model_class=type(estimator._estimator),
        config=network_config,
        data_module=estimator._data_module,
        preprocessor=fitted_preprocessor,
        preprocessor_kwargs=network_preprocessor_kwargs,
        task=task,
        regression=estimator._data_module.regression,
        lss=lss,
        family=family,
        num_classes=estimator._task_model.num_classes,
        classes_=getattr(estimator, "classes_", None),
    )
    feature_schema = artifact_metadata["feature_schema"]
    distributional_kwargs = getattr(estimator, "distributional_kwargs_", {}) if lss else {}
    if lss:
        artifact_metadata["task"]["distributional_kwargs"] = _simplify(distributional_kwargs)

    get_architecture_state = getattr(estimator._estimator, "get_architecture_state", None)
    architecture_state = get_architecture_state() if callable(get_architecture_state) else None

    retrieval_state = build_retrieval_state(estimator._task_model, feature_schema)
    bundle = {
        "_class": type(estimator),
        "config": estimator.config,
        "network_config": network_config,
        "config_kwargs": estimator._config_kwargs,
        "model_config": estimator.model_config,
        "preprocessing_config": estimator.preprocessing_config,
        "trainer_config": estimator.trainer_config,
        "random_state": estimator.random_state,
        "preprocessor_kwargs": getattr(estimator, "_preprocessor_kwargs", {}),
        "preprocessor": fitted_preprocessor,
        "feature_info": {
            "num": estimator._data_module.num_feature_info,
            "cat": estimator._data_module.cat_feature_info,
            "emb": estimator._data_module.embedding_feature_info,
        },
        "batch_size": estimator._data_module.batch_size,
        "regression": estimator._data_module.regression,
        "model_class": type(estimator._estimator),
        "num_classes": estimator._task_model.num_classes,
        "lss": lss,
        "family": family,
        "distributional_kwargs": distributional_kwargs,
        "optimizer_type": estimator._optimizer_type,
        "optimizer_kwargs": estimator._optimizer_kwargs,
        "lr": estimator._task_model.lr,
        "lr_patience": estimator._task_model.lr_patience,
        "lr_factor": estimator._task_model.lr_factor,
        "weight_decay": estimator._task_model.weight_decay,
        "loss_fct": estimator._task_model.loss_fct,
        "task_model_state_dict": estimator._task_model.state_dict(),
        "retrieval_state": retrieval_state,
        "artifact_metadata": artifact_metadata,
        "architecture_metadata": artifact_metadata["architecture"],
        "feature_schema": feature_schema,
        "input_columns": feature_schema["column_order"],
        "preprocessing_metadata": artifact_metadata["preprocessing"],
        "task_info": artifact_metadata["task"],
        "classes_": getattr(estimator, "classes_", None),
        "n_features_in_": getattr(estimator, "n_features_in_", None),
        "feature_names_in_": getattr(estimator, "feature_names_in_", None),
        "versions": artifact_metadata["versions"],
        "architecture_state": architecture_state,
    }
    if retrieval_state is not None:
        retrieval_state["task_info"] = _simplify(artifact_metadata["task"])
        _validate_retrieval_state(retrieval_state, bundle)
    return bundle


def restore_base_state(obj: Any, bundle: dict[str, Any]) -> None:
    """Restore the common estimator state from a loaded bundle.

    Called by both :meth:`~deeptab.models.base.SklearnBase.load` and
    :meth:`~deeptab.models.lss_base.SklearnBaseLSS.load` to set all fields
    that are identical between the two base classes, keeping load logic
    in one place.

    Parameters
    ----------
    obj : estimator instance
        A freshly allocated (``__new__``) estimator object to populate.
    bundle : dict
        The bundle dictionary loaded from disk via ``torch.load``.

    Notes
    -----
    This function sets:

    * Core config and preprocessor state (``config``, ``preprocessor``,
      ``preprocessor_kwargs``, ``optimizer_type``, ``optimizer_kwargs``).
    * The config and preprocessor kwargs the saved network was built with
      (``network_config``; artifacts without it fall back to ``config``).
    * Fitted-state flags (``built``, ``is_fitted_``).
    * Config API attributes (``model_config``, ``preprocessing_config``,
      ``trainer_config``, ``random_state``).
    * The canonical ``preprocessor_arg_names`` list.

    It does **not** reconstruct the ``data_module``, ``task_model``, or
    ``trainer`` — those require task-specific wiring handled by each
    ``load()`` classmethod.
    """
    from deeptab.configs.core import PreprocessingConfig, TrainerConfig

    obj.config = bundle["config"]
    obj._config_kwargs = bundle["config_kwargs"]
    obj._preprocessor_kwargs = bundle.get("preprocessor_kwargs", {})
    obj._preprocessor = bundle["preprocessor"]
    obj._optimizer_type = bundle["optimizer_type"]
    obj._optimizer_kwargs = bundle["optimizer_kwargs"]
    obj._built = True
    obj.is_fitted_ = True
    obj._is_pretrained = False
    obj._best_model_path = None
    obj.model_config = bundle.get("model_config", bundle["config"])
    if "preprocessing_config" in bundle:
        obj.preprocessing_config = bundle["preprocessing_config"]
    else:
        preprocessing_fields = {field.name for field in fields(PreprocessingConfig)}
        obj.preprocessing_config = PreprocessingConfig(
            **{key: value for key, value in obj._preprocessor_kwargs.items() if key in preprocessing_fields}
        )
    if "trainer_config" in bundle:
        obj.trainer_config = bundle["trainer_config"]
    else:
        trainer_fields = {field.name for field in fields(TrainerConfig)}
        trainer_kwargs = {key: value for key, value in bundle.items() if key in trainer_fields}
        trainer_kwargs["optimizer_kwargs"] = bundle["optimizer_kwargs"]
        obj.trainer_config = TrainerConfig(**trainer_kwargs)
    obj.random_state = bundle.get("random_state")
    obj._preprocessor_arg_names = list(_PREPROCESSOR_ARG_NAMES)
    # What the loaded network was built from, so saving it again describes it.
    # It must be an object of its own: set_params() changes obj.config in place.
    # An artifact written before network_config existed was built from its
    # config, as was one whose estimator kept no record of its own.
    network_config = bundle.get("network_config")
    if network_config is None or network_config is bundle["config"]:
        network_config = copy.deepcopy(bundle["config"])
    obj._built_config = network_config
    # An empty dict is a valid record (a default preprocessor), so only a
    # missing one falls back to the estimator's current parameters.
    fitted_kwargs = (bundle.get("preprocessing_metadata") or {}).get("kwargs")
    obj._built_preprocessor_kwargs = dict(obj._preprocessor_kwargs if fitted_kwargs is None else fitted_kwargs)


def restore_loaded_metadata(obj: Any, bundle: dict[str, Any]) -> None:
    """Attach metadata fields to an estimator restored from a saved artifact.

    Called as the final step of every ``load()`` classmethod. Populates all
    sklearn-style fitted attributes and the richer metadata fields that make
    loaded models introspectable without needing to re-fit.

    Parameters
    ----------
    obj : estimator instance
        The partially reconstructed estimator (weights and data module already
        set) to attach metadata to.
    bundle : dict
        The bundle dictionary loaded from disk via ``torch.load``.

    Notes
    -----
    After this function runs, the following attributes are available on *obj*:

    * ``artifact_metadata_`` — the full structured metadata block (architecture,
      feature schema, preprocessing, task, versions).
    * ``architecture_metadata_`` — architecture name, config class, registry info.
    * ``feature_schema_`` — column order, feature groups, and per-feature info.
    * ``preprocessing_metadata_`` — preprocessor class, kwargs, and fitted state flag.
    * ``task_info_`` — task type, regression flag, LSS flag, family, num_classes,
      and ``classes_`` for classification tasks.
    * ``versions_`` — Python, platform, and package version snapshot at save time.
    * ``classes_`` — numpy array of class labels (classification only; ``None`` otherwise).
    * ``input_columns_`` — ordered list of feature column names seen during fit.
    * ``n_features_in_`` — number of features the model was trained on.
    * ``feature_names_in_`` — numpy array of feature names (when all columns are strings).

    Examples
    --------
    Inspect a loaded model's metadata without re-fitting:

    >>> loaded = MLPClassifier.load("my_model.pt")

    Check task and class information:

    >>> loaded.task_info_["task"]
    'classification'
    >>> loaded.classes_
    array([0, 1, 2])

    Verify the feature schema matches your inference data:

    >>> loaded.input_columns_
    ['age', 'income', 'score']
    >>> loaded.n_features_in_
    3

    Inspect the version snapshot from when the model was saved:

    >>> loaded.versions_["packages"]["torch"]
    '2.7.0'
    >>> loaded.versions_["python"]
    '3.11.9'

    Check the architecture that was saved:

    >>> loaded.architecture_metadata_["name"]
    'MLP'
    >>> loaded.architecture_metadata_["config_class"]
    'MLPConfig'
    """
    artifact_metadata = bundle.get("artifact_metadata", {})
    task_info = bundle.get("task_info") or artifact_metadata.get("task", {})
    feature_schema = bundle.get("feature_schema") or artifact_metadata.get("feature_schema")

    obj.artifact_metadata_ = artifact_metadata
    obj.architecture_metadata_ = bundle.get("architecture_metadata") or artifact_metadata.get("architecture")
    obj.feature_schema_ = feature_schema
    obj.preprocessing_metadata_ = bundle.get("preprocessing_metadata") or artifact_metadata.get("preprocessing")
    obj.task_info_ = task_info
    obj.versions_ = bundle.get("versions") or artifact_metadata.get("versions")
    classes = bundle.get("classes_", task_info.get("classes_") if isinstance(task_info, dict) else None)
    obj.classes_ = np.asarray(classes) if classes is not None else None
    obj.input_columns_ = bundle.get("input_columns")
    if obj.input_columns_ is None and isinstance(feature_schema, dict):
        obj.input_columns_ = feature_schema.get("column_order")
    obj.n_features_in_ = bundle.get("n_features_in_")
    if obj.n_features_in_ is None and obj.input_columns_ is not None:
        obj.n_features_in_ = len(obj.input_columns_)
    feature_names = bundle.get("feature_names_in_")
    if (
        feature_names is None
        and obj.input_columns_ is not None
        and all(isinstance(column, str) for column in obj.input_columns_)
    ):
        feature_names = obj.input_columns_
    if feature_names is not None:
        obj.feature_names_in_ = np.asarray(feature_names, dtype=object)


def _package_version(distribution_name: str) -> str | None:
    try:
        return version(distribution_name)
    except PackageNotFoundError:
        return None


def _simplify(value: Any) -> Any:
    """Convert common Python/scientific objects into metadata-friendly values."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {_simplify_dict_key(key): _simplify(item) for key, item in value.items()}
    if isinstance(value, tuple | list | set):
        return [_simplify(item) for item in value]
    if hasattr(value, "tolist"):
        try:
            return _simplify(value.tolist())
        except Exception:
            return repr(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _simplify(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, type):
        return {"class_name": value.__name__, "module": value.__module__}
    return repr(value)


def _simplify_dict_key(value: Any) -> Any:
    simplified = _simplify(value)
    if isinstance(simplified, dict | list):
        return repr(simplified)
    return simplified
