"""Save and load logic for all DeepTab estimators.

The :meth:`save` / :meth:`load` pair is the canonical persistence
mechanism.  Standard :mod:`pickle` is intentionally **not** supported:
``__getstate__`` clears ``_task_model``, ``_trainer``, and ``_data_module``
to avoid serialising the Lightning training graph. Unpickling resets the
fitted and built flags, so the estimator cannot make predictions without
refitting. Use :meth:`save` / :meth:`load` for fitted-model persistence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import lightning as pl
import torch

from deeptab.core.default_factories import DefaultDataModuleFactory, DefaultTaskModelFactory
from deeptab.core.serialization import (
    _warn_extension,
    build_save_bundle,
    resolve_inference_accelerator,
    restore_base_state,
    restore_loaded_metadata,
    restore_retrieval_state,
)


class _SerializationMixin:
    """Bundle-based model persistence.

    Provides :meth:`save` and the classmethod :meth:`load` as the
    sole supported persistence mechanism for fitted DeepTab estimators.
    The bundle format is defined by
    :func:`~deeptab.core.serialization.build_save_bundle` and contains
    all state needed for inference: architecture config, neural-network
    weights, fitted preprocessor, feature schema, column order, task
    metadata, and a version snapshot.

    Notes
    -----
    :class:`pickle` is **not** supported.  ``__getstate__`` intentionally
    clears the task model, trainer, and datamodule to prevent serialising
    Lightning runtime references. Unpickling does not restore a fitted
    model. Always use :meth:`save` / :meth:`load` instead.
    """

    if TYPE_CHECKING:
        # _emit_event is provided at runtime by _ObservabilityMixin via the MRO.
        # The stub here lets type-checkers resolve the call sites in save/load.
        def _emit_event(self, event: str, **kwargs) -> None: ...

    def save(self, path: str | None = None) -> str:
        """Save the fitted model to *path*.

        The bundle written by this method can be restored with
        :meth:`load`.  It contains all state required for inference:
        architecture/config, neural-network weights, fitted preprocessing
        state, feature schema, column order, task metadata, classifier
        classes (when available), and package versions for debugging
        reloads across environments. Constructor model, preprocessing, and
        trainer configs and the constructor seed are retained for refitting.
        Candidate-aware models also retain transformed training features and
        targets as detached CPU tensors. Their artifacts contain training-derived
        data and grow with the candidate bank; protect them accordingly.
        A classifier's sampling mode (``balanced_sampler=True``) is stored for
        continued training. Per-row sampling weights (``sample_weight``) are
        not; the bundle only records that they were used.

        Parameters
        ----------
        path : str or None, default=None
            Destination file path (e.g. ``"model.pt"``).  When ``None``
            and a run directory is active (i.e. ``configure_observability``
            was called with a config that creates a run dir), the model is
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
        >>> model = MLPClassifier()
        >>> model.fit(X_train, y_train)
        >>> saved_path = model.save("my_model.deeptab")
        >>> loaded = MLPClassifier.load(saved_path)
        >>> predictions = loaded.predict(X_test)
        """
        import os

        if path is None:
            _run_dir = getattr(self, "_run_dir", None)
            if not _run_dir:
                raise ValueError(
                    "path is required when no run directory is active. "
                    "Either pass an explicit path to save() or call "
                    "configure_observability() before fit() to enable run tracking."
                )
            path = os.path.join(_run_dir, "artifacts", "model.deeptab")
            os.makedirs(os.path.dirname(path), exist_ok=True)

        self._emit_event("save_started", path=path)
        _warn_extension(path)
        bundle = self._build_save_bundle()
        torch.save(bundle, path)
        self._emit_event("save_completed", path=path)
        return path

    def _build_save_bundle(self) -> dict[str, Any]:
        """Return the artifact bundle written by :meth:`save`."""
        return build_save_bundle(self, lss=False, family=None)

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
            A fully reconstructed, ready-to-predict estimator of the same
            type that was saved. Saved constructor configs and the seed are
            restored for parameter inspection, cloning, and refitting.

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

        Notes
        -----
        A loaded classifier continues with the sampling mode of the saved fit
        when it is trained further with ``fit(rebuild=False)``. Per-row
        sampling weights are not part of the artifact, so a model saved after
        a fit with ``sample_weight`` rejects ``fit(rebuild=False)``; fit it
        with ``rebuild=True``.

        Warnings
        --------
        Load only trusted artifacts. Reconstruction uses pickle-based objects;
        schema validation does not make an untrusted file safe to load.

        Examples
        --------
        >>> loaded = MLPClassifier.load("my_model.deeptab")
        >>> predictions = loaded.predict(X_test)
        >>> print(loaded.task_info_["task"])
        'classification'
        >>> print(loaded.n_features_in_)
        6
        """
        _warn_extension(path)
        map_location = resolve_inference_accelerator(device)[2]
        bundle = torch.load(path, weights_only=False, map_location=map_location)
        # Rebuild with the saved class's own loader, whichever class load() is
        # called on: an LSS artifact needs the LSS reconstruction and vice versa.
        return bundle.get("_class", cls)._load_from_bundle(bundle, device=device, path=path)

    @classmethod
    def _load_from_bundle(cls, bundle, device: str = "cpu", *, path: str | None = None):
        """Reconstruct inference state from an already deserialized bundle."""
        accelerator, devices, _ = resolve_inference_accelerator(device)
        obj = bundle["_class"].__new__(bundle["_class"])
        restore_base_state(obj, bundle)

        # load() bypasses __init__, so factories are not yet set.
        # Initialise them to production defaults before using them.
        if not hasattr(obj, "_data_module_factory") or obj._data_module_factory is None:
            obj._data_module_factory = DefaultDataModuleFactory()
        if not hasattr(obj, "_task_model_factory") or obj._task_model_factory is None:
            obj._task_model_factory = DefaultTaskModelFactory()

        obj._data_module = obj._data_module_factory.create(
            preprocessor=bundle["preprocessor"],
            batch_size=bundle["batch_size"],
            shuffle=False,
            regression=bundle["regression"],
            # The sampling mode of the saved fit, which fit(rebuild=False) keeps.
            # Artifacts written before it was stored sample uniformly.
            sampler=bundle.get("sampler"),
        )
        # Per-row sampling weights are not stored. A model saved after a fit
        # that used them rejects fit(rebuild=False), as it does in memory. The
        # data-module interface is minimal, so this is an optional attribute,
        # read with getattr() like the sampler itself.
        data_module: Any = obj._data_module
        data_module.sample_weight_not_restored = bool(bundle.get("sampled_with_row_weights", False))
        obj._data_module.num_feature_info = bundle["feature_info"]["num"]
        obj._data_module.cat_feature_info = bundle["feature_info"]["cat"]
        obj._data_module.embedding_feature_info = bundle["feature_info"]["emb"]
        obj._data_module.input_columns_ = bundle.get("input_columns")

        num_classes = bundle["num_classes"]
        if not bundle["regression"] and num_classes == 1:
            num_classes = 2

        obj._task_model = obj._task_model_factory.create(
            model_class=bundle["model_class"],
            config=bundle["config"],
            feature_information=(
                bundle["feature_info"]["num"],
                bundle["feature_info"]["cat"],
                bundle["feature_info"]["emb"],
            ),
            num_classes=num_classes,
            lss=bundle["lss"],
            family=bundle["family"],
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

        obj._emit_event("load_completed", path=path)
        return obj
