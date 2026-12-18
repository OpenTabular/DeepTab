"""Tests for observability configuration."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.base import clone

from deeptab.configs import MLPConfig
from deeptab.core.observability import ObservabilityConfig
from deeptab.models import MLPLSS, MLPClassifier, MLPRegressor


@pytest.mark.parametrize("model_cls", [MLPClassifier, MLPRegressor, MLPLSS])
@pytest.mark.parametrize("split_config", [False, True])
def test_observability_config_survives_get_params_set_params_and_clone(model_cls, split_config, tmp_path):
    config_kwargs = {"model_config": MLPConfig(layer_sizes=[16])} if split_config else {}
    obs = ObservabilityConfig(root_dir=str(tmp_path), experiment_name="cloning")
    model = model_cls(observability_config=obs, **config_kwargs)
    if not split_config:
        model.set_params(layer_sizes=[16])
    params = model.get_params()
    assert "_observability_config" not in params
    assert params["observability_config"] is obs

    replacement = ObservabilityConfig(root_dir=str(tmp_path), experiment_name="replacement")
    assert model.set_params(observability_config=replacement) is model
    assert model._observability_config is replacement
    assert model.get_params(deep=False)["observability_config"] is replacement

    cloned = clone(model)
    assert isinstance(cloned, (MLPClassifier, MLPRegressor, MLPLSS))
    assert cloned._observability_config is not None
    assert cloned._observability_config == replacement
    assert cloned._observability_config is not replacement
    assert cloned.config.layer_sizes == [16]
    assert cloned._run_dir is None
    cloned._observability_config.experiment_name = "independent"
    assert model._observability_config.experiment_name == "replacement"


def test_clone_preserves_post_construction_observability():
    model = MLPClassifier()
    obs = ObservabilityConfig()
    model.configure_observability(obs)
    assert model.get_params()["observability_config"] is obs
    cloned = clone(model)
    assert isinstance(cloned, MLPClassifier)
    assert cloned._observability_config == obs


@pytest.mark.parametrize("split_config", [False, True])
def test_fitted_clone_creates_independent_run_artifacts(split_config, tmp_path):
    config_kwargs = {"model_config": MLPConfig(layer_sizes=[16])} if split_config else {}
    model = MLPClassifier(
        observability_config=ObservabilityConfig(root_dir=str(tmp_path), experiment_name="cloning"),
        random_state=42,
        **config_kwargs,
    )
    if not split_config:
        model.set_params(layer_sizes=[16])
    features = np.random.default_rng(42).standard_normal((60, 4))
    targets = np.tile([0, 1], 30)
    fit_kwargs = {
        "max_epochs": 1,
        "batch_size": 16,
        "accelerator": "cpu",
        "logger": False,
        "enable_progress_bar": False,
    }
    model.fit(features, targets, **fit_kwargs)
    cloned = clone(model)
    assert isinstance(cloned, MLPClassifier)
    assert getattr(cloned, "_run_dir", None) is None
    cloned.fit(features, targets, **fit_kwargs)

    model_run_dir = model._run_dir
    cloned_run_dir = cloned._run_dir
    assert isinstance(model_run_dir, str)
    assert isinstance(cloned_run_dir, str)
    assert cloned_run_dir != model_run_dir
    assert Path(model_run_dir, "summary.json").is_file()
    assert Path(cloned_run_dir, "summary.json").is_file()
    assert Path(cloned_run_dir).parent == tmp_path / "runs" / "cloning"


def test_configure_observability_post_construction(monkeypatch):
    """configure_observability() can be called after construction."""
    fake_structlog = MagicMock()
    fake_structlog.wrap_logger.return_value = MagicMock()
    monkeypatch.setitem(sys.modules, "structlog", fake_structlog)

    from deeptab.models import MLPClassifier

    clf = MLPClassifier()
    assert clf._event_logger is None
    clf.configure_observability(ObservabilityConfig(structured_logging=True))
    assert clf._event_logger is not None


@pytest.mark.parametrize(
    "model_cls, fit_options", [(MLPRegressor, {}), (MLPLSS, {"family": "normal"})], ids=["regressor", "lss"]
)
def test_point_and_lss_estimators_write_the_same_run_artifacts(model_cls, fit_options, tmp_path):
    pytest.importorskip("tensorboard")
    observability = ObservabilityConfig(
        root_dir=str(tmp_path), experiment_name="parity", experiment_trackers=["tensorboard"]
    )
    model = model_cls(observability_config=observability, random_state=42)
    rng = np.random.default_rng(42)
    features = rng.standard_normal((60, 4))
    targets = features[:, 0] + rng.normal(scale=0.1, size=60)
    model.fit(
        features, targets, max_epochs=1, batch_size=16, accelerator="cpu", enable_progress_bar=False, **fit_options
    )

    run_dir = Path(model._run_dir)
    assert run_dir.parent == tmp_path / "runs" / "parity"
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "summary.json").is_file()
    assert Path(model._best_model_path) == run_dir / "checkpoints" / "best_model.ckpt"
    assert list((tmp_path / "tensorboard" / "parity").rglob("events.out.tfevents.*"))


def test_lss_fit_without_trackers_writes_no_lightning_logs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    features = np.random.default_rng(0).standard_normal((60, 4))
    MLPLSS().fit(
        features,
        features[:, 0],
        family="normal",
        max_epochs=1,
        accelerator="cpu",
        enable_progress_bar=False,
        checkpoint_path=str(tmp_path / "checkpoints"),
    )
    assert not (tmp_path / "lightning_logs").exists()


@pytest.mark.parametrize(
    "model_cls, fit_options", [(MLPRegressor, {}), (MLPLSS, {"family": "normal"})], ids=["regressor", "lss"]
)
@pytest.mark.parametrize(
    "constructor_seed, fit_seed, expected",
    [(None, 7, 7), (3, 7, 7), (3, None, 3), (None, None, None)],
    ids=["fit-only", "fit-wins", "constructor-only", "unseeded"],
)
def test_run_record_stores_the_seed_the_fit_used(
    model_cls, fit_options, constructor_seed, fit_seed, expected, tmp_path
):
    """config.yaml and fit.started describe this run's seed: the fit() argument, else the constructor's."""
    import json

    yaml = pytest.importorskip("yaml")
    pytest.importorskip("structlog")
    observability = ObservabilityConfig(
        root_dir=str(tmp_path), structured_logging=True, log_to_file=True, log_to_console=False
    )
    model = model_cls(observability_config=observability, random_state=constructor_seed)
    features = np.random.default_rng(0).standard_normal((48, 3))
    model.fit(
        features,
        features[:, 0],
        random_state=fit_seed,
        max_epochs=1,
        batch_size=16,
        accelerator="cpu",
        enable_progress_bar=False,
        **fit_options,
    )

    run_dir = Path(model._run_dir)
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["random_state"] == expected
    events = [json.loads(line) for line in (run_dir / "lifecycle.jsonl").read_text().splitlines()]
    (started,) = [event for event in events if event["event"] == "fit.started"]
    assert started["random_state"] == expected
    # The estimator's own parameter is not changed by a fit-time seed.
    assert model.get_params()["random_state"] == constructor_seed
