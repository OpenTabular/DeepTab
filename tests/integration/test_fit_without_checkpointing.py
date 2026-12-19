"""``fit(enable_checkpointing=False)`` trains without the built-in best-model checkpoint."""

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.utilities.exceptions import MisconfigurationException

from deeptab.configs import MLPConfig, TrainerConfig
from deeptab.core.observability import ObservabilityConfig
from deeptab.models import MLPLSS, MLPClassifier, MLPRegressor
from deeptab.models._mixins.fit import _build_trainer_callbacks

pytestmark = pytest.mark.integration

_N_ROWS = 96
_FIT: dict[str, Any] = {"accelerator": "cpu", "logger": False, "enable_progress_bar": False}
_ESTIMATORS = [
    pytest.param(MLPRegressor, {}, id="regressor"),
    pytest.param(MLPClassifier, {}, id="classifier"),
    pytest.param(MLPLSS, {"family": "normal"}, id="lss"),
]


class _WeightsAtTrainEnd(Callback):
    """Keep the validation loss of every epoch and the task model's weights as they are when training ends."""

    def __init__(self) -> None:
        self.weights: dict[str, torch.Tensor] = {}
        self.validation_losses: list[float] = []

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking:
            self.validation_losses.append(float(trainer.callback_metrics["val_loss"]))

    def on_train_end(self, trainer, pl_module) -> None:
        self.weights = {name: value.detach().clone() for name, value in pl_module.state_dict().items()}

    def equal_the_weights_of(self, model) -> bool:
        fitted = model._task_model.state_dict()
        return self.weights.keys() == fitted.keys() and all(
            torch.equal(fitted[name], value) for name, value in self.weights.items()
        )


def _data(model_class):
    rng = np.random.default_rng(0)
    features = pd.DataFrame({"a": rng.normal(size=_N_ROWS), "b": rng.normal(size=_N_ROWS)})
    signal = features["a"].to_numpy() + 0.1 * rng.normal(size=_N_ROWS)
    return features, (signal > 0).astype(int) if model_class is MLPClassifier else signal


def _model(model_class, max_epochs=3):
    return model_class(
        model_config=MLPConfig(layer_sizes=[8]),
        trainer_config=TrainerConfig(max_epochs=max_epochs, batch_size=32),
        random_state=0,
    )


@pytest.mark.parametrize(("model_class", "fit_arguments"), _ESTIMATORS)
def test_fit_without_checkpointing_writes_no_checkpoint(model_class, fit_arguments, tmp_path):
    features, targets = _data(model_class)
    final = _WeightsAtTrainEnd()
    model = _model(model_class)

    model.fit(
        features,
        targets,
        checkpoint_path=str(tmp_path / "checkpoints"),
        enable_checkpointing=False,
        callbacks=[final],
        **fit_arguments,
        **_FIT,
    )

    assert list(tmp_path.rglob("*.ckpt")) == []
    assert not model._best_model_path
    # Without a checkpoint to restore, the estimator keeps the weights it has when training ends.
    assert final.equal_the_weights_of(model)
    predictions = np.asarray(model.predict(features), dtype=float)
    assert len(predictions) == _N_ROWS
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize(("model_class", "fit_arguments"), _ESTIMATORS)
def test_early_stopping_without_checkpointing_keeps_the_last_epoch(model_class, fit_arguments, tmp_path):
    """The run ends ``patience`` epochs after its best epoch; only a checkpoint could bring that epoch back."""
    patience, max_epochs = 3, 60
    rng = np.random.default_rng(1)
    features = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120)})
    # Mostly noise, a wide network and a high learning rate: the validation loss soon rises.
    noisy = features["a"].to_numpy() + rng.normal(size=120)
    targets = (noisy > 0).astype(int) if model_class is MLPClassifier else noisy

    def fit(enable_checkpointing: bool):
        recorded = _WeightsAtTrainEnd()
        model = model_class(
            model_config=MLPConfig(layer_sizes=[64, 64]),
            trainer_config=TrainerConfig(max_epochs=max_epochs, batch_size=16, lr=3e-2, patience=patience),
            random_state=0,
        )
        model.fit(
            features,
            targets,
            checkpoint_path=str(tmp_path / f"checkpoints-{enable_checkpointing}"),
            enable_checkpointing=enable_checkpointing,
            callbacks=[recorded],
            **fit_arguments,
            **_FIT,
        )
        return model, recorded

    model, recorded = fit(enable_checkpointing=False)

    losses = recorded.validation_losses
    assert len(losses) < max_epochs  # early stopping ended the run
    assert len(losses) - 1 - int(np.argmin(losses)) == patience  # the last epoch is not the best one
    assert recorded.equal_the_weights_of(model)
    assert list(tmp_path.rglob("*.ckpt")) == []
    # With the checkpoint, the same run ends on the weights of its best epoch.
    restored, recorded_with_checkpoint = fit(enable_checkpointing=True)
    assert recorded_with_checkpoint.validation_losses == losses
    assert not recorded_with_checkpoint.equal_the_weights_of(restored)


def test_fit_without_checkpointing_writes_nothing_to_the_default_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    features, targets = _data(MLPRegressor)

    _model(MLPRegressor).fit(features, targets, enable_checkpointing=False, **_FIT)

    assert list(tmp_path.iterdir()) == []


def test_run_record_of_a_fit_without_checkpointing(tmp_path):
    """A run directory gets its folders, but no checkpoint, and the run record names no best epoch."""
    features, targets = _data(MLPRegressor)
    model = MLPRegressor(
        model_config=MLPConfig(layer_sizes=[8]),
        trainer_config=TrainerConfig(max_epochs=3, batch_size=32),
        random_state=0,
        observability_config=ObservabilityConfig(root_dir=str(tmp_path / "runs"), log_to_console=False),
    )

    model.fit(features, targets, enable_checkpointing=False, **_FIT)

    assert list(tmp_path.rglob("*.ckpt")) == []
    checkpoint_folders = [path for path in tmp_path.rglob("checkpoints") if path.is_dir()]
    assert len(checkpoint_folders) == 1
    assert list(checkpoint_folders[0].iterdir()) == []
    summaries = list(tmp_path.rglob("summary.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text())
    assert "best_epoch" in summary
    assert summary["best_epoch"] is None
    assert summary["best_val_loss"] is None


@pytest.mark.parametrize("value", [0, np.False_], ids=["zero", "numpy-false"])
def test_fit_with_another_false_value_for_enable_checkpointing(value, tmp_path):
    """Lightning turns checkpointing off for every false value, not only for ``False``."""
    features, targets = _data(MLPRegressor)
    model = _model(MLPRegressor)

    model.fit(features, targets, checkpoint_path=str(tmp_path / "checkpoints"), enable_checkpointing=value, **_FIT)

    assert list(tmp_path.rglob("*.ckpt")) == []
    assert np.isfinite(np.asarray(model.predict(features), dtype=float)).all()


@pytest.mark.parametrize(("model_class", "fit_arguments"), _ESTIMATORS)
def test_fit_writes_the_best_checkpoint_by_default(model_class, fit_arguments, tmp_path):
    features, targets = _data(model_class)
    model = _model(model_class)

    model.fit(features, targets, checkpoint_path=str(tmp_path / "checkpoints"), **fit_arguments, **_FIT)

    assert [path.name for path in tmp_path.rglob("*.ckpt")] == ["best_model.ckpt"]
    assert model._best_model_path == str(tmp_path / "checkpoints" / "best_model.ckpt")


def test_continued_training_without_checkpointing(tmp_path):
    features, targets = _data(MLPRegressor)
    model = _model(MLPRegressor)
    model.fit(features, targets, checkpoint_path=str(tmp_path / "first"), **_FIT)

    model.fit(
        features, targets, rebuild=False, checkpoint_path=str(tmp_path / "second"), enable_checkpointing=False, **_FIT
    )

    assert not (tmp_path / "second").exists()
    assert not model._best_model_path
    assert np.isfinite(np.asarray(model.predict(features), dtype=float)).all()


def test_own_checkpoint_callback_with_checkpointing_disabled_is_still_rejected(tmp_path):
    """Lightning reports the contradiction; the caller's callback is not dropped."""
    features, targets = _data(MLPRegressor)
    own = ModelCheckpoint(dirpath=str(tmp_path / "own"))

    with pytest.raises(MisconfigurationException, match="enable_checkpointing=False"):
        _model(MLPRegressor).fit(features, targets, enable_checkpointing=False, callbacks=[own], **_FIT)


@pytest.mark.parametrize(
    ("trainer_kwargs", "keeps_builtin_checkpoint"),
    [
        ({}, True),
        ({"enable_checkpointing": None}, True),
        ({"enable_checkpointing": True}, True),
        ({"enable_checkpointing": False}, False),
        ({"enable_checkpointing": 0}, False),
        ({"enable_checkpointing": np.False_}, False),
    ],
    ids=["default", "none", "enabled", "disabled", "zero", "numpy-false"],
)
def test_builtin_checkpoint_callback_follows_enable_checkpointing(trainer_kwargs, keeps_builtin_checkpoint):
    early_stopping = EarlyStopping(monitor="val_loss")
    builtin = ModelCheckpoint(monitor="val_loss")
    own = ModelCheckpoint(monitor="val_loss")

    callbacks = _build_trainer_callbacks([early_stopping, builtin], {**trainer_kwargs, "callbacks": [own]})

    assert early_stopping in callbacks
    assert own in callbacks
    assert (builtin in callbacks) is keeps_builtin_checkpoint
