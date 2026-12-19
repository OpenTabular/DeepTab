"""``fit(enable_checkpointing=False)`` trains without the built-in best-model checkpoint."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.utilities.exceptions import MisconfigurationException

from deeptab.configs import MLPConfig, TrainerConfig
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
    """Keep a copy of the task model's weights as they are when training ends."""

    def __init__(self) -> None:
        self.weights: dict[str, torch.Tensor] = {}

    def on_train_end(self, trainer, pl_module) -> None:
        self.weights = {name: value.detach().clone() for name, value in pl_module.state_dict().items()}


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
    # Without a checkpoint to restore, the estimator keeps the weights of the last epoch.
    fitted = model._task_model.state_dict()
    assert final.weights.keys() == fitted.keys()
    assert all(torch.equal(fitted[name], value) for name, value in final.weights.items())
    predictions = np.asarray(model.predict(features), dtype=float)
    assert len(predictions) == _N_ROWS
    assert np.isfinite(predictions).all()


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
    [({}, True), ({"enable_checkpointing": True}, True), ({"enable_checkpointing": False}, False)],
    ids=["default", "enabled", "disabled"],
)
def test_builtin_checkpoint_callback_follows_enable_checkpointing(trainer_kwargs, keeps_builtin_checkpoint):
    early_stopping = EarlyStopping(monitor="val_loss")
    builtin = ModelCheckpoint(monitor="val_loss")
    own = ModelCheckpoint(monitor="val_loss")

    callbacks = _build_trainer_callbacks([early_stopping, builtin], {**trainer_kwargs, "callbacks": [own]})

    assert early_stopping in callbacks
    assert own in callbacks
    assert (builtin in callbacks) is keeps_builtin_checkpoint
