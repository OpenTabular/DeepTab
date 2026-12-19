"""Config fields changed after construction are validated before an estimator trains with them."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from deeptab.configs import MLPConfig, NDTFConfig, TrainerConfig
from deeptab.core.exceptions import ConfigWarning, IncompatibleParamsError, InvalidParamError
from deeptab.models import MLPLSS, MLPClassifier, MLPRegressor

_TRAINER_OPTIONS = {"accelerator": "cpu", "enable_progress_bar": False, "logger": False, "enable_model_summary": False}


class TestRevalidateIfChanged:
    def test_unchanged_config_is_not_validated_again(self):
        with pytest.warns(ConfigWarning, match="Early stopping will never trigger"):
            config = TrainerConfig(max_epochs=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            config._revalidate_if_changed()

    def test_field_changed_through_set_params_is_validated(self):
        config = TrainerConfig()
        config.set_params(max_epochs=0)
        with pytest.raises(InvalidParamError, match="max_epochs"):
            config._revalidate_if_changed()

    def test_rejected_change_is_rejected_again(self):
        # NDTFConfig checks its depths after BaseModelConfig's own checks pass.
        config = NDTFConfig()
        config.max_depth = config.min_depth
        for _ in range(2):
            with pytest.raises(IncompatibleParamsError, match="max_depth"):
                config._revalidate_if_changed()

    def test_corrected_value_is_accepted(self):
        config = TrainerConfig()
        config.lr = -1.0
        with pytest.raises(InvalidParamError, match="lr"):
            config._revalidate_if_changed()
        config.lr = 1e-3
        config._revalidate_if_changed()

    def test_changed_value_warns_as_at_construction(self):
        config = TrainerConfig(max_epochs=100)
        config.set_params(max_epochs=5)
        with pytest.warns(ConfigWarning, match="Early stopping will never trigger"):
            config._revalidate_if_changed()

    def test_array_valued_field_is_compared_safely(self):
        config = MLPConfig()
        config.set_params(layer_sizes=np.array([16, 8]))
        config._revalidate_if_changed()
        config._revalidate_if_changed()

    def test_tensor_valued_field_is_compared_safely(self):
        """Comparing two multi-element tensors raises a RuntimeError, not a ValueError."""
        config = TrainerConfig()
        config.set_params(optimizer_kwargs={"betas": torch.tensor([0.9, 0.99])})
        config._revalidate_if_changed()
        config.set_params(optimizer_kwargs={"betas": torch.tensor([0.9, 0.99])})
        config._revalidate_if_changed()

    def test_validation_snapshot_is_not_a_hyperparameter(self):
        """The network reports the config's fields, not the record of what was validated."""
        model = MLPRegressor(
            model_config=MLPConfig(layer_sizes=[8]),
            trainer_config=TrainerConfig(max_epochs=1, batch_size=16),
        )
        features = np.random.default_rng(0).standard_normal((48, 3)).astype(np.float32)
        model.fit(features, features[:, 0].copy(), random_state=0, **_TRAINER_OPTIONS)
        assert model._task_model is not None
        reported = vars(model._task_model.estimator.hparams)
        assert not [name for name in reported if name.startswith("_")]
        assert reported["layer_sizes"] == [8]


def _data(estimator_cls):
    features = np.random.default_rng(0).standard_normal((48, 3)).astype(np.float32)
    targets = (features[:, 0] > 0).astype(int) if estimator_cls is MLPClassifier else features[:, 0].copy()
    options = {"family": "normal"} if estimator_cls is MLPLSS else {}
    return features, targets, options


def _fitted(estimator_cls):
    features, targets, options = _data(estimator_cls)
    model = estimator_cls(
        model_config=MLPConfig(layer_sizes=[8]),
        trainer_config=TrainerConfig(max_epochs=2, batch_size=16, patience=1, lr_patience=1),
    )
    model.fit(features, targets, random_state=0, **options, **_TRAINER_OPTIONS)
    return model, features, targets, options


_INVALID_CHANGES = [
    pytest.param("trainer_config", "max_epochs", 0, id="trainer-max_epochs"),
    pytest.param("trainer_config", "lr", -1.0, id="trainer-lr"),
    pytest.param("model_config", "dropout", 1.0, id="model-dropout"),
    pytest.param("model_config", "d_model", 0, id="model-d_model"),
]


@pytest.mark.parametrize("how", ["set_params", "assignment"])
@pytest.mark.parametrize("config_name, field_name, value", _INVALID_CHANGES)
@pytest.mark.parametrize("estimator_cls", [MLPClassifier, MLPRegressor, MLPLSS])
def test_fit_rejects_invalid_config_change_and_keeps_the_fitted_model(
    estimator_cls, config_name, field_name, value, how
):
    model, features, targets, options = _fitted(estimator_cls)
    predictions = model.predict(features[:5])
    if how == "set_params":
        model.set_params(**{f"{config_name}__{field_name}": value})
    else:
        setattr(getattr(model, config_name), field_name, value)

    for rebuild in (True, False):
        with pytest.raises(InvalidParamError, match=field_name):
            model.fit(features, targets, rebuild=rebuild, **options, **_TRAINER_OPTIONS)
        assert model.is_fitted_
        np.testing.assert_allclose(model.predict(features[:5]), predictions)


@pytest.mark.parametrize("estimator_cls", [MLPClassifier, MLPRegressor, MLPLSS])
def test_build_model_rejects_invalid_config_change_before_discarding_the_fit(estimator_cls):
    model, features, targets, options = _fitted(estimator_cls)
    model.set_params(trainer_config__lr=-1.0)
    with pytest.raises(InvalidParamError, match="lr"):
        model.build_model(features, targets, **options)
    assert model.is_fitted_


def test_flat_set_params_on_an_estimator_without_configs_is_validated_at_fit():
    features, targets, _ = _data(MLPRegressor)
    model = MLPRegressor()
    model.set_params(dropout=1.0)
    with pytest.raises(InvalidParamError, match="dropout"):
        model.fit(features, targets, max_epochs=1, **_TRAINER_OPTIONS)
    assert not getattr(model, "is_fitted_", False)


def test_valid_config_change_is_used_by_the_next_fit():
    model, features, targets, options = _fitted(MLPRegressor)
    model.set_params(trainer_config__max_epochs=3, trainer_config__patience=5, trainer_config__lr_patience=5)
    model.fit(features, targets, random_state=0, **options, **_TRAINER_OPTIONS)
    assert model._trainer is not None
    assert model._trainer.current_epoch == 3
