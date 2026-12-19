"""Changing settings on a fitted estimator prepares the *next* fit().

The fitted model must keep working: saving it, and continuing to train it with
rebuild=False, both need the preprocessor the data was actually fitted with,
and a saved artifact must rebuild and describe the network that was trained.
"""

import numpy as np
import pytest

from deeptab.configs import MLPConfig, PreprocessingConfig, TrainerConfig
from deeptab.models import MLPLSS, MLPRegressor

FIT_KWARGS = {"accelerator": "cpu", "logger": False, "enable_progress_bar": False, "enable_model_summary": False}


def _fitted(model_class, tmp_path, **fit_options):
    rng = np.random.default_rng(0)
    features = rng.normal(size=(80, 3))
    model = model_class(
        model_config=MLPConfig(layer_sizes=[16]),
        preprocessing_config=PreprocessingConfig(),
        trainer_config=TrainerConfig(max_epochs=1, checkpoint_path=str(tmp_path)),
        random_state=0,
    )
    model.fit(features, features[:, 0] * 2, **fit_options, **FIT_KWARGS)
    return model, features


@pytest.mark.parametrize("model_class, fit_options", [(MLPRegressor, {}), (MLPLSS, {"family": "normal"})])
def test_save_after_set_params_keeps_the_fitted_preprocessor(model_class, fit_options, tmp_path):
    model, features = _fitted(model_class, tmp_path, **fit_options)
    expected = model.predict(features)
    model.set_params(preprocessing_config__cat_cutoff=0.2)
    path = str(tmp_path / "model.deeptab")
    model.save(path)
    np.testing.assert_allclose(model_class.load(path).predict(features), expected, rtol=1e-6)


@pytest.mark.parametrize("model_class, fit_options", [(MLPRegressor, {}), (MLPLSS, {"family": "normal"})])
def test_save_after_model_config_change_rebuilds_the_fitted_network(model_class, fit_options, tmp_path):
    model, features = _fitted(model_class, tmp_path, **fit_options)
    expected = model.predict(features)
    model.set_params(model_config__layer_sizes=[32, 8])
    path = str(tmp_path / "model.deeptab")
    model.save(path)

    loaded = model_class.load(path)
    np.testing.assert_allclose(loaded.predict(features), expected, rtol=1e-6)
    # The artifact describes the network it holds, and keeps the estimator's
    # parameters for refitting.
    assert loaded.architecture_metadata_["config"]["layer_sizes"] == [16]
    assert loaded.get_params()["model_config"].layer_sizes == [32, 8]

    # Saving the loaded model again still rebuilds the fitted network.
    loaded.save(path)
    np.testing.assert_allclose(model_class.load(path).predict(features), expected, rtol=1e-6)


@pytest.mark.parametrize("model_class, fit_options", [(MLPRegressor, {}), (MLPLSS, {"family": "normal"})])
def test_saved_preprocessing_metadata_describes_the_fitted_preprocessor(model_class, fit_options, tmp_path):
    model, _ = _fitted(model_class, tmp_path, **fit_options)
    path = str(tmp_path / "model.deeptab")
    model.save(path)
    fitted_kwargs = model_class.load(path).preprocessing_metadata_["kwargs"]

    model.set_params(preprocessing_config__numerical_method="quantile", preprocessing_config__cat_cutoff=0.2)
    model.save(path)
    loaded = model_class.load(path)
    assert loaded.preprocessing_metadata_["kwargs"] == fitted_kwargs
    assert "numerical_method" not in loaded.preprocessing_metadata_["kwargs"]
    assert loaded.get_params()["preprocessing_config"].numerical_method == "quantile"

    loaded.save(path)
    assert model_class.load(path).preprocessing_metadata_["kwargs"] == fitted_kwargs


@pytest.mark.parametrize("model_class, fit_options", [(MLPRegressor, {}), (MLPLSS, {"family": "normal"})])
def test_saved_metadata_of_a_default_estimator_describes_the_fitted_preprocessor(model_class, fit_options, tmp_path):
    """A default preprocessor has no kwargs; that empty record must survive a second save."""
    features = np.random.default_rng(0).normal(size=(80, 3))
    model = model_class(random_state=0)
    model.fit(features, features[:, 0] * 2, max_epochs=1, default_root_dir=str(tmp_path), **fit_options, **FIT_KWARGS)
    model.set_params(cat_cutoff=0.2)
    path = str(tmp_path / "model.deeptab")
    model.save(path)

    loaded = model_class.load(path)
    assert loaded.preprocessing_metadata_["kwargs"] == {}
    assert loaded.get_params()["cat_cutoff"] == 0.2

    loaded.save(path)
    assert model_class.load(path).preprocessing_metadata_["kwargs"] == {}


@pytest.mark.parametrize("model_class, fit_options", [(MLPRegressor, {}), (MLPLSS, {"family": "normal"})])
def test_artifact_without_a_network_config_can_be_changed_and_saved_again(model_class, fit_options, tmp_path):
    """Artifacts written before network_config existed were built from their config."""
    import torch

    model, features = _fitted(model_class, tmp_path, **fit_options)
    expected = model.predict(features)
    path = str(tmp_path / "model.deeptab")
    model.save(path)
    bundle = torch.load(path, weights_only=False)
    del bundle["network_config"]
    torch.save(bundle, path)

    loaded = model_class.load(path)
    loaded.set_params(model_config__layer_sizes=[32, 8])
    loaded.save(path)

    reloaded = model_class.load(path)
    np.testing.assert_allclose(reloaded.predict(features), expected, rtol=1e-6)
    assert reloaded.architecture_metadata_["config"]["layer_sizes"] == [16]
    assert reloaded.get_params()["model_config"].layer_sizes == [32, 8]


@pytest.mark.parametrize("model_class, fit_options", [(MLPRegressor, {}), (MLPLSS, {"family": "normal"})])
def test_continuation_after_set_params_uses_the_fitted_preprocessor(model_class, fit_options, tmp_path):
    model, features = _fitted(model_class, tmp_path, **fit_options)
    model.set_params(preprocessing_config__cat_cutoff=0.2)
    model.fit(features, features[:, 0] * 2, rebuild=False, **fit_options, **FIT_KWARGS)
    assert model.is_fitted_
    assert np.isfinite(model.predict(features)).all()
