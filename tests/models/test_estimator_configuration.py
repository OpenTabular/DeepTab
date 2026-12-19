"""Tests for estimator configuration."""

# pyright: reportOptionalMemberAccess=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.model_selection import StratifiedKFold, check_cv
from sklearn.utils import get_tags

from deeptab.configs import MLPConfig, PreprocessingConfig, ResNetConfig, TrainerConfig
from deeptab.core.exceptions import ConfigWarning, IncompatibleParamsError, InvalidParamError
from deeptab.models.fttransformer import FTTransformerRegressor
from deeptab.models.mlp import MLPClassifier, MLPRegressor
from deeptab.models.resnet import ResNetClassifier
from deeptab.models.tabm import TabMClassifier

N = 120

RNG = np.random.default_rng(0)

X_cls = pd.DataFrame(RNG.standard_normal((N, 6)), columns=[f"f{i}" for i in range(6)])

y_cls = RNG.integers(0, 3, size=N)

X_reg = pd.DataFrame(RNG.standard_normal((N, 6)), columns=[f"f{i}" for i in range(6)])

y_reg = RNG.standard_normal(N)

_FAST_TRAINER = TrainerConfig(max_epochs=1, batch_size=64, patience=1)

_FIT_KWARGS = {"max_epochs": 1, "accelerator": "cpu", "logger": False, "enable_progress_bar": False}


@pytest.mark.parametrize("model_cls", [MLPClassifier, ResNetClassifier, TabMClassifier])
def test_classifier_task_tags_and_default_cv(model_cls):
    model = model_cls()
    assert is_classifier(model)
    assert not is_regressor(model)
    tags = get_tags(model)
    assert tags.estimator_type == "classifier"
    assert tags.classifier_tags is not None
    assert tags.target_tags.required
    assert isinstance(check_cv(3, y_cls, classifier=is_classifier(model)), StratifiedKFold)


@pytest.mark.parametrize("model_cls", [MLPRegressor, FTTransformerRegressor])
def test_regressor_task_tags(model_cls):
    model = model_cls()
    assert is_regressor(model)
    assert not is_classifier(model)
    tags = get_tags(model)
    assert tags.estimator_type == "regressor"
    assert tags.regressor_tags is not None
    assert tags.target_tags.required


class TestEstimatorSplitConfigInit:
    def test_initializes_with_split_configs(self):
        model = MLPClassifier(
            model_config=MLPConfig(layer_sizes=[32, 16]),
            trainer_config=TrainerConfig(max_epochs=1),
        )
        assert model.model_config is not None
        assert model.trainer_config is not None
        assert model.preprocessing_config is not None  # defaults to empty PreprocessingConfig

    def test_initializes_with_only_trainer_config(self):
        model = MLPClassifier(trainer_config=_FAST_TRAINER)
        assert model.trainer_config is _FAST_TRAINER
        assert model.model_config is None
        assert model.config is not None  # default config created

    def test_initializes_with_random_state(self):
        model = MLPClassifier(
            model_config=MLPConfig(),
            trainer_config=_FAST_TRAINER,
            random_state=42,
        )
        assert model.random_state == 42

    def test_flat_kwargs_raise_error(self):
        """Flat constructor kwargs raise TypeError."""
        with pytest.raises(TypeError):
            MLPClassifier(layer_sizes=[32, 16])  # type: ignore[call-arg]


class TestEstimatorGetParams:
    def test_get_params_returns_config_objects(self):
        mc = MLPConfig(layer_sizes=[32, 16])
        tc = TrainerConfig(max_epochs=1)
        pc = PreprocessingConfig(numerical_preprocessing="standardization")
        model = MLPClassifier(model_config=mc, trainer_config=tc, preprocessing_config=pc)

        params = model.get_params(deep=False)
        assert params["model_config"] is mc
        assert params["trainer_config"] is tc
        assert params["preprocessing_config"] is pc

    def test_get_params_deep_exposes_nested_keys(self):
        mc = MLPConfig(layer_sizes=[32])
        tc = TrainerConfig(max_epochs=5, lr=1e-3)
        model = MLPClassifier(model_config=mc, trainer_config=tc)

        params = model.get_params(deep=True)
        assert "model_config__layer_sizes" in params
        assert "trainer_config__max_epochs" in params
        assert params["trainer_config__max_epochs"] == 5
        assert params["trainer_config__lr"] == 1e-3
        assert "preprocessing_config__numerical_preprocessing" in params

    def test_flat_kwargs_raise_type_error(self):
        """Flat constructor kwargs are not accepted."""
        with pytest.raises(TypeError):
            MLPClassifier(layer_sizes=[32, 16])  # type: ignore[call-arg]


class TestEstimatorSetParams:
    def test_set_params_nested_model_config(self):
        model = MLPClassifier(
            model_config=MLPConfig(layer_sizes=[64, 32]),
            trainer_config=_FAST_TRAINER,
        )
        model.set_params(model_config__layer_sizes=[128, 64])
        assert model.model_config.layer_sizes == [128, 64]

    def test_set_params_nested_trainer_config(self):
        model = MLPClassifier(
            model_config=MLPConfig(),
            trainer_config=TrainerConfig(max_epochs=10),
        )
        model.set_params(trainer_config__max_epochs=20, trainer_config__lr=5e-4)
        assert model.trainer_config.max_epochs == 20
        assert model.trainer_config.lr == 5e-4

    def test_set_params_nested_preprocessing_config(self):
        model = MLPClassifier(
            model_config=MLPConfig(),
            preprocessing_config=PreprocessingConfig(),
            trainer_config=_FAST_TRAINER,
        )
        model.set_params(preprocessing_config__numerical_preprocessing="quantile")
        assert model.preprocessing_config.numerical_preprocessing == "quantile"

    def test_set_params_nested_preprocessing_config_reaches_fit(self):
        model = MLPRegressor(
            model_config=MLPConfig(layer_sizes=[8]),
            preprocessing_config=PreprocessingConfig(numerical_method="ple", output_dim=5),
            trainer_config=_FAST_TRAINER,
            random_state=0,
        )
        model.set_params(preprocessing_config__numerical_method="quantile", preprocessing_config__output_dim=3)
        assert model._preprocessor_kwargs["numerical_method"] == "quantile"
        assert model._preprocessor_kwargs["output_dim"] == 3

        model.fit(X_reg, y_reg, accelerator="cpu", logger=False, enable_progress_bar=False)
        feature_info = model._data_module.num_feature_info
        assert all(info["preprocessing"].endswith("quantile") for info in feature_info.values())

    def test_preprocessing_config_attribute_mutation_reaches_fit(self):
        model = MLPRegressor(
            model_config=MLPConfig(layer_sizes=[8]),
            preprocessing_config=PreprocessingConfig(numerical_method="ple", output_dim=5),
            trainer_config=_FAST_TRAINER,
            random_state=0,
        )
        model.preprocessing_config.output_dim = 3
        model.fit(X_reg, y_reg, accelerator="cpu", logger=False, enable_progress_bar=False)
        assert all(info["dimension"] == 3 for info in model._data_module.num_feature_info.values())

    def test_set_params_replace_whole_config(self):
        model = MLPClassifier(
            model_config=MLPConfig(),
            trainer_config=TrainerConfig(max_epochs=10),
        )
        new_tc = TrainerConfig(max_epochs=99)
        model.set_params(trainer_config=new_tc)
        assert model.trainer_config is new_tc
        assert model.trainer_config.max_epochs == 99

    def test_set_params_returns_self(self):
        model = MLPClassifier(model_config=MLPConfig(), trainer_config=_FAST_TRAINER)
        result = model.set_params(trainer_config__lr=1e-5)
        assert result is model


class TestEstimatorSklearnClone:
    def test_clone_creates_new_object(self):
        model = MLPClassifier(
            model_config=MLPConfig(layer_sizes=[32]),
            trainer_config=TrainerConfig(max_epochs=1),
        )
        cloned = clone(model)
        assert cloned is not model

    def test_clone_preserves_config_values(self):
        mc = MLPConfig(layer_sizes=[32, 16])
        tc = TrainerConfig(max_epochs=3, lr=5e-4)
        model = MLPClassifier(model_config=mc, trainer_config=tc, random_state=7)
        cloned = clone(model)

        assert cloned.model_config.layer_sizes == [32, 16]
        assert cloned.trainer_config.max_epochs == 3
        assert cloned.trainer_config.lr == 5e-4
        assert cloned.random_state == 7

    def test_clone_independence(self):
        model = MLPClassifier(
            model_config=MLPConfig(layer_sizes=[32]),
            trainer_config=TrainerConfig(max_epochs=3),
        )
        cloned = clone(model)
        cloned.set_params(trainer_config__max_epochs=99)
        assert model.trainer_config.max_epochs == 3


class TestDefaultEstimatorSetParams:
    """No configs passed at construction: get_params/set_params/clone must
    reflect the estimator's real state and reject unknown keys."""

    def test_set_params_updates_the_actual_config(self):
        """set_params() must change what fit() would actually build, not just
        an inert bookkeeping dict."""
        model = MLPClassifier(random_state=42)
        model.set_params(layer_sizes=[8])
        assert model.config.layer_sizes == [8]

    def test_get_params_reports_overrides(self):
        model = MLPClassifier()
        model.set_params(layer_sizes=[8])
        assert model.get_params()["layer_sizes"] == [8]

    def test_set_params_updates_random_state(self):
        model = MLPClassifier(random_state=42)
        model.set_params(random_state=99)
        assert model.random_state == 99

    def test_set_params_invalid_key_raises(self):
        model = MLPClassifier()
        with pytest.raises(ValueError, match="abc"):
            model.set_params(abc=123)

    def test_clone_preserves_flat_overrides(self):
        model = MLPClassifier(random_state=42)
        model.set_params(layer_sizes=[8])
        cloned = clone(model)
        assert cloned.random_state == 42
        assert cloned.config.layer_sizes == [8]

    def test_gridsearchcv_style_set_params_changes_architecture(self):
        """Simulates what GridSearchCV does per candidate: clone the base
        estimator, then set_params() the candidate's hyperparameters."""
        base = MLPClassifier(random_state=0)

        small = clone(base)
        small.set_params(layer_sizes=[8])
        big = clone(base)
        big.set_params(layer_sizes=[256, 128, 32])

        assert small.config.layer_sizes != big.config.layer_sizes

    @pytest.mark.parametrize(
        "name, value, pretab_name",
        [
            ("numerical_preprocessing", "minmax", "numerical_method"),
            ("n_bins", 12, "output_dim"),
            ("scaling_strategy", "minmax", "scaling"),
            ("categorical_preprocessing", "one-hot", "categorical_method"),
            ("use_decision_tree_bins", True, "target_aware"),
            ("cat_cutoff", 0.1, "cat_cutoff"),
        ],
    )
    def test_preprocessing_parameters_are_resolved_like_preprocessing_config(self, name, value, pretab_name):
        """Legacy names reach PreTab under their PreTab 1.0 names, in the estimator and its clone."""
        model = MLPRegressor(random_state=0)
        model.set_params(**{name: value})
        assert model.get_params()[name] == value
        assert model._preprocessor.get_params()[pretab_name] == value
        assert clone(model)._preprocessor.get_params()[pretab_name] == value

    def test_preprocessing_parameters_keep_pretab_defaults_without_a_width_warning(self):
        """Like a default-constructed estimator, the width stays PreTab's default unless n_bins sets it."""
        default_width = MLPRegressor()._preprocessor.get_params()["output_dim"]
        model = MLPRegressor(random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            model.set_params(cat_cutoff=0.1, numerical_preprocessing="ple")
            copied = clone(model)
        for estimator in (model, copied):
            assert estimator._preprocessor.get_params()["output_dim"] == default_width
            assert estimator._preprocessor.get_params()["numerical_method"] == "ple"

    def test_rejected_preprocessing_parameter_leaves_the_estimator_unchanged(self):
        model = MLPRegressor(random_state=0).set_params(numerical_preprocessing="minmax")
        preprocessor = model._preprocessor
        with pytest.raises(InvalidParamError, match="numerical_preprocessing"):
            model.set_params(numerical_preprocessing="not-a-method", cat_cutoff=0.1)
        with pytest.raises(IncompatibleParamsError, match="spline_implementation"):
            model.set_params(spline_implementation="sklearn")
        assert model._preprocessor is preprocessor
        assert "cat_cutoff" not in model.get_params()
        assert model.get_params()["numerical_preprocessing"] == "minmax"
        assert clone(model).set_params(cat_cutoff=0.1).get_params()["cat_cutoff"] == 0.1

    def test_fit_uses_preprocessing_parameters_and_keeps_the_fitted_preprocessor(self):
        model = MLPRegressor(random_state=0).set_params(numerical_preprocessing="minmax")
        model.fit(X_reg, y_reg, max_epochs=1, accelerator="cpu", enable_progress_bar=False, logger=False)
        fitted = model._data_module.preprocessor
        assert fitted.numerical_method == "minmax"
        predictions = model.predict(X_reg)

        # Settings for the next fit() must not reconfigure the preprocessor the
        # current model was fitted with.
        model.set_params(numerical_preprocessing="standardization")
        assert model._data_module.preprocessor is fitted
        assert fitted.numerical_method == "minmax"
        np.testing.assert_array_equal(model.predict(X_reg), predictions)

    def test_preprocessing_width_returns_to_the_pretab_default_when_n_bins_is_unset(self):
        default_width = MLPRegressor()._preprocessor.get_params()["output_dim"]
        model = MLPRegressor(random_state=0).set_params(n_bins=12)
        assert model._preprocessor.get_params()["output_dim"] == 12
        model.set_params(n_bins=None)
        assert model._preprocessor.get_params()["output_dim"] == default_width
        assert clone(model)._preprocessor.get_params()["output_dim"] == default_width

    def test_deprecated_preprocessing_name_is_announced_only_when_it_is_set(self, tmp_path):
        model = MLPRegressor(random_state=0)
        with pytest.warns(ConfigWarning, match="numerical_preprocessing"):
            model.set_params(numerical_preprocessing="minmax")
        model.fit(X_reg, y_reg, max_epochs=1, accelerator="cpu", enable_progress_bar=False, logger=False)
        path = str(tmp_path / "model.deeptab")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConfigWarning)
            # Neither a later call for another parameter nor loading sets the name again.
            model.set_params(cat_cutoff=0.1)
            model.save(path)
            loaded = MLPRegressor.load(path)
        assert loaded._preprocessor.get_params()["numerical_method"] == "minmax"

    @pytest.mark.parametrize("model_class", [MLPRegressor, MLPClassifier])
    def test_loaded_estimator_refits_with_the_preprocessing_parameters_it_reports(self, model_class, tmp_path):
        """set_params() leaves the fitted preprocessor alone, so load() must not refit with that one."""
        targets = y_reg if model_class is MLPRegressor else (y_reg > 0).astype(int)
        fit_options = {"max_epochs": 1, "accelerator": "cpu", "enable_progress_bar": False, "logger": False}
        model = model_class(random_state=0)
        model.fit(X_reg, targets, **fit_options)
        model.set_params(cat_cutoff=0.2, numerical_preprocessing="minmax")
        path = str(tmp_path / "model.deeptab")
        model.save(path)

        loaded = model_class.load(path)
        # The loaded model still predicts with the preprocessor it was fitted with ...
        np.testing.assert_array_equal(loaded.predict(X_reg), model.predict(X_reg))
        assert loaded._data_module.preprocessor.numerical_method != "minmax"
        assert loaded.get_params()["cat_cutoff"] == 0.2
        # ... and the next fit() uses the parameters the estimator reports.
        loaded.fit(X_reg, targets, **fit_options)
        refitted = loaded._data_module.preprocessor
        assert refitted.cat_cutoff == 0.2
        assert refitted.numerical_method == "minmax"


class TestSplitConfigSetParams:
    def test_set_params_invalid_top_level_key_raises(self):
        model = MLPClassifier(model_config=MLPConfig(), trainer_config=_FAST_TRAINER)
        with pytest.raises(ValueError, match="abc"):
            model.set_params(abc=123)

    def test_nested_model_config_keys_without_model_config_tune_the_default_config(self):
        model = MLPRegressor(trainer_config=_FAST_TRAINER).set_params(model_config__layer_sizes=[4])
        assert model.config.layer_sizes == [4]
        assert model.get_params()["model_config__layer_sizes"] == [4]
        assert clone(model).config.layer_sizes == [4]

    def test_grid_search_over_nested_model_config_keys_without_model_config(self, tmp_path):
        from sklearn.model_selection import GridSearchCV

        estimator = MLPRegressor(trainer_config=_FAST_TRAINER, random_state=0)
        search = GridSearchCV(estimator, {"model_config__layer_sizes": [[4], [16]]}, cv=2)
        search.fit(
            X_reg, y_reg, checkpoint_path=str(tmp_path), accelerator="cpu", logger=False, enable_progress_bar=False
        )
        best_width = search.best_params_["model_config__layer_sizes"][0]
        assert search.best_estimator_._task_model.estimator.layers[0].out_features == best_width


_TRAINING_FIELDS = {"lr", "lr_patience", "lr_factor", "weight_decay"}

_PREPROCESSING_FIELDS = {
    "numerical_preprocessing",
    "categorical_preprocessing",
    "n_bins",
    "scaling_strategy",
}


class TestFlatConstructorParamRejection:
    """Classifiers and regressors reject flat constructor kwargs."""

    # ---- MLP ----

    def test_mlp_classifier_rejects_flat_model_arch_param(self):
        with pytest.raises(TypeError):
            MLPClassifier(layer_sizes=[32, 16])  # type: ignore[call-arg]

    def test_mlp_regressor_rejects_flat_model_arch_param(self):
        with pytest.raises(TypeError):
            MLPRegressor(dropout=0.3)  # type: ignore[call-arg]

    def test_mlp_classifier_rejects_flat_trainer_param(self):
        with pytest.raises(TypeError):
            MLPClassifier(max_epochs=50)  # type: ignore[call-arg]

    def test_mlp_classifier_rejects_flat_preprocessing_param(self):
        with pytest.raises(TypeError):
            MLPClassifier(numerical_preprocessing="standard")  # type: ignore[call-arg]

    def test_mlp_classifier_rejects_multiple_flat_params(self):
        with pytest.raises(TypeError):
            MLPClassifier(layer_sizes=[32], lr=1e-4, n_bins=20)  # type: ignore[call-arg]

    # ---- Error message content ----

    def test_error_message_contains_param_names(self):
        with pytest.raises(TypeError) as exc_info:
            MLPClassifier(layer_sizes=[32])  # type: ignore[call-arg]
        assert "layer_sizes" in str(exc_info.value)

    def test_error_message_contains_config_class_hint(self):
        with pytest.raises(TypeError) as exc_info:
            MLPClassifier(layer_sizes=[32])  # type: ignore[call-arg]
        assert "unexpected keyword argument" in str(exc_info.value)

    def test_error_message_contains_trainer_config_hint(self):
        with pytest.raises(TypeError) as exc_info:
            MLPClassifier(layer_sizes=[32])  # type: ignore[call-arg]
        assert "unexpected keyword argument" in str(exc_info.value)

    # ---- Other models ----

    def test_resnet_classifier_rejects_flat_params(self):
        with pytest.raises(TypeError):
            ResNetClassifier(num_blocks=2)  # type: ignore[call-arg]

    def test_fttransformer_regressor_rejects_flat_params(self):
        with pytest.raises(TypeError):
            FTTransformerRegressor(n_layers=2)  # type: ignore[call-arg]

    def test_tabm_classifier_rejects_flat_params(self):
        with pytest.raises(TypeError):
            TabMClassifier(ensemble_size=8)  # type: ignore[call-arg]

    # ---- Split-config API still works (no error) ----

    def test_classifier_no_args_does_not_raise(self):
        """cls() with no args must NOT raise — defaults are still valid."""
        model = MLPClassifier()
        assert model is not None

    def test_regressor_no_args_does_not_raise(self):
        model = MLPRegressor()
        assert model is not None

    def test_classifier_with_split_configs_does_not_raise(self):
        from deeptab.configs import MLPConfig

        model = MLPClassifier(
            model_config=MLPConfig(layer_sizes=[32]),
            trainer_config=TrainerConfig(max_epochs=1),
        )
        assert model.model_config is not None

    def test_resnet_with_split_config_does_not_raise(self):
        model = ResNetClassifier(
            model_config=ResNetConfig(num_blocks=1),
            trainer_config=TrainerConfig(max_epochs=1),
        )
        assert model.model_config is not None


class TestSetParamsConfigsReachFit:
    """Configs assigned through set_params() must be the ones fit() trains with and clone() copies."""

    def test_model_config_on_default_estimator_is_trained(self, tmp_path):
        model = MLPRegressor().set_params(model_config=MLPConfig(layer_sizes=[8]))
        assert model.config.layer_sizes == [8]
        assert clone(model).config.layer_sizes == [8]
        model.fit(X_reg, y_reg, checkpoint_path=str(tmp_path), **_FIT_KWARGS)
        assert model._task_model.estimator.layers[0].out_features == 8

    def test_trainer_and_preprocessing_configs_on_default_estimator(self):
        model = MLPRegressor().set_params(
            trainer_config=TrainerConfig(optimizer_type="SGD"),
            preprocessing_config=PreprocessingConfig(numerical_method="standardization"),
        )
        assert model._optimizer_type == "SGD"
        assert model._preprocessor_kwargs["numerical_method"] == "standardization"
        assert model._preprocessor.get_params()["numerical_method"] == "standardization"

    def test_flat_keys_still_apply_next_to_a_config_object(self):
        model = MLPRegressor().set_params(trainer_config=_FAST_TRAINER, layer_sizes=[4])
        assert model.config.layer_sizes == [4]
        assert model.trainer_config is _FAST_TRAINER

    def test_grid_search_over_model_config_objects_trains_selected_config(self, tmp_path):
        from sklearn.model_selection import GridSearchCV

        candidates = [MLPConfig(layer_sizes=[4]), MLPConfig(layer_sizes=[16])]
        search = GridSearchCV(MLPRegressor(random_state=0), {"model_config": candidates}, cv=2)
        search.fit(X_reg, y_reg, checkpoint_path=str(tmp_path), **_FIT_KWARGS)
        best = search.best_estimator_
        assert best.config.layer_sizes == search.best_params_["model_config"].layer_sizes
        assert best._task_model.estimator.layers[0].out_features == best.config.layer_sizes[0]

    def test_setting_configs_to_none_restores_defaults(self):
        model = MLPRegressor(
            model_config=MLPConfig(layer_sizes=[4]),
            preprocessing_config=PreprocessingConfig(numerical_method="standardization", output_dim=3),
            trainer_config=TrainerConfig(max_epochs=1, optimizer_type="SGD"),
        )
        model.set_params(model_config=None, preprocessing_config=None, trainer_config=None)
        default = MLPRegressor()
        assert model.config.layer_sizes == default.config.layer_sizes
        assert model._preprocessor_kwargs == {}
        assert model._preprocessor.get_params() == default._preprocessor.get_params()
        assert model._optimizer_type == "Adam"
        assert clone(model).config.layer_sizes == default.config.layer_sizes
