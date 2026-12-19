"""Tests for estimator input validation."""

import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize("family", ["inversegamma", "lognormal"])
@pytest.mark.parametrize("invalid_target", [0.0, -1.0])
def test_lss_rejects_non_positive_targets_before_building(family, invalid_target):
    from deeptab.core.exceptions import DataError
    from deeptab.models import MLPLSS

    features = np.ones((6, 2))
    targets = np.array([1.0, 2.0, invalid_target, 3.0, 4.0, 5.0])
    model = MLPLSS()
    with pytest.raises(DataError, match="strictly positive"):
        model.fit(features, targets, family=family, max_epochs=1)
    assert model._data_module is None
    assert model._built is False


@pytest.mark.parametrize(
    "family, invalid_target",
    [("poisson", 1.5), ("negativebinom", 2.5), ("zip", 0.5), ("tweedie", -1.0), ("beta", 1.0)],
)
def test_lss_rejects_targets_outside_family_support_before_building(family, invalid_target):
    from deeptab.core.exceptions import DataError
    from deeptab.models import MLPLSS

    features = np.ones((6, 2))
    targets = np.array([0.0, 1.0, invalid_target, 0.0, 1.0, 0.0])
    if family == "beta":
        targets = np.array([0.2, 0.4, invalid_target, 0.6, 0.8, 0.5])
    model = MLPLSS()
    with pytest.raises(DataError, match=f"family='{family}'"):
        model.fit(features, targets, family=family, max_epochs=1)
    assert model._data_module is None
    assert model._built is False


class TestEdgeCaseInputs:
    """fit() with input shapes that previously crashed instead of failing cleanly or working."""

    @pytest.mark.parametrize("method", ["fit", "build_model"])
    @pytest.mark.parametrize("label", [0, 1, "only"])
    def test_single_class_is_rejected_before_building(self, method, label):
        from deeptab.models import MLPClassifier

        model = MLPClassifier()
        with pytest.raises(ValueError, match="at least 2 classes"):
            getattr(model, method)(np.ones((6, 2)), np.full(6, label))
        assert model._data_module is None
        assert model._task_model is None
        assert not model._built
        assert not hasattr(model, "classes_")

    @pytest.mark.parametrize("string_labels", [False, True])
    def test_fit_with_rare_class_only_in_unstratified_validation(self, string_labels, tmp_path):
        from sklearn.model_selection import train_test_split

        from deeptab.configs import MLPConfig, TrainerConfig
        from deeptab.data import TabularDataModule
        from deeptab.models import MLPClassifier

        features = np.random.default_rng(0).normal(size=(30, 2))
        targets = np.tile([0, 1], 15)
        _, validation_indices = train_test_split(np.arange(30), test_size=0.2, random_state=42)
        targets[validation_indices[0]] = 2
        if string_labels:
            targets = np.array(["common", "other", "rare"])[targets]
        model = MLPClassifier(
            model_config=MLPConfig(layer_sizes=[16]),
            trainer_config=TrainerConfig(max_epochs=1, batch_size=8, checkpoint_path=str(tmp_path)),
            random_state=42,
        )
        model.fit(features, targets, stratify=False, accelerator="cpu", logger=False, enable_progress_bar=False)
        assert isinstance(model._data_module, TabularDataModule)
        assert model._data_module.num_classes == 3
        assert model._data_module.y_train is not None
        assert len(np.unique(model._data_module.y_train)) == 2
        probabilities = model.predict_proba(features)
        assert probabilities.shape == (30, 3)
        assert np.isfinite(probabilities).all()

    def test_duplicate_columns_raise_duplicate_columns_error(self):
        from deeptab.core.exceptions import DuplicateColumnsError
        from deeptab.models import MLPRegressor

        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.standard_normal(40), "b": rng.standard_normal(40)})
        X.columns = ["a", "a"]
        y = rng.standard_normal(40)

        with pytest.raises(DuplicateColumnsError, match="a"):
            MLPRegressor().fit(X, y, max_epochs=1, batch_size=16)

    def test_list_of_lists_input_fits_successfully(self):
        from deeptab.models import MLPRegressor

        rng = np.random.default_rng(0)
        X = [[float(rng.standard_normal()), float(rng.standard_normal())] for _ in range(40)]
        y = list(rng.standard_normal(40))

        model = MLPRegressor()
        model.fit(X, y, max_epochs=1, batch_size=16)
        preds = model.predict(X)
        assert preds.shape == (40,)

    def test_all_missing_column_fits_and_predicts(self):
        from deeptab.models import MLPRegressor

        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.standard_normal(40), "allnan": np.full(40, np.nan)})
        y = rng.standard_normal(40)

        model = MLPRegressor()
        with pytest.warns(match="entirely NaN"):
            model.fit(X, y, max_epochs=1, batch_size=16)
        preds = model.predict(X)
        assert preds.shape == (40,)

    @pytest.mark.parametrize("estimator_name", ["MLPClassifier", "MLPRegressor", "MLPLSS"])
    def test_unnamed_validation_features_for_named_frame_are_rejected_before_building(self, estimator_name):
        """An array X_val for a DataFrame X used to pass preflight and crash inside the
        fitted preprocessor's column transformer after the model had been rebuilt."""
        import deeptab.models as models
        from deeptab.core.exceptions import ColumnNameError

        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.standard_normal((48, 3)), columns=pd.Index(["a", "b", "c"]))
        y = rng.integers(0, 2, 48) if estimator_name == "MLPClassifier" else rng.standard_normal(48)
        options = {"family": "normal"} if estimator_name == "MLPLSS" else {}

        model = getattr(models, estimator_name)()
        with pytest.raises(ColumnNameError, match=r"Missing : \['a', 'b', 'c'\]"):
            model.fit(X.iloc[:32], y[:32], X_val=X.iloc[32:].to_numpy(), y_val=y[32:], max_epochs=1, **options)
        assert model._data_module is None
        assert model._task_model is None
        assert not model._built

    def test_named_validation_frame_for_array_training_data_fits(self, tmp_path):
        from deeptab.configs import TrainerConfig
        from deeptab.models import MLPRegressor

        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.standard_normal((48, 3)), columns=pd.Index(["a", "b", "c"]))
        y = rng.standard_normal(48)

        model = MLPRegressor(
            trainer_config=TrainerConfig(max_epochs=1, batch_size=16, checkpoint_path=str(tmp_path)), random_state=0
        )
        model.fit(
            X.iloc[:32].to_numpy(),
            y[:32],
            X_val=X.iloc[32:],
            y_val=y[32:],
            accelerator="cpu",
            logger=False,
            enable_progress_bar=False,
        )
        expected = model.predict(X.iloc[:5].to_numpy())
        assert expected.shape == (5,)
        assert np.isfinite(expected).all()
        np.testing.assert_array_equal(model.predict(X.iloc[:5]), expected)
        assert list(X.columns) == ["a", "b", "c"]

    def test_loaded_array_model_continues_with_named_frames(self, tmp_path):
        from deeptab.configs import TrainerConfig
        from deeptab.models import MLPRegressor

        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.standard_normal((48, 3)), columns=pd.Index(["a", "b", "c"]))
        y = rng.standard_normal(48)
        options = {"accelerator": "cpu", "logger": False, "enable_progress_bar": False}
        model = MLPRegressor(
            trainer_config=TrainerConfig(max_epochs=1, batch_size=16, checkpoint_path=str(tmp_path)), random_state=0
        )
        model.fit(X.to_numpy(), y, **options)

        loaded = MLPRegressor.load(model.save(str(tmp_path / "positional.deeptab")))
        loaded.fit(X.iloc[:32], y[:32], X_val=X.iloc[32:], y_val=y[32:], rebuild=False, **options)
        expected = loaded.predict(X.iloc[:5].to_numpy())
        assert expected.shape == (5,)
        assert np.isfinite(expected).all()
        np.testing.assert_array_equal(loaded.predict(X.iloc[:5]), expected)


class TestIntegerColumnLabels:
    """Integer column labels that are not 0..n-1 used to be read by position for
    selection but by label for type detection, crashing or encoding the wrong column."""

    @staticmethod
    def _fit_predict(features, targets):
        from deeptab.configs import TrainerConfig
        from deeptab.models import MLPRegressor

        model = MLPRegressor(trainer_config=TrainerConfig(max_epochs=1, batch_size=32), random_state=0)
        model.fit(features, targets, accelerator="cpu", logger=False, enable_progress_bar=False)
        return model, model.predict(features)

    def test_frame_after_dropping_a_positional_column(self):
        rng = np.random.default_rng(0)
        data = pd.DataFrame(rng.normal(size=(96, 4)))
        features, targets = data.drop(columns=0), data[0].to_numpy()
        _, predictions = self._fit_predict(features, targets)
        _, expected = self._fit_predict(features.rename(columns=str), targets)
        np.testing.assert_allclose(predictions, expected, rtol=1e-5)

    def test_reordered_integer_labels_keep_column_types(self):
        rng = np.random.default_rng(0)
        colours = np.array(["red", "green", "blue"])
        codes = rng.integers(0, 3, 96)
        features = pd.DataFrame({1: rng.normal(size=96), 0: colours[codes]})
        targets = features[1].to_numpy() * 3 + codes
        model, predictions = self._fit_predict(features, targets)
        string_model, expected = self._fit_predict(features.rename(columns=str), targets)
        assert model._data_module is not None
        assert string_model._data_module is not None
        categorical = model._data_module.cat_feature_info
        string_categorical = string_model._data_module.cat_feature_info
        assert categorical
        assert string_categorical
        assert [info["categories"] for info in categorical.values()] == [
            info["categories"] for info in string_categorical.values()
        ]
        np.testing.assert_allclose(predictions, expected, rtol=1e-5)


def _fit_with_a_categorical_column_passed_through(estimator_name, column):
    import deeptab.models as models
    from deeptab.configs import PreprocessingConfig, TrainerConfig

    rng = np.random.default_rng(0)
    features = pd.DataFrame(
        {
            "amount": rng.normal(size=80),
            "city": rng.choice(["x", "y", "z"], size=80),
            "tier": rng.choice([10, 20, 30], size=80),
        }
    )
    model = getattr(models, estimator_name)(
        # cat_cutoff=0.1 makes the three-valued integer column categorical.
        preprocessing_config=PreprocessingConfig(feature_preprocessing={column: "none"}, output_dim=4, cat_cutoff=0.1),
        trainer_config=TrainerConfig(max_epochs=1, batch_size=32),
        random_state=0,
    )
    model.fit(
        features,
        features["amount"].to_numpy(),
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    return model, features


@pytest.mark.parametrize("estimator_name", ["MLPRegressor", "FTTransformerRegressor"])
def test_fit_rejects_feature_preprocessing_none_on_a_string_column(estimator_name):
    """A per-column 'none' on a string column fails with a named config error, not a tensor crash."""
    from deeptab.core.exceptions import InvalidParamError

    with pytest.raises(InvalidParamError, match="non-numeric"):
        _fit_with_a_categorical_column_passed_through(estimator_name, "city")


def test_fit_with_feature_preprocessing_none_names_the_column_an_embedding_cannot_use():
    """A model that embeds its features cannot size an embedding for raw integer codes."""
    with pytest.raises(ValueError, match="'tier' has no category count"):
        _fit_with_a_categorical_column_passed_through("FTTransformerRegressor", "tier")


def test_fit_with_feature_preprocessing_none_keeps_integer_codes_for_models_without_embeddings():
    """A model that reads its features directly keeps training on the raw integer codes."""
    model, features = _fit_with_a_categorical_column_passed_through("MLPRegressor", "tier")
    assert np.isfinite(np.asarray(model.predict(features))).all()
