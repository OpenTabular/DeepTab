"""Tests for random state."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from deeptab.core.reproducibility import seed_context, set_seed

SEED = 42

ALT_SEED = 99

N_SAMPLES = 120

N_FEATURES = 5

_FIT_KWARGS: dict[str, Any] = {"max_epochs": 3, "batch_size": 32}


class TestSetSeedPrimitives:
    """set_seed correctly seeds each individual RNG layer."""

    @pytest.mark.smoke
    def test_torch_cpu(self):
        """Same seed → identical CPU tensors."""
        set_seed(SEED)
        t1 = torch.randn(20)
        set_seed(SEED)
        t2 = torch.randn(20)
        assert torch.equal(t1, t2), "torch.randn should be identical after re-seeding"

    def test_numpy_legacy(self):
        """Same seed → identical numpy arrays (legacy RNG)."""
        set_seed(SEED)
        a1 = np.random.randn(20)
        set_seed(SEED)
        a2 = np.random.randn(20)
        np.testing.assert_array_equal(a1, a2)

    def test_python_random(self):
        """Same seed → identical Python random floats."""
        import random

        set_seed(SEED)
        v1 = [random.random() for _ in range(20)]  # noqa: S311
        set_seed(SEED)
        v2 = [random.random() for _ in range(20)]  # noqa: S311
        assert v1 == v2

    def test_different_seeds_differ_torch(self):
        """Different seeds produce different tensors."""
        set_seed(SEED)
        t1 = torch.randn(20)
        set_seed(ALT_SEED)
        t2 = torch.randn(20)
        assert not torch.equal(t1, t2), "Different seeds should yield different tensors"

    @pytest.mark.smoke
    def test_invalid_seed_raises(self):
        """Negative seeds raise ValueError."""
        with pytest.raises(ValueError, match="non-negative integer"):
            set_seed(-1)

    @pytest.mark.parametrize(
        "seed", [np.int64(SEED), np.uint32(SEED), np.int32(SEED)], ids=["int64", "uint32", "int32"]
    )
    def test_numpy_integer_seed_matches_python_int(self, seed):
        set_seed(SEED)
        expected = torch.randn(5)
        set_seed(seed)
        torch.testing.assert_close(torch.randn(5), expected)

    @pytest.mark.parametrize("seed", [1.0, "7", np.float64(7.0)], ids=["float", "str", "float64"])
    def test_non_integer_seed_is_still_rejected(self, seed):
        with pytest.raises(ValueError, match="non-negative integer"):
            set_seed(seed)


class TestSeedContext:
    """seed_context is a functional equivalent of set_seed used as a 'with' block."""

    def test_context_torch(self):
        """Context manager produces the same sequence as set_seed."""
        with seed_context(SEED):
            t1 = torch.randn(20)
        with seed_context(SEED):
            t2 = torch.randn(20)
        assert torch.equal(t1, t2)

    def test_context_numpy(self):
        with seed_context(SEED):
            a1 = np.random.randn(20)
        with seed_context(SEED):
            a2 = np.random.randn(20)
        np.testing.assert_array_equal(a1, a2)


_has_cuda = torch.cuda.is_available()

_has_mps = hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

_skip_no_cuda = pytest.mark.skipif(not _has_cuda, reason="CUDA not available on this host")

_skip_no_mps = pytest.mark.skipif(not _has_mps, reason="MPS not available on this host")


def test_estimator_accepts_numpy_integer_random_state():
    import pandas as pd

    from deeptab.configs import TrainerConfig
    from deeptab.models import MLPRegressor

    features = pd.DataFrame({"a": np.linspace(-1.0, 1.0, 64), "b": np.linspace(1.0, -1.0, 64)})
    targets = features["a"].to_numpy()
    fit_kwargs: dict[str, Any] = {"accelerator": "cpu", "logger": False, "enable_progress_bar": False}
    predictions = []
    for seed in (np.int64(SEED), SEED):
        model = MLPRegressor(trainer_config=TrainerConfig(max_epochs=1, batch_size=16), random_state=seed)
        predictions.append(model.fit(features, targets, **fit_kwargs).predict(features))
    np.testing.assert_array_equal(predictions[0], predictions[1])


@pytest.mark.parametrize("seed", [1.5, "7"], ids=["float", "str"])
def test_datamodule_rejects_non_integer_random_state(seed):
    from deeptab.data import TabularDataModule

    with pytest.raises(TypeError, match="random_state must be an integer"):
        TabularDataModule(preprocessor=None, batch_size=16, shuffle=False, regression=True, random_state=seed)


def test_datamodule_converts_numpy_integer_random_state():
    from deeptab.data import TabularDataModule

    datamodule = TabularDataModule(
        preprocessor=None, batch_size=16, shuffle=False, regression=True, random_state=np.int64(SEED)
    )
    assert type(datamodule.random_state) is int
    assert datamodule.random_state == SEED


# ---------------------------------------------------------------------------
# One default: random_state=None, resolved like fit() resolves it
# ---------------------------------------------------------------------------

_TASKS = ["classifier", "regressor", "lss"]


def _seed_problem(task: str):
    import pandas as pd

    rng = np.random.default_rng(3)
    features = pd.DataFrame(
        rng.normal(size=(N_SAMPLES, N_FEATURES)), columns=pd.Index([f"x{i}" for i in range(N_FEATURES)])
    )
    signal = features["x0"].to_numpy()
    targets = (signal > 0).astype(int) if task == "classifier" else signal
    return features, targets


def _seed_estimator(task: str, **options: Any):
    from deeptab.configs import MLPConfig, PreprocessingConfig
    from deeptab.models import MLPLSS, MLPClassifier, MLPRegressor

    estimator = {"classifier": MLPClassifier, "regressor": MLPRegressor, "lss": MLPLSS}[task]
    return estimator(
        model_config=MLPConfig(layer_sizes=[8]),
        preprocessing_config=PreprocessingConfig(numerical_method="standardization", output_dim=7),
        **options,
    )


def _validation_rows(model) -> np.ndarray:
    return np.sort(model._data_module.X_val.index.to_numpy())


@pytest.mark.parametrize("task", _TASKS)
def test_build_model_random_state_defaults_to_none(task):
    import inspect

    model = _seed_estimator(task)
    assert inspect.signature(model.build_model).parameters["random_state"].default is None
    assert inspect.signature(model.fit).parameters["random_state"].default is None
    assert inspect.signature(type(model).__init__).parameters["random_state"].default is None


def test_datamodule_random_state_defaults_to_none():
    import inspect

    from deeptab.data import TabularDataModule

    for method in (TabularDataModule.__init__, TabularDataModule.preprocess_data):
        assert inspect.signature(method).parameters["random_state"].default is None


@pytest.mark.parametrize("task", _TASKS)
def test_build_model_uses_the_constructor_random_state(task):
    features, targets = _seed_problem(task)
    from_constructor = _seed_estimator(task, random_state=SEED).build_model(features, targets)
    explicit = _seed_estimator(task).build_model(features, targets, random_state=SEED)
    np.testing.assert_array_equal(_validation_rows(from_constructor), _validation_rows(explicit))
    assert from_constructor._data_module.random_state == SEED


@pytest.mark.parametrize("task", _TASKS)
def test_build_model_argument_wins_over_the_constructor_random_state(task):
    features, targets = _seed_problem(task)
    overridden = _seed_estimator(task, random_state=SEED).build_model(features, targets, random_state=ALT_SEED)
    explicit = _seed_estimator(task).build_model(features, targets, random_state=ALT_SEED)
    np.testing.assert_array_equal(_validation_rows(overridden), _validation_rows(explicit))
    assert overridden._data_module.random_state == ALT_SEED


def _seed_fit_options(task: str) -> dict[str, Any]:
    options: dict[str, Any] = {
        "accelerator": "cpu",
        "logger": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
    }
    if task == "lss":
        options["family"] = "normal"
    return options


def _seed_trainer(tmp_path):
    from deeptab.configs import TrainerConfig

    return TrainerConfig(max_epochs=1, batch_size=32, checkpoint_path=str(tmp_path))


@pytest.mark.parametrize("task", _TASKS)
def test_rebuilding_fit_draws_the_same_validation_rows_as_build_model(task, tmp_path):
    features, targets = _seed_problem(task)
    built = _seed_estimator(task).build_model(features, targets, random_state=SEED)
    fitted = _seed_estimator(task, random_state=SEED, trainer_config=_seed_trainer(tmp_path))
    fitted.fit(features, targets, **_seed_fit_options(task))
    np.testing.assert_array_equal(_validation_rows(fitted), _validation_rows(built))


@pytest.mark.parametrize("task", _TASKS)
def test_fit_without_rebuild_keeps_the_preprocessor_fitted_on_the_constructor_seed_partition(task, tmp_path):
    features, targets = _seed_problem(task)
    reference = _seed_estimator(task).build_model(features, targets, random_state=SEED)
    model = _seed_estimator(task, random_state=SEED, trainer_config=_seed_trainer(tmp_path))
    model.build_model(features, targets)
    model.fit(features, targets, rebuild=False, **_seed_fit_options(task))
    assert model._data_module.preprocessor.fingerprint_ == reference._data_module.preprocessor.fingerprint_


@pytest.mark.parametrize("task", _TASKS)
def test_build_model_without_any_random_state_leaves_the_split_unseeded(task, monkeypatch):
    import deeptab.data.datamodule as datamodule

    seeds: list[Any] = []
    split = datamodule.train_test_split

    def recording_split(*arrays, **options):
        seeds.append(options["random_state"])
        return split(*arrays, **options)

    monkeypatch.setattr(datamodule, "train_test_split", recording_split)
    features, targets = _seed_problem(task)
    model = _seed_estimator(task).build_model(features, targets)
    assert seeds == [None]
    assert model._data_module.random_state is None


@pytest.mark.parametrize(
    ("module_seed", "split_seed", "expected"),
    [(SEED, None, SEED), (SEED, ALT_SEED, ALT_SEED), (None, ALT_SEED, ALT_SEED), (None, None, None)],
    ids=["module", "argument-wins", "argument-only", "unseeded"],
)
def test_preprocess_data_falls_back_to_the_module_random_state(module_seed, split_seed, expected, monkeypatch):
    from pretab.preprocessor import Preprocessor

    import deeptab.data.datamodule as datamodule_module
    from deeptab.data import TabularDataModule

    seeds: list[Any] = []
    split = datamodule_module.train_test_split

    def recording_split(*arrays, **options):
        seeds.append(options["random_state"])
        return split(*arrays, **options)

    monkeypatch.setattr(datamodule_module, "train_test_split", recording_split)
    features, targets = _seed_problem("regressor")
    datamodule = TabularDataModule(Preprocessor(), 16, False, True, random_state=module_seed)
    datamodule.preprocess_data(features, targets, random_state=split_seed)
    assert seeds == [expected]
