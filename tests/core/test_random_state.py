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

    def test_largest_32_bit_seed_is_accepted(self):
        set_seed(2**32 - 1)
        expected = torch.randn(3)
        set_seed(np.uint32(2**32 - 1))  # type: ignore[arg-type]  # NumPy integers are accepted at runtime
        torch.testing.assert_close(torch.randn(3), expected)

    @pytest.mark.parametrize("seed", [-1, 2**32, 2**64, 1.5], ids=["negative", "2**32", "2**64", "float"])
    def test_rejected_seed_leaves_every_rng_untouched(self, seed, monkeypatch):
        import os
        import random

        monkeypatch.setenv("PYTHONHASHSEED", "11")
        random.seed(11)
        np.random.seed(11)
        torch.manual_seed(11)
        # legacy=False returns a dict, typed the same by every supported NumPy version.
        numpy_state = np.random.get_state(legacy=False)
        python_state, torch_state = random.getstate(), torch.get_rng_state()

        with pytest.raises(ValueError, match=r"non-negative integer no greater than 2\*\*32 - 1"):
            set_seed(seed)

        assert os.environ["PYTHONHASHSEED"] == "11"
        assert random.getstate() == python_state
        numpy_state_after = np.random.get_state(legacy=False)
        np.testing.assert_array_equal(numpy_state_after["state"]["key"], numpy_state["state"]["key"])
        assert numpy_state_after["state"]["pos"] == numpy_state["state"]["pos"]
        assert torch.equal(torch.get_rng_state(), torch_state)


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
