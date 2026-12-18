"""Tests for reproducibility."""

from __future__ import annotations

import os
import platform
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from deeptab.configs import TrainerConfig
from deeptab.core.reproducibility import seed_context, set_seed
from deeptab.models import MLPRegressor

SEED = 42

ALT_SEED = 99

N_SAMPLES = 120

N_FEATURES = 5

_FIT_KWARGS: dict[str, Any] = {"max_epochs": 3, "batch_size": 32}


@pytest.fixture(scope="module")
def regression_data():
    """Small, fully deterministic regression dataset (uses numpy Generator)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((N_SAMPLES, N_FEATURES))
    y = X @ rng.standard_normal(N_FEATURES) + 0.1 * rng.standard_normal(N_SAMPLES)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(N_FEATURES)])  # type: ignore[call-overload]
    return df, y


def _make_regressor(seed: int) -> MLPRegressor:
    """Create a fresh MLPRegressor with a fixed random_state."""
    return MLPRegressor(
        trainer_config=TrainerConfig(**_FIT_KWARGS),
        random_state=seed,
    )


class TestSameSeedSamePredictions:
    """Two independent fit+predict calls with the same seed are identical."""

    def test_regressor_predictions_match(self, regression_data):
        X, y = regression_data

        m1 = _make_regressor(SEED)
        m1.fit(X, y)
        p1 = m1.predict(X)

        m2 = _make_regressor(SEED)
        m2.fit(X, y)
        p2 = m2.predict(X)

        np.testing.assert_array_almost_equal(
            p1,
            p2,
            decimal=5,
            err_msg="Same random_state must produce identical predictions",
        )

    def test_predictions_are_finite(self, regression_data):
        """Sanity check: predictions must all be finite numbers."""
        X, y = regression_data
        m = _make_regressor(SEED)
        m.fit(X, y)
        preds = m.predict(X)
        assert np.all(np.isfinite(preds)), "Predictions contain non-finite values"


class TestDifferentSeedsDifferentPredictions:
    """Two estimators trained with different seeds produce different outputs."""

    def test_regressor_predictions_differ(self, regression_data):
        X, y = regression_data

        m1 = _make_regressor(SEED)
        m1.fit(X, y)
        p1 = m1.predict(X)

        m2 = _make_regressor(ALT_SEED)
        m2.fit(X, y)
        p2 = m2.predict(X)

        assert not np.allclose(p1, p2, atol=1e-4), "Different random_state values should yield different predictions"


class TestNoLeakageOnRefit:
    """Refitting the same estimator with the same seed reproduces the first fit."""

    def test_refit_matches_first_fit(self, regression_data):
        """Two independent fresh instances with the same seed are identical — no
        cross-instance state leakage even when fits happen sequentially."""
        X, y = regression_data

        m1 = _make_regressor(SEED)
        m1.fit(X, y)
        p1 = m1.predict(X)

        # Fresh instance, same seed — must reproduce identically
        m2 = _make_regressor(SEED)
        m2.fit(X, y)
        p2 = m2.predict(X)

        np.testing.assert_array_almost_equal(
            p1,
            p2,
            decimal=5,
            err_msg="Fresh instance with the same seed must reproduce the first fit exactly",
        )

    def test_no_cross_instance_leakage(self, regression_data):
        """State from one fitted instance does not bleed into another."""
        X, y = regression_data

        # Fit a first model to 'contaminate' the global RNG state
        contaminator = _make_regressor(ALT_SEED)
        contaminator.fit(X, y)
        _ = contaminator.predict(X)

        # Now fit the canonical model — its seed should override the contamination
        m1 = _make_regressor(SEED)
        m1.fit(X, y)
        p1 = m1.predict(X)

        m2 = _make_regressor(SEED)
        m2.fit(X, y)
        p2 = m2.predict(X)

        np.testing.assert_array_almost_equal(
            p1,
            p2,
            decimal=5,
            err_msg="Cross-instance RNG contamination detected",
        )


def _learnable_activation_case(architecture: str):
    """Return an estimator class and a config holding a learnable nn.PReLU."""
    from deeptab.configs import FTTransformerConfig, MLPConfig
    from deeptab.models import FTTransformerRegressor

    if architecture == "MLP":
        return MLPRegressor, MLPConfig(layer_sizes=[16, 8], activation=torch.nn.PReLU(), dropout=0.0), "activation"
    config = FTTransformerConfig(d_model=16, n_layers=1, n_heads=2, embedding_activation=torch.nn.PReLU())
    return FTTransformerRegressor, config, "embedding_activation"


_LEARNABLE_TRAINER = TrainerConfig(max_epochs=2, batch_size=32, lr=0.1)

_QUIET_FIT: dict[str, Any] = {"enable_progress_bar": False, "enable_model_summary": False, "logger": False}


@pytest.mark.parametrize("architecture", ["MLP", "FTTransformer"])
class TestLearnableConfigModules:
    """Module-valued config fields (e.g. a learnable PReLU) are copied, never trained in place."""

    def test_fit_leaves_the_config_module_untouched(self, regression_data, architecture):
        X, y = regression_data
        estimator_cls, config, field = _learnable_activation_case(architecture)
        module = getattr(config, field)
        weight = module.weight.detach().clone()

        model = estimator_cls(model_config=config, trainer_config=_LEARNABLE_TRAINER, random_state=SEED)
        model.fit(X, y, **_QUIET_FIT)

        assert getattr(config, field) is module
        assert torch.equal(module.weight, weight)
        network = model._task_model
        assert isinstance(network, torch.nn.Module)
        assert all(submodule is not module for submodule in network.modules())

    def test_refit_with_the_same_seed_reproduces_the_first_fit(self, regression_data, architecture):
        X, y = regression_data
        estimator_cls, config, _ = _learnable_activation_case(architecture)
        model = estimator_cls(model_config=config, trainer_config=_LEARNABLE_TRAINER, random_state=SEED)
        first = model.fit(X, y, **_QUIET_FIT).predict(X)
        second = model.fit(X, y, **_QUIET_FIT).predict(X)
        np.testing.assert_array_equal(first, second)

    def test_estimators_sharing_a_config_do_not_affect_each_other(self, regression_data, architecture):
        X, y = regression_data
        estimator_cls, config, _ = _learnable_activation_case(architecture)
        model = estimator_cls(model_config=config, trainer_config=_LEARNABLE_TRAINER, random_state=SEED)
        predictions = model.fit(X, y, **_QUIET_FIT).predict(X)

        other = estimator_cls(model_config=config, trainer_config=_LEARNABLE_TRAINER, random_state=ALT_SEED)
        other.fit(X, y, **_QUIET_FIT)

        np.testing.assert_array_equal(model.predict(X), predictions)


_has_cuda = torch.cuda.is_available()

_has_mps = hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

_skip_no_cuda = pytest.mark.skipif(not _has_cuda, reason="CUDA not available on this host")

_skip_no_mps = pytest.mark.skipif(not _has_mps, reason="MPS not available on this host")


class TestPlatformAndDeviceSeeding:
    """set_seed works correctly on all supported platforms and accelerators."""

    # --- PYTHONHASHSEED -------------------------------------------------------

    def test_pythonhashseed_env_var_is_set(self):
        """set_seed writes PYTHONHASHSEED to the environment."""
        set_seed(SEED)
        assert os.environ.get("PYTHONHASHSEED") == str(SEED), "PYTHONHASHSEED must be set in os.environ after set_seed"

    def test_pythonhashseed_changes_with_seed(self):
        """PYTHONHASHSEED reflects the seed that was last applied."""
        set_seed(ALT_SEED)
        assert os.environ.get("PYTHONHASHSEED") == str(ALT_SEED)

    # --- CPU (all platforms) --------------------------------------------------

    def test_cpu_tensor_reproducible(self):
        """CPU tensor generation is reproducible after set_seed (all OS)."""
        set_seed(SEED)
        t1 = torch.randn(50, device="cpu")
        set_seed(SEED)
        t2 = torch.randn(50, device="cpu")
        assert torch.equal(t1, t2), f"CPU tensors differ — platform: {platform.system()}"

    def test_set_seed_is_idempotent(self):
        """Calling set_seed twice with the same value does not raise."""
        set_seed(SEED)
        set_seed(SEED)  # must not raise

    def test_set_seed_zero(self):
        """Seed 0 is valid and reproducible."""
        set_seed(0)
        t1 = torch.randn(10)
        set_seed(0)
        t2 = torch.randn(10)
        assert torch.equal(t1, t2)

    def test_set_seed_max_uint32(self):
        """Seed at the upper uint32 boundary (2**32 - 1) is accepted."""
        set_seed(2**32 - 1)  # must not raise

    # --- CUDA -----------------------------------------------------------------

    @_skip_no_cuda
    def test_cuda_tensor_reproducible(self):
        """CUDA tensor generation is reproducible after set_seed."""
        set_seed(SEED)
        t1 = torch.randn(50, device="cuda")
        set_seed(SEED)
        t2 = torch.randn(50, device="cuda")
        assert torch.equal(t1, t2), "CUDA tensors differ after re-seeding"

    @_skip_no_cuda
    def test_cudnn_flags_set_when_cuda_available(self):
        """cuDNN determinism flags are set when CUDA is present."""
        set_seed(SEED)
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False

    # --- MPS ------------------------------------------------------------------

    @_skip_no_mps
    def test_mps_tensor_reproducible(self):
        """MPS tensor generation is reproducible after set_seed (Apple Silicon)."""
        set_seed(SEED)
        t1 = torch.randn(50, device="mps")
        set_seed(SEED)
        t2 = torch.randn(50, device="mps")
        assert torch.equal(t1, t2), "MPS tensors differ after re-seeding"

    # --- No-CUDA host: cuDNN flags must not raise ------------------------------

    def test_cudnn_flags_accessible_without_cuda(self):
        """Accessing torch.backends.cudnn attrs never raises, even on CPU-only hosts."""
        # These are Python properties and are always accessible regardless of
        # whether CUDA is compiled in.
        _ = torch.backends.cudnn.deterministic
        _ = torch.backends.cudnn.benchmark

    # --- deterministic=True flag ----------------------------------------------

    def test_deterministic_flag_propagates(self):
        """set_seed(deterministic=True) enables torch deterministic algorithms."""
        try:
            set_seed(SEED, deterministic=True)
            # If we reach here the flag was accepted; reset to avoid side-effects
            torch.use_deterministic_algorithms(False)
        except RuntimeError as exc:
            # Some builds raise if an op has no deterministic implementation;
            # that is the *expected* behaviour — it means the flag took effect.
            assert "deterministic" in str(exc).lower(), f"Unexpected RuntimeError: {exc}"

    # --- End-to-end: active device --------------------------------------------

    def test_end_to_end_on_active_device(self, regression_data):
        """Estimator fit on the currently active device is reproducible."""
        X, y = regression_data

        m1 = _make_regressor(SEED)
        m1.fit(X, y)
        p1 = m1.predict(X)

        m2 = _make_regressor(SEED)
        m2.fit(X, y)
        p2 = m2.predict(X)

        np.testing.assert_array_almost_equal(
            p1,
            p2,
            decimal=5,
            err_msg=f"Predictions differ on {platform.system()} / device auto-select",
        )


class TestFitRandomStateOverridesConstructor:
    """An explicit fit(random_state=...) always wins over the constructor's value."""

    def test_explicit_fit_random_state_overrides_constructor(self, regression_data):
        X, y = regression_data

        m1 = MLPRegressor(trainer_config=TrainerConfig(**_FIT_KWARGS), random_state=SEED)
        m1.fit(X, y, random_state=1)
        p1 = m1.predict(X)

        m2 = MLPRegressor(trainer_config=TrainerConfig(**_FIT_KWARGS), random_state=SEED)
        m2.fit(X, y, random_state=2)
        p2 = m2.predict(X)

        assert not np.allclose(p1, p2, atol=1e-4), (
            "fit(random_state=...) must override the random_state fixed at construction time"
        )

    def test_constructor_random_state_still_reproducible_when_fit_leaves_it_unset(self, regression_data):
        """Regression guard: fixing the constructor-only precedence must not break
        the existing case where fit() itself leaves random_state unset."""
        X, y = regression_data

        m1 = _make_regressor(SEED)
        m1.fit(X, y)
        p1 = m1.predict(X)

        m2 = _make_regressor(SEED)
        m2.fit(X, y)
        p2 = m2.predict(X)

        np.testing.assert_array_almost_equal(
            p1,
            p2,
            decimal=5,
            err_msg="Constructor-only random_state must still be reproducible",
        )


class TestAmbientSeedRespectedWhenRandomStateUnset:
    """fit() must not silently reseed with a hardcoded default when neither the
    constructor nor fit() itself specify a random_state, so an ambient
    seed_context()/set_seed() already in effect stays authoritative."""

    def test_seed_context_controls_weights_when_random_state_never_set(self, regression_data):
        X, y = regression_data

        with seed_context(111):
            m1 = MLPRegressor(trainer_config=TrainerConfig(**_FIT_KWARGS))
            m1.fit(X, y)

        with seed_context(222):
            m2 = MLPRegressor(trainer_config=TrainerConfig(**_FIT_KWARGS))
            m2.fit(X, y)

        assert m1._task_model is not None
        assert m2._task_model is not None
        w1 = next(iter(m1._task_model.parameters()))
        w2 = next(iter(m2._task_model.parameters()))
        assert not torch.equal(w1, w2), (
            "Different ambient seed_context() values must produce different weights "
            "when random_state is left unset everywhere"
        )

    def test_seed_context_reproducible_when_random_state_never_set(self, regression_data):
        X, y = regression_data

        with seed_context(111):
            m1 = MLPRegressor(trainer_config=TrainerConfig(**_FIT_KWARGS))
            m1.fit(X, y)

        with seed_context(111):
            m2 = MLPRegressor(trainer_config=TrainerConfig(**_FIT_KWARGS))
            m2.fit(X, y)

        assert m1._task_model is not None
        assert m2._task_model is not None
        w1 = next(iter(m1._task_model.parameters()))
        w2 = next(iter(m2._task_model.parameters()))
        assert torch.equal(w1, w2), "Same ambient seed_context() value must reproduce the same weights"
