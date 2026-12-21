"""Tests for search space."""

import pytest

HEAD_SETTINGS = {"head_dropout", "head_skip_layers", "head_use_batch_norm"}


def test_get_search_space_importable():
    """get_search_space is importable from deeptab.hpo."""
    from deeptab.hpo import get_search_space


def test_hpo_all_contains_get_search_space():
    """deeptab.hpo.__all__ contains get_search_space."""
    import deeptab.hpo as hpo

    assert "get_search_space" in hpo.__all__


def test_get_search_space_returns_pair():
    """get_search_space returns a 2-tuple (param_names, param_space)."""
    from deeptab.configs import MLPConfig
    from deeptab.hpo import get_search_space

    result = get_search_space(MLPConfig())
    assert isinstance(result, tuple) and len(result) == 2


def test_get_search_space_nonempty():
    """get_search_space returns non-empty lists for a standard config."""
    from deeptab.configs import MLPConfig
    from deeptab.hpo import get_search_space

    names, space = get_search_space(MLPConfig())
    assert len(names) > 0
    assert len(space) > 0


def test_get_search_space_parallel_lengths():
    """param_names and param_space must have the same length."""
    from deeptab.configs import MLPConfig
    from deeptab.hpo import get_search_space

    names, space = get_search_space(MLPConfig())
    assert len(names) == len(space)


def test_get_search_space_names_are_strings():
    """Every element in param_names is a string."""
    from deeptab.configs import MLPConfig
    from deeptab.hpo import get_search_space

    names, _ = get_search_space(MLPConfig())
    assert all(isinstance(n, str) for n in names)


def test_get_search_space_fixed_params_excluded():
    """Parameters listed in fixed_params do not appear in the returned names."""
    from deeptab.configs import MLPConfig
    from deeptab.hpo import get_search_space

    fixed = {"dropout": 0.1}
    names, _ = get_search_space(MLPConfig(), fixed_params=fixed)
    assert "dropout" not in names


def test_get_search_space_custom_overrides():
    """A custom_search_space entry replaces the default for that parameter."""
    from skopt.space import Real

    from deeptab.configs import MLPConfig
    from deeptab.hpo import get_search_space

    custom = {"lr": Real(1e-5, 1e-3, prior="log-uniform")}
    names, space = get_search_space(MLPConfig(), custom_search_space=custom)
    if "lr" in names:
        idx = names.index("lr")
        assert isinstance(space[idx], Real)


def test_boolean_norm_is_searched_over_on_and_off():
    """ResNet's ``norm`` is a bool: searching layer names would always mean True."""
    from skopt.space import Categorical

    from deeptab.configs import ResNetConfig
    from deeptab.hpo import get_search_space

    names, space = get_search_space(ResNetConfig())
    dimension = space[names.index("norm")]
    assert isinstance(dimension, Categorical)
    assert set(dimension.categories) == {True, False}


def test_named_norm_is_still_searched_over_layer_names():
    from deeptab.configs import MambularConfig
    from deeptab.hpo import get_search_space

    names, space = get_search_space(MambularConfig())
    assert set(space[names.index("norm")].categories) == {"LayerNorm", "RMSNorm"}


def test_custom_norm_dimension_overrides_the_boolean_default():
    from skopt.space import Categorical

    from deeptab.configs import ResNetConfig
    from deeptab.hpo import get_search_space

    names, space = get_search_space(ResNetConfig(), custom_search_space={"norm": Categorical([True])})
    assert space[names.index("norm")].categories == (True,)


@pytest.mark.parametrize("fixed_params", [None, {"dropout": 0.1}], ids=["default", "own fixed_params"])
def test_head_settings_are_not_searched_without_hidden_head_layers(fixed_params):
    """Without hidden layers the head is one linear layer, so its settings change nothing."""
    from deeptab.configs import FTTransformerConfig
    from deeptab.hpo import get_search_space

    config = FTTransformerConfig()
    names, _ = get_search_space(config, fixed_params=fixed_params)
    assert config.head_layer_sizes == []
    assert HEAD_SETTINGS.isdisjoint(names)
    assert "attn_dropout" in names


def test_head_settings_are_searched_with_hidden_head_layers():
    from deeptab.configs import FTTransformerConfig
    from deeptab.hpo import get_search_space

    names, _ = get_search_space(FTTransformerConfig(), fixed_params={"head_layer_size_length": 2})
    assert HEAD_SETTINGS <= set(names)


def test_custom_search_space_can_still_add_a_head_setting():
    from skopt.space import Real

    from deeptab.configs import FTTransformerConfig
    from deeptab.hpo import get_search_space

    names, _ = get_search_space(FTTransformerConfig(), custom_search_space={"head_dropout": Real(0.0, 0.2)})
    assert "head_dropout" in names


def test_head_settings_are_searched_with_custom_head_layer_sizes():
    from skopt.space import Categorical

    from deeptab.configs import FTTransformerConfig
    from deeptab.hpo import get_search_space

    custom = {"head_layer_sizes": Categorical([(16,), (32, 16)])}
    names, _ = get_search_space(FTTransformerConfig(), custom_search_space=custom)
    assert {"head_dropout", "head_use_batch_norm"} <= set(names)
