"""TabTransformer's numerical path: a single scalar input must reach the prediction head."""

import pytest
import torch

from deeptab.architectures.tabtransformer import TabTransformer
from deeptab.configs import TabTransformerConfig

_ROWS = 8
_FLAG = "scalar_numerical_passthrough"


def _model(widths, seed=0):
    """Build a TabTransformer with one categorical feature and numerical features of the given widths."""
    torch.manual_seed(seed)
    numerical_info = {
        f"n{index}": {"dimension": width, "categories": None, "preprocessing": "standardization"}
        for index, width in enumerate(widths)
    }
    categorical_info = {"city": {"dimension": 1, "categories": 3, "preprocessing": "int"}}
    model = TabTransformer(
        feature_information=(numerical_info, categorical_info, {}),
        num_classes=1,
        config=TabTransformerConfig(d_model=8, n_heads=2, n_layers=1),
    )
    return model.eval()


def _batch(widths, seed=1):
    generator = torch.Generator().manual_seed(seed)
    numerical = [torch.randn(_ROWS, width, generator=generator) for width in widths]
    categorical = [torch.randint(0, 3, (_ROWS, 1), generator=generator)]
    return numerical, categorical


def _predict(model, numerical, categorical):
    with torch.no_grad():
        return model(numerical, categorical, [])


def test_single_scalar_numerical_feature_reaches_the_head():
    model = _model([1])
    numerical, categorical = _batch([1])

    predictions = _predict(model, numerical, categorical)
    changed = _predict(model, [numerical[0] + 3.0], categorical)

    assert bool(getattr(model, _FLAG))
    assert not torch.allclose(predictions, changed)


def test_single_scalar_numerical_feature_gets_scale_and_shift_only():
    model = _model([1])
    numerical, categorical = _batch([1])
    with torch.no_grad():
        model.num_norm.weight.fill_(2.0)
        model.num_norm.bias.fill_(-0.5)
    seen = []
    handle = model.tabular_head.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))

    _predict(model, numerical, categorical)
    handle.remove()

    torch.testing.assert_close(seen[0][:, -1:], numerical[0] * 2.0 - 0.5)


def test_single_scalar_numerical_feature_receives_gradients():
    model = _model([1]).train()
    numerical, categorical = _batch([1])

    model(numerical, categorical, []).sum().backward()

    assert model.num_norm.weight.grad is not None
    assert model.num_norm.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("widths", [[1, 1], [3], [1, 4]], ids=["two-scalars", "one-wide", "scalar-and-wide"])
def test_several_numerical_inputs_are_layer_normalized_as_before(widths):
    model = _model(widths)
    numerical, categorical = _batch(widths)
    seen = []
    handle = model.tabular_head.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))

    _predict(model, numerical, categorical)
    handle.remove()

    assert not hasattr(model, _FLAG)
    assert all(_FLAG not in name for name in model.state_dict())
    expected = torch.nn.functional.layer_norm(torch.cat(numerical, dim=1), (sum(widths),))
    torch.testing.assert_close(seen[0][:, -sum(widths) :], expected)


def test_weights_saved_without_the_flag_keep_the_feature_normalized_away():
    """Weights from before the flag existed were trained with the feature removed."""
    trained_before = _model([1], seed=3)
    old_weights = {name: value for name, value in trained_before.state_dict().items() if _FLAG not in name}
    model = _model([1], seed=4)
    numerical, categorical = _batch([1])

    result = model.load_state_dict(old_weights)

    assert not result.missing_keys
    assert not result.unexpected_keys
    assert not bool(getattr(model, _FLAG))
    predictions = _predict(model, numerical, categorical)
    torch.testing.assert_close(predictions, _predict(model, [numerical[0] + 3.0], categorical))
    # Saving such a model again keeps it apart from models trained with the feature.
    reloaded = _model([1], seed=5)
    reloaded.load_state_dict(model.state_dict())
    assert not bool(getattr(reloaded, _FLAG))
    torch.testing.assert_close(_predict(reloaded, numerical, categorical), predictions)


def test_weights_saved_with_the_flag_round_trip():
    model = _model([1], seed=3)
    numerical, categorical = _batch([1])
    restored = _model([1], seed=4)

    restored.load_state_dict(model.state_dict())

    assert bool(getattr(restored, _FLAG))
    torch.testing.assert_close(_predict(restored, numerical, categorical), _predict(model, numerical, categorical))
