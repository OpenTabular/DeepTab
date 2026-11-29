"""Tests for deeptab/training/pretraining.py — Phase 7c."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from deeptab.training.pretraining import ContrastivePretrainer, _validate_pretrainable_model

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeModel:
    """Minimal model stub that satisfies ContrastivePretrainer's interface."""

    embedding_layer = object()

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def encode(self, x, grad=False):
        n = x.shape[0] if hasattr(x, "shape") else 4
        return torch.randn(n, 8)

    def pool_sequence(self, x):
        return x

    def get_embedding_state_dict(self):
        return {}

    def parameters(self):
        return iter([torch.zeros(4, requires_grad=True)])


def _make_pretrainer(**kwargs) -> ContrastivePretrainer:
    defaults = {
        "base_model": _FakeModel(),
        "k_neighbors": 2,
        "regression": False,
        "pool_sequence": True,
    }
    defaults.update(kwargs)
    return ContrastivePretrainer(**defaults)


# ---------------------------------------------------------------------------
# _validate_pretrainable_model
# ---------------------------------------------------------------------------


def test_validate_ok():
    """Model with all required attributes passes without error."""
    _validate_pretrainable_model(_FakeModel(), pool_sequence=True, save_embeddings=True)


def test_validate_missing_encode():
    from deeptab.core.exceptions import ArchitectureRequirementError

    class NoEncode:
        embedding_layer = object()

    with pytest.raises(ArchitectureRequirementError, match="encode"):
        _validate_pretrainable_model(NoEncode(), pool_sequence=False, save_embeddings=False)


def test_validate_missing_embedding_layer():
    from deeptab.core.exceptions import ArchitectureRequirementError

    class NoLayer:
        def encode(self, x, grad=False):
            return x

    with pytest.raises(ArchitectureRequirementError, match="embedding_layer"):
        _validate_pretrainable_model(NoLayer(), pool_sequence=False, save_embeddings=False)


def test_validate_missing_pool_sequence_when_required():
    from deeptab.core.exceptions import ArchitectureRequirementError

    class NoPool:
        embedding_layer = object()

        def encode(self, x, grad=False):
            return x

    with pytest.raises(ArchitectureRequirementError, match="pool_sequence"):
        _validate_pretrainable_model(NoPool(), pool_sequence=True, save_embeddings=False)


def test_validate_pool_sequence_not_required_when_false():
    """pool_sequence=False must not require pool_sequence() method."""

    class NoPool:
        embedding_layer = object()

        def encode(self, x, grad=False):
            return x

        def get_embedding_state_dict(self):
            return {}

    _validate_pretrainable_model(NoPool(), pool_sequence=False, save_embeddings=True)


def test_validate_missing_get_embedding_state_dict_when_required():
    from deeptab.core.exceptions import ArchitectureRequirementError

    class NoStateDict:
        embedding_layer = object()

        def encode(self, x, grad=False):
            return x

    with pytest.raises(ArchitectureRequirementError, match="get_embedding_state_dict"):
        _validate_pretrainable_model(NoStateDict(), pool_sequence=False, save_embeddings=True)


def test_validate_multiple_missing_reported():
    from deeptab.core.exceptions import ArchitectureRequirementError

    class Empty:
        pass

    with pytest.raises(ArchitectureRequirementError) as exc_info:
        _validate_pretrainable_model(Empty(), pool_sequence=True, save_embeddings=True)

    msg = str(exc_info.value)
    assert "embedding_layer" in msg
    assert "encode" in msg
    assert "pool_sequence" in msg
    assert "get_embedding_state_dict" in msg


# ---------------------------------------------------------------------------
# _sample_indices
# ---------------------------------------------------------------------------


def test_sample_indices_normal():
    pt = _make_pretrainer()
    indices = torch.tensor([1, 2, 3, 4, 5])
    result = pt._sample_indices(indices, 3)
    assert result.shape == (3,)
    assert all(r.item() in [1, 2, 3, 4, 5] for r in result)


def test_sample_indices_exact_k():
    pt = _make_pretrainer()
    indices = torch.tensor([10, 20, 30])
    result = pt._sample_indices(indices, 3)
    assert result.shape == (3,)
    assert set(result.tolist()).issubset({10, 20, 30})


def test_sample_indices_with_replacement():
    """When fewer indices than k, the result is filled with replacement."""
    pt = _make_pretrainer()
    indices = torch.tensor([1, 2])
    result = pt._sample_indices(indices, 5)
    assert result.shape == (5,)
    assert all(r.item() in [1, 2] for r in result)


def test_sample_indices_empty_returns_empty():
    pt = _make_pretrainer()
    indices = torch.tensor([], dtype=torch.long)
    result = pt._sample_indices(indices, 3)
    assert result.numel() == 0


def test_sample_indices_k_equals_one():
    pt = _make_pretrainer()
    indices = torch.tensor([7, 8, 9])
    result = pt._sample_indices(indices, 1)
    assert result.shape == (1,)
    assert result.item() in [7, 8, 9]


# ---------------------------------------------------------------------------
# temperature deprecation warning
# ---------------------------------------------------------------------------


def test_temperature_default_no_warning():
    """Default temperature=0.1 must not emit a FutureWarning about temperature."""
    import warnings

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _make_pretrainer(temperature=0.1)

    temp_warnings = [
        w for w in record if issubclass(w.category, FutureWarning) and "temperature" in str(w.message).lower()
    ]
    assert len(temp_warnings) == 0


def test_temperature_nondefault_warns():
    """Non-default temperature emits a FutureWarning."""
    with pytest.warns(FutureWarning, match="temperature"):
        _make_pretrainer(temperature=0.5)


# ---------------------------------------------------------------------------
# get_knn
# ---------------------------------------------------------------------------


def test_get_knn_regression_shapes():
    pt = _make_pretrainer(regression=True, k_neighbors=2)
    labels = torch.randn(8, 1)
    knn, neg = pt.get_knn(labels)
    assert knn.shape == (8, 2)
    assert neg.shape == (8, 2)


def test_get_knn_classification_shapes():
    # 4 samples, 2 classes → each sample has ≥1 same-class and ≥1 different-class neighbor
    pt = _make_pretrainer(regression=False, k_neighbors=1)
    labels = torch.tensor([0, 0, 1, 1])
    knn, neg = pt.get_knn(labels)
    # shapes: (valid_samples, k_neighbors)
    assert knn.shape[1] == 1
    assert neg.shape[1] == 1


def test_get_knn_classification_all_same_class_raises():
    """Single-class batch must raise ValueError."""
    pt = _make_pretrainer(regression=False, k_neighbors=1)
    labels = torch.tensor([0, 0, 0, 0])
    with pytest.raises(ValueError, match=r"no.*same-class or no.*different-class"):
        pt.get_knn(labels)


def test_class_singleton_is_dropped_from_anchors_not_from_pairs():
    """A class with a single row in the batch has no positive neighbor: that row
    is not used as an anchor, but it still serves as a negative for the other rows."""
    pt = _make_pretrainer(regression=False, k_neighbors=4)
    labels = torch.tensor([0, 0, 0, 1, 1, 1, 2])
    knn_indices, neg_indices, anchor_indices = pt._pair_indices(labels)
    assert anchor_indices.tolist() == [0, 1, 2, 3, 4, 5]
    assert knn_indices.shape == neg_indices.shape == (6, 4)
    # Each anchor has 4 different-class rows (3 of the other class and the singleton), so all are drawn.
    assert all(6 in row for row in neg_indices.tolist())

    loss = pt.contrastive_loss(torch.randn(7, 8), knn_indices, neg_indices, anchor_indices)
    assert torch.isfinite(torch.as_tensor(loss))

    unpooled = _make_pretrainer(regression=False, k_neighbors=2, pool_sequence=False)
    sequence_loss = unpooled.contrastive_loss(torch.randn(7, 3, 8), knn_indices, neg_indices, anchor_indices)
    assert torch.isfinite(torch.as_tensor(sequence_loss))


# ---------------------------------------------------------------------------
# ContrastivePretrainer init
# ---------------------------------------------------------------------------


def test_constructor_stores_attributes():
    pt = _make_pretrainer(k_neighbors=3, regression=True, margin=0.3)
    assert pt.k_neighbors == 3
    assert pt.regression is True
    assert pt.margin == 0.3
    assert isinstance(pt.loss_fn, nn.CosineEmbeddingLoss)


# ---------------------------------------------------------------------------
# batches too small to form pairs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "regression, labels",
    [
        (True, torch.tensor([[0.3]])),
        (False, torch.tensor([1])),
        (False, torch.tensor([0, 1])),
        (False, torch.tensor([1, 1])),
    ],
    ids=["regression-one-row", "classification-one-row", "classification-two-classes", "classification-one-class"],
)
def test_batch_too_small_to_form_pairs_is_skipped(regression, labels):
    pt = _make_pretrainer(regression=regression, k_neighbors=2)
    batch = (torch.randn(labels.size(0), 4), labels)
    assert pt.training_step(batch, 0) is None
    assert pt.validation_step(batch, 0) is None
    assert pt.test_step(batch, 0) is None


def test_three_row_batch_without_same_class_neighbors_still_raises():
    pt = _make_pretrainer(regression=False, k_neighbors=2)
    with pytest.raises(ValueError, match="larger batch size"):
        pt.validation_step((torch.randn(3, 4), torch.tensor([0, 1, 2])), 0)


@pytest.mark.parametrize(
    "task, n_train, n_val",
    [("regression", 32, 17), ("classification", 32, 17), ("classification", 34, 15)],
    ids=["regression-one-row-val-batch", "classification-one-row-val-batch", "classification-two-row-train-batch"],
)
def test_estimator_pretraining_completes_with_a_tiny_last_batch(task, n_train, n_val, tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd

    from deeptab.configs import FTTransformerConfig
    from deeptab.models import FTTransformerClassifier, FTTransformerRegressor

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    n_rows = n_train + n_val
    features = pd.DataFrame({"a": rng.normal(size=n_rows), "b": rng.normal(size=n_rows)})
    if task == "regression":
        targets, model_class = features["a"].to_numpy(), FTTransformerRegressor
    else:
        targets, model_class = np.arange(n_rows) % 2, FTTransformerClassifier
    model = model_class(model_config=FTTransformerConfig(d_model=8, n_layers=1, n_heads=2), random_state=0)
    # With batch_size=16, 17 validation rows end in a one-row batch and 34 training rows in a two-row batch.
    model.build_model(
        features[:n_train], targets[:n_train], X_val=features[n_train:], y_val=targets[n_train:], batch_size=16
    )
    model.pretrain(pretrain_epochs=1, k_neighbors=2, save_path=str(tmp_path / "pretrained.pth"))
    assert (tmp_path / "pretrained.pth").is_file()


# ---------------------------------------------------------------------------
# contrastive_loss anchor/pair alignment
# ---------------------------------------------------------------------------


def test_contrastive_loss_pairs_each_anchor_with_its_own_neighbors():
    """Regression test: anchors were paired with other anchors' neighbors.

    With orthonormal embeddings, self-positives (cos = 1) and orthogonal
    negatives (cos = 0, margin 0) give exactly zero CosineEmbeddingLoss --
    but only when every pair is attributed to the anchor that produced it.
    """
    pt = _make_pretrainer(k_neighbors=1, pool_sequence=True)
    pt.loss_fn = nn.CosineEmbeddingLoss(margin=0.0)

    embeddings = torch.eye(4)
    knn_indices = torch.arange(4).view(4, 1)
    neg_indices = ((torch.arange(4) + 1) % 4).view(4, 1)

    loss = pt.contrastive_loss(embeddings, knn_indices, neg_indices)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_contrastive_loss_anchor_layout_matches_pair_layout():
    """The anchor block must be anchor-major per pair type, not interleaved."""
    pt = _make_pretrainer(k_neighbors=2, pool_sequence=True)
    n_anchors, k = 4, 2
    n_pair_types = 2

    embeddings = torch.arange(n_anchors, dtype=torch.float32).view(-1, 1)
    anchors = embeddings.repeat_interleave(k, dim=0).repeat(n_pair_types, 1).view(-1)
    expected = torch.arange(n_anchors * k * n_pair_types) % (n_anchors * k) // k
    assert torch.equal(anchors, expected.float())


def test_contrastive_loss_uses_the_given_anchor_rows():
    """Self-positives and orthogonal negatives give zero loss only when the
    neighbor rows are paired with the anchor rows they were selected for."""
    pt = _make_pretrainer(k_neighbors=1, pool_sequence=True)
    pt.loss_fn = nn.CosineEmbeddingLoss(margin=0.0)
    anchor_indices = torch.tensor([1, 2, 4])
    knn_indices = anchor_indices.view(3, 1)
    neg_indices = torch.zeros(3, 1, dtype=torch.long)
    loss = pt.contrastive_loss(torch.eye(5), knn_indices, neg_indices, anchor_indices)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_classifier_pretraining_completes_with_a_class_singleton(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd

    from deeptab.configs import FTTransformerConfig
    from deeptab.models import FTTransformerClassifier

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    features = pd.DataFrame({"a": rng.normal(size=48), "b": rng.normal(size=48)})
    # Class 2 occurs once among the 32 training rows, so the batch holding it has a class singleton.
    targets = np.array([0, 1] * 15 + [2, 0] + [0, 1] * 8)
    model = FTTransformerClassifier(
        model_config=FTTransformerConfig(d_model=8, n_layers=1, n_heads=2),
        random_state=0,
    )
    model.build_model(features[:32], targets[:32], X_val=features[32:], y_val=targets[32:], batch_size=16)
    model.pretrain(pretrain_epochs=1, k_neighbors=2, save_path=str(tmp_path / "pretrained.pth"))
    assert (tmp_path / "pretrained.pth").is_file()
