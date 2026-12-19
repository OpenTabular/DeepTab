"""PLR embeddings must work together with external embeddings."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from deeptab.configs import FTTransformerConfig, MLPConfig, PreprocessingConfig, TrainerConfig
from deeptab.models import FTTransformerClassifier, FTTransformerRegressor, MLPRegressor

pytestmark = pytest.mark.integration

_N_ROWS = 80
_FIT: dict[str, Any] = {"accelerator": "cpu", "logger": False, "enable_progress_bar": False}
_TRANSFORMER: dict[str, Any] = {"d_model": 8, "n_heads": 2, "n_layers": 1, "transformer_dim_feedforward": 16}


@pytest.mark.parametrize(
    ("model_class", "config"),
    [
        (FTTransformerClassifier, FTTransformerConfig(embedding_type="plr", **_TRANSFORMER)),
        (FTTransformerRegressor, FTTransformerConfig(embedding_type="plr", **_TRANSFORMER)),
        (MLPRegressor, MLPConfig(layer_sizes=[8], use_embeddings=True, embedding_type="plr", d_model=8)),
    ],
    ids=["fttransformer-classifier", "fttransformer-regressor", "mlp-regressor"],
)
@pytest.mark.parametrize("table", ["mixed", "numerical-only"])
def test_fit_predict_with_plr_and_external_embeddings(model_class, config, table, tmp_path):
    rng = np.random.default_rng(0)
    features = pd.DataFrame({"a": rng.normal(size=_N_ROWS), "b": rng.normal(size=_N_ROWS)})
    if table == "mixed":
        features["city"] = rng.choice(["A", "B", "C"], size=_N_ROWS)
    is_classifier = model_class is FTTransformerClassifier
    targets = rng.integers(0, 2, size=_N_ROWS) if is_classifier else rng.normal(size=_N_ROWS)
    external = rng.normal(size=(_N_ROWS, 6)).astype(np.float32)
    model = model_class(
        model_config=config,
        # PLR embeds unbinned numerical features; it rejects the default "ple".
        preprocessing_config=PreprocessingConfig(numerical_method="standardization"),
        trainer_config=TrainerConfig(max_epochs=1, batch_size=32, checkpoint_path=str(tmp_path)),
        random_state=0,
    )

    model.fit(features, targets, embeddings=[external], **_FIT)

    # The scenario under test: the embedding feature has no preprocessing method.
    embedding_info = getattr(model._data_module, "embedding_feature_info", None)
    assert embedding_info
    assert all(info["preprocessing"] is None for info in embedding_info.values())
    predictions = np.asarray(model.predict(features, embeddings=[external]), dtype=float)
    assert len(predictions) == _N_ROWS
    assert np.isfinite(predictions).all()
