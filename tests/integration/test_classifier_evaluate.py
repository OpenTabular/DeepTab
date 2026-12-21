"""``evaluate()`` of a classifier runs the model once for all of its metrics."""

import numpy as np
import pytest
from sklearn.metrics import accuracy_score

from deeptab.configs import MLPConfig, TabMConfig, TrainerConfig
from deeptab.models import MLPClassifier, TabMClassifier


class _RecordingLogger:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def info(self, event: str, **kwargs) -> None:
        self.calls.append((event, kwargs))


@pytest.fixture(
    scope="module",
    params=[
        (MLPClassifier, MLPConfig(layer_sizes=[8]), ("no", "yes")),
        (MLPClassifier, MLPConfig(layer_sizes=[8]), ("blue", "green", "red")),
        # TabM averages the predictions of several ensemble members.
        (TabMClassifier, TabMConfig(layer_sizes=[8], ensemble_size=3), ("no", "yes")),
        (TabMClassifier, TabMConfig(layer_sizes=[8], ensemble_size=3), ("blue", "green", "red")),
    ],
    ids=["mlp-binary", "mlp-multiclass", "tabm-binary", "tabm-multiclass"],
)
def fitted(request, tmp_path_factory):
    estimator_class, model_config, classes = request.param
    features = np.random.default_rng(0).normal(size=(60, 3))
    targets = np.asarray(classes)[np.arange(60) % len(classes)]
    trainer_config = TrainerConfig(max_epochs=1, checkpoint_path=str(tmp_path_factory.mktemp("checkpoints")))
    model = estimator_class(model_config=model_config, trainer_config=trainer_config, random_state=0)
    model.fit(features, targets, accelerator="cpu", logger=False, enable_progress_bar=False)
    return model, features, targets


@pytest.fixture
def inference_passes(fitted, monkeypatch):
    trainer = fitted[0]._trainer
    run_inference = trainer.predict
    passes = []

    def predict(*args, **kwargs):
        passes.append(1)
        return run_inference(*args, **kwargs)

    monkeypatch.setattr(trainer, "predict", predict)
    return passes


def test_default_metrics_need_one_inference_pass(fitted, inference_passes):
    model, features, targets = fitted
    scores = model.evaluate(features, targets)
    assert len(inference_passes) == 1
    assert scores["accuracy"] == accuracy_score(targets, model.predict(features))


def test_labels_from_probabilities_match_predict(fitted):
    model, features, _ = fitted
    labels = model._labels_from_probabilities(model.predict_proba(features))
    np.testing.assert_array_equal(labels, model.predict(features))


def test_evaluate_keeps_the_predict_events(fitted, monkeypatch):
    model, features, targets = fitted
    logger = _RecordingLogger()
    monkeypatch.setattr(model, "_event_logger", logger)
    model.evaluate(features, targets)
    assert [event for event, _ in logger.calls] == ["predict_started", "predict_completed"]
    assert logger.calls[0][1]["n_samples"] == len(features)
