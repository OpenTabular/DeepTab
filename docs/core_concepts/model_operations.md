# Model Operations

This page covers what you can do with a fitted DeepTab model beyond training: how to save and reload artifacts, and how to inspect any model's architecture, parameters, device, and runtime characteristics.

When an estimator is fitted on unnamed features (for example, a NumPy array),
validation, prediction, and continued training match features by position, even
if you later supply a named DataFrame. Keep the same column count and order.
Fitting on a DataFrame with string column labels instead retains those names for
input validation.

---

## Serialisation

DeepTab models save the complete artifact needed for inference: weights, fitted preprocessor, feature schema, model config, task metadata, and package versions.

### Saving and loading

The recommended extension is `.deeptab`. DeepTab emits a `UserWarning` when a different extension is used (e.g. `.pt`), but any path is accepted.

```python
# Save
model.save("my_model.deeptab")

# Load (returns a fully ready estimator, no re-fitting needed)
from deeptab.models import MLPClassifier

loaded = MLPClassifier.load("my_model.deeptab")
predictions = loaded.predict(X_test)
```

(retrieval-artifacts)=

### Retrieval artifacts

TabR and experimental ModernNCA predictions depend on the fitted training
candidate bank, not just network weights. Artifact format 3 includes a separately
versioned `retrieval_state` payload for these models. It contains detached CPU
tensors for transformed numerical, categorical and optional embedding groups,
encoded targets, row count, dtype declarations, feature schema, task metadata and
the classifier mapping. Ordinary models do not need this payload.

Loading validates row/target alignment, effective feature widths, dtype, finite
values, schema and task/class mappings before returning the estimator. Candidate
tensors then follow the task's device moves. Runtime FAISS indexes, trainers and
data loaders are not stored; TabR builds a new index from its restored candidate
inputs when needed. A continuation fit replaces the bank with the compatible
data supplied to that call, and a subsequent save captures that refreshed bank.

```{warning}
Retrieval artifacts retain training-derived features and labels. Preprocessing
is not anonymization, and class mappings and preprocessing categories can retain
original values. Apply the same access, retention and deletion controls as for
training data. Bank storage grows with row count and total transformed feature
width, in addition to weights and preprocessing. CPU snapshots and reload copies
also need memory; this is not a streaming or compressed-bank format.
```

```{warning}
Load only files you created or obtained from a trusted source. DeepTab restores
pickle-based Python objects with `weights_only=False`; loading an untrusted
artifact can execute code. Schema and bank validation happens after
deserialization and is not a security boundary.
```

Older retrieval artifacts without the required bank raise an actionable
`ValueError` when their preprocessing payload can be deserialized. They cannot
recover their training rows from weights alone: refit from the original data
under the current preprocessing configuration, validate the new predictions and
save a new artifact. Missing live banks raise `RuntimeError` during prediction,
validation or testing; inference never substitutes the ordinary forward path.
Older ordinary-model artifacts without a bank remain loadable when their other
dependencies and saved state are compatible. See {ref}`historical-artifacts` for
preprocessing-version limitations.

Use CPU for portable retrieval reloads. Native TabR remains unsupported on
macOS arm64 because of its FAISS runtime limitation. CUDA TabR additionally needs
a compatible GPU-enabled FAISS installation; `faiss-cpu` is not that installation.
Other devices/backends need their own verification. LSS wrappers currently do
not accept external embeddings in `fit()`; point/classifier wrappers do.
Preserving ModernNCA regressor output across reload does not certify its
continuous-target prediction semantics, which remain an experimental limitation.

**Runnable retrieval round trip:**

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from deeptab.configs import PreprocessingConfig, TrainerConfig
from deeptab.configs.experimental.modernnca_config import ModernNCAConfig
from deeptab.models.experimental import ModernNCAClassifier

features = np.random.default_rng(17).normal(size=(32, 3)).astype(np.float32)
labels = (np.arange(32) % 2) * 20 + 10
with TemporaryDirectory() as directory:
    model = ModernNCAClassifier(
        model_config=ModernNCAConfig(dim=8, n_blocks=0, head_dropout=0),
        preprocessing_config=PreprocessingConfig(numerical_method="standardization"),
        trainer_config=TrainerConfig(max_epochs=1, batch_size=8, checkpoint_path=directory),
        random_state=17,
    )
    options = dict(
        X_val=features[24:], y_val=labels[24:], accelerator="cpu",
        logger=False, enable_progress_bar=False, enable_model_summary=False,
    )
    model.fit(features[:24], labels[:24], **options)
    expected = model.predict_proba(features[24:])
    path = str(Path(directory) / "retrieval.deeptab")
    model.save(path)
    loaded = ModernNCAClassifier.load(path, device="cpu")
    np.testing.assert_allclose(loaded.predict_proba(features[24:]), expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(loaded.classes_, [10, 30])
    loaded.fit(features[:24] + 1, labels[:24], rebuild=False, **options)
    refreshed = loaded.predict_proba(features[24:])
    loaded.save(path)
    reloaded = ModernNCAClassifier.load(path, device="cpu")
    np.testing.assert_allclose(reloaded.predict_proba(features[24:]), refreshed, rtol=1e-6, atol=1e-7)
```

### Scoring and refitting a loaded estimator

Loaded estimators support `score()` as well as prediction. A regressor returns
R2 and a classifier returns accuracy. Scoring uses the weights in the artifact;
the original training checkpoint file is not needed.

Artifacts also retain the constructor's `model_config`, `preprocessing_config`,
`trainer_config`, and `random_state`. These remain available through `get_params()`
and `set_params()`, so a later fit uses the same reusable configuration:

```python
from deeptab.configs import MLPConfig, PreprocessingConfig, TrainerConfig
from deeptab.models import MLPRegressor

model = MLPRegressor(
    model_config=MLPConfig(layer_sizes=[32, 16]),
    preprocessing_config=PreprocessingConfig(numerical_method="standardization"),
    trainer_config=TrainerConfig(max_epochs=5, batch_size=16, lr=0.05),
    random_state=42,
)
model.fit(X_train, y_train)
model.save("regressor.deeptab")

loaded = MLPRegressor.load("regressor.deeptab")
print(loaded.score(X_test, y_test))
assert loaded.get_params()["trainer_config__batch_size"] == 16
assert loaded.random_state == 42
loaded.fit(X_train, y_train)
```

```{note}
A normal refit rebuilds the network and refits preprocessing. It does not resume
optimizer state or the previous epoch. Put reusable settings in the constructor
configs; per-call `fit()` overrides, including a fit-only seed or Lightning
trainer options, are not recorded as constructor parameters. The `device`
argument to `load()` controls inference, not the accelerator used by a later fit.
```

```{warning}
Older bundles without explicit constructor configs recover the saved model
config, preprocessing options, batch size, and available optimizer settings.
Fields that were never saved cannot be recovered: an absent seed remains `None`,
and absent trainer fields use current defaults. Review the restored configs
before refitting an older artifact.
```

(failed-fits-and-recovery)=

### Failed fits and recovery

Input-validation failures preserve an existing fitted model. This includes
missing or non-finite targets, mismatched row counts, unpaired or incompatible
validation data, and classifier validation labels absent from the training set.
Classifier loss/sampling and LSS distribution-configuration errors also reject
the call before replacing fitted state.

```python
import numpy as np
from deeptab.configs import MLPConfig, TrainerConfig
from deeptab.models import MLPClassifier

X = np.random.default_rng(17).normal(size=(48, 3)).astype(np.float32)
y = (X[:, 0] > 0).astype(int)
model = MLPClassifier(
    model_config=MLPConfig(layer_sizes=[8]),
    trainer_config=TrainerConfig(max_epochs=2, batch_size=16),
    random_state=17,
)
options = dict(accelerator="cpu", logger=False, enable_progress_bar=False,
               enable_model_summary=False)
model.fit(X[:32], y[:32], X_val=X[32:], y_val=y[32:], **options)
before = model.predict(X[32:])
try:
    model.fit(X[:32], y[:32] + 10, X_val=X[32:], y_val=y[32:] + 12, **options)
except ValueError:
    pass
np.testing.assert_array_equal(model.classes_, [0, 1])
np.testing.assert_array_equal(model.predict(X[32:]), before)

model.fit(X[:32], y[:32] + 10, X_val=X[32:], y_val=y[32:] + 10, **options)
np.testing.assert_array_equal(model.classes_, [10, 11])
```

```{important}
Failures after rebuilding begins, including preprocessing, model/trainer
construction, or training failures, do not roll back partially replaced state.
The estimator is marked not fitted, so `predict()` and classifier
`predict_proba()` raise `NotFittedError`. Correct the cause and complete a new
`fit()` before predicting. A normal successful refit rebuilds the model; it is
not an optimizer-checkpoint resume.
```

```{tip}
`load()` reconstructs whatever model type was saved, regardless of which estimator class you call it on. Calling `MLPRegressor.load("classifier.deeptab")` still returns an `MLPClassifier`. Calling `load()` from the matching class keeps the intent clear, but the returned object always has the saved type.
```

```{note}
`load()` accepts a `device` argument (`"cpu"`, `"cuda"`, `"mps"`, or `"auto"`) that controls the hardware the reloaded model runs on, independently of whatever device it was trained on. It defaults to `"cpu"`, so a model trained on GPU still loads and predicts on CPU on a machine that happens to have GPUs visible, unless you explicitly ask otherwise. `device="auto"` opts back into Lightning's own automatic accelerator selection, but always pins a single device, never distributed multi-device inference. An unsupported `device` value raises `InvalidDeviceError`, and a device that isn't available on the current machine (e.g. `"cuda"` without a GPU) raises `DeviceUnavailableError`. Weights are always deserialized directly onto the resolved device, so an artifact saved from a GPU-trained model can still be loaded safely on a CPU-only machine.
```

```python
loaded = MLPClassifier.load("my_model.deeptab", device="cuda")
```

(weight-continuation)=

### Weight continuation

Use `fit(..., rebuild=False)` to train an already built estimator on compatible
new data without replacing its neural weights or fitted preprocessing. This
also applies to an estimator returned by `load()`. New training and validation
inputs are transformed with the existing preprocessor, and new loaders use the
requested batch size and loader options. Automatic validation splitting uses
the new data, validation fraction, and seed.

```python
from tempfile import TemporaryDirectory

import numpy as np

from deeptab.configs import MLPConfig, PreprocessingConfig
from deeptab.models import MLPRegressor

X = np.random.default_rng(17).normal(size=(48, 3))
y = X[:, 0]
model = MLPRegressor(
    model_config=MLPConfig(layer_sizes=[8]),
    preprocessing_config=PreprocessingConfig(numerical_method="standardization"),
    random_state=17,
)
with TemporaryDirectory() as checkpoint_path:
    options = dict(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        checkpoint_path=checkpoint_path,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    model.fit(X[:32], y[:32], X_val=X[32:], y_val=y[32:], batch_size=16, **options)
    preprocessor, task = model._preprocessor, model._task_model

    model.fit(
        X[:32], y[:32] + 1000,
        X_val=X[32:], y_val=y[32:] + 1000,
        rebuild=False, batch_size=7, lr=0.005, shuffle=False,
        dataloader_kwargs={"drop_last": False},
        **options,
    )
    assert model._preprocessor is preprocessor and model._task_model is task
    assert model._data_module.train_dataloader().batch_size == 7
    np.testing.assert_array_equal(model._data_module.y_train, y[:32] + 1000)
```

The final assertions inspect internal state only to demonstrate the contract.
Ordinary training does not require accessing these attributes.

Feature count, named-column order, transformed feature widths, external
embedding groups/widths, target dimensions, and classification labels must
remain compatible. Supply validation embeddings when using explicit validation
data. LSS continuation retains the distribution and its options; pass the same
`family`, or `family=None` to reuse it. Changing the label set, output head,
distribution options, loss, metrics, or sampling mode requires `rebuild=True`.
This includes explicitly supplying an empty metric dictionary. Balanced
sampling recalculates weights from the new labels, but explicit per-row weights
from an earlier fit cannot be carried over implicitly.

A saved artifact stores the sampling mode, so a classifier returned by `load()`
continues with balanced sampling as well. Per-row weights are not stored: a
model that was fitted with `sample_weight` rejects `rebuild=False` after
`load()`, as it does in memory. Artifacts saved before the mode was stored
continue with uniform sampling. To train such a model with balanced sampling,
fit with `rebuild=True` and `balanced_sampler=True`; this trains a new network
instead of continuing from the saved weights.

```{important}
Continuation creates a new trainer, optimizer, and scheduler. Epoch numbering
restarts, and momentum, adaptive optimizer accumulators, and scheduler progress
are not restored. Explicit epoch, learning-rate, weight-decay, plateau-scheduler,
batch, and loader overrides are honored. Unspecified settings resolve from the
active configuration and defaults, not previous per-call overrides. Constructor
configuration objects are not rewritten by these overrides.
```

The first default `fit()` after `pretrain()` continues the pretrained weights;
later default fits rebuild normally. Explicit `rebuild=False` requests
continuation regardless of that flag. Compatibility and loader preflight
failures preserve the previous fitted estimator. Failures after training setup
starts invalidate it, as described in
{ref}`failed fits and recovery <failed-fits-and-recovery>`.

Retrieval models refresh their training candidate data during continuation.
Saving the continued TabR or ModernNCA estimator stores that refreshed bank,
so a compatible reload uses the new candidates rather than the earlier data.
This does not repair older incomplete retrieval artifacts or incompatible
PreTab pickles. See {ref}`retrieval-artifacts` and {ref}`historical-artifacts`.

### What is inside the artifact

The bundle saved to disk is a PyTorch-serialised dictionary containing:

| Key                                                      | Contents                                                                                                                                                                            |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `task_model_state_dict`                                  | Neural network weights (Lightning module state dict)                                                                                                                                |
| `retrieval_state`                                        | Versioned transformed candidate inputs, encoded targets, row/schema/dtype/task mappings for retrieval inference; `None` for ordinary models                                         |
| `loss_fct`                                               | The fitted loss module (e.g. class-weighted or focal losses), so a reload trains or reports on the same loss, not a default inferred from `num_classes`                             |
| `preprocessor`                                           | Fitted `pretab.Preprocessor` object                                                                                                                                                 |
| `feature_info`                                           | Numerical, categorical, and embedding feature metadata                                                                                                                              |
| `config`                                                 | Model config dataclass used during training                                                                                                                                         |
| `model_config`, `preprocessing_config`, `trainer_config` | Constructor configs used for parameter inspection, cloning, and refitting                                                                                                           |
| `random_state`                                           | Constructor seed; `None` when no seed was configured                                                                                                                                |
| `distributional_kwargs`                                  | LSS family constructor options, including quantiles, Tweedie power, mixture component count, and inferred output width                                                              |
| `artifact_metadata`                                      | Architecture, schema, preprocessing, task, and version sub-blocks                                                                                                                   |
| `input_columns`                                          | Ordered list of column names, for feature-name validation at predict time                                                                                                           |
| `classes_`                                               | Class labels for classifiers                                                                                                                                                        |
| `versions`                                               | Python, platform, and key package versions (`deeptab`, `torch`, `lightning`, `numpy`, `pandas`, `scikit-learn`, `pretab`, ...)                                                      |
| `architecture_state`                                     | Extra constructor arguments for architectures that randomize part of their own shape at construction time (e.g. NDTF's per-tree depth); `None` for architectures with a fixed shape |

### Why everything lives in one bundle

A trained model is more than its weights. To turn raw input into a prediction you also need the fitted preprocessor that scaled and encoded the features, the feature schema that says which columns belong where, the architecture and its config to rebuild the network, and the task metadata that decides whether an output is a class label, a point estimate, or distribution parameters. If any of these travel separately, a reload can silently go wrong: a column in the wrong position or a re-fitted scaler will produce confident but incorrect predictions.

DeepTab keeps all of it together so that one file is enough to reproduce the exact model you trained. The saved package versions make that promise auditable, so when a colleague loads your artifact a year later they can see the environment it was built in.

```{note}
The metadata is tiny next to the weights. Schema, config, task info, and version stamps add a few kilobytes and grow with the number of features, not the number of training rows. A model trained on ten rows and one trained on ten million carry the same metadata footprint. Retrieval candidate tensors are data, not this metadata; their storage grows with training rows and transformed widths.
```

### How `.deeptab` compares to raw formats

`.deeptab` is not a new on-disk format. It is a PyTorch-serialised dictionary with a clear name, and the value it adds over saving raw weights is everything wrapped around those weights.

```{important}
The `.pkl` column below describes generic Python estimators, not supported
persistence for a fitted DeepTab estimator. DeepTab's standard pickle state drops
the task model, trainer, and datamodule, so a fitted estimator unpickles without
the runtime state needed for prediction. Use `save()` and `load()` for model
artifacts. A passing read-only memmap input check does not imply fitted-pickle
support.
```

| Capability                                         | `.pt` (state dict) | `.pkl` (pickled estimator) | `.h5` | `.deeptab` |
| -------------------------------------------------- | :----------------: | :------------------------: | :---: | :--------: |
| Model weights                                      |         ✓          |             ✓              |   ✓   |     ✓      |
| Rebuilds the correct architecture automatically    |         ✗          |      depends on class      |   ✗   |     ✓      |
| Fitted preprocessor (scalers, encoders)            |         ✗          |         sometimes          |   ✗   |     ✓      |
| Feature schema for predict-time validation         |         ✗          |             ✗              |   ✗   |     ✓      |
| Task metadata (regression, LSS family, `classes_`) |         ✗          |         sometimes          |   ✗   |     ✓      |
| Environment version stamps                         |         ✗          |             ✗              |   ✗   |     ✓      |
| Self-contained: predict with no extra glue code    |         ✗          |             ✗              |   ✗   |     ✓      |

With a bare `.pt` file you have to recreate the architecture by hand and re-attach a preprocessor before the weights mean anything. A pickled estimator can capture more, but it stores a live Python object graph that can break when classes or dependencies change, and unpickling it can execute code. `.deeptab` adds structured metadata and reconstructs through DeepTab's loader, but it still requires trusted input and compatible Python dependencies.

```{warning}
Directly pickling a DeepTab estimator is not a supported way to preserve a fitted model.
Pickle state excludes the task model, trainer, and datamodule, including indirect
Lightning references. Unpickling resets fitted and built state, so predictions
require refitting. Use `save()` and `load()` to restore a ready-to-predict model.
```

```{important}
The self-contained reload is a feature of the DeepTab package, not of the file on its own. Loading a `.deeptab` artifact needs `deeptab` installed, ideally at a compatible version, which is exactly why the version snapshot is saved. The file is not a framework-independent interchange format. If you need a model that runs in a non-Python or non-DeepTab runtime, export to ONNX or TorchScript instead.
```

```{warning}
Because the artifact is pickle-backed under the hood, only load `.deeptab` files from sources you trust, the same caution that applies to any `torch.load` or pickle file.
```

(historical-artifacts)=

### Checkpoint format compatibility

`format_version` describes the bundle layout; the package snapshot records its
producer environment. Neither guarantees compatibility with newer dependencies.

Six artifacts generated with unmodified DeepTab `v2.0.0` and PreTab `0.0.1` were
tested: MLP classifier, regressor, and normal-family LSS, each with default
preprocessing and explicit `n_bins=64`. All use PLE and reload with identical
predictions in their producer environment. All six fail under PreTab `1.0.0` with
`ModuleNotFoundError: pretab.transformers.ple`, a removed pickle import path.
Keep the recorded package versions for inference, or retrain in the new
environment. Other architectures, preprocessors, and weights-only checkpoints
were not assessed.

```{note}
A successful reload restores saved fitted dimensions, not today's constructor
defaults. This does not make an incompatible preprocessor loadable.
```

LSS family options are also recorded in `task_info_["distributional_kwargs"]`.
The loader reconstructs the distribution with these options before attaching it
to the restored network. Older bundles without this field use family defaults;
custom quantiles, Tweedie power, or mixture size omitted by an older save cannot
be recovered automatically. Categorical and Dirichlet width can fall back to the
saved output count.

### Verifying a round-trip

```python
model.save("my_model.deeptab")
loaded = MLPClassifier.load("my_model.deeptab")

# Hard predictions must be bit-identical
assert (model.predict(X_test) == loaded.predict(X_test)).all()

# Probabilities within floating-point tolerance
import numpy as np
np.testing.assert_allclose(
    model.predict_proba(X_test),
    loaded.predict_proba(X_test),
    atol=1e-5,
)
print("Round-trip verified ✓")
```

### Metadata attributes after loading

After `load()` the estimator exposes several read-only metadata attributes:

```python
loaded.artifact_metadata_      # full metadata dict
loaded.architecture_metadata_  # architecture sub-block
loaded.feature_schema_         # feature schema sub-block
loaded.task_info_              # {"task": "classification", "num_classes": 1, ...}  (binary: one output logit)
loaded.classes_                # class labels
loaded.versions_               # package version snapshot
loaded.n_features_in_          # number of input features
loaded.input_columns_          # ordered feature names
```

### The feature schema

`feature_schema_` is the model's data contract. When the preprocessor fits, DeepTab records the exact column order, which features are numerical, categorical, or embedding, and the per-feature information the architecture needs to size its layers.

```python
loaded.feature_schema_
# {
#   "column_order":   ["age", "income", "city"],
#   "feature_groups": {
#       "numerical":   ["age", "income"],
#       "categorical": ["city"],
#       "embedding":   [],
#   },
#   "feature_info": {            # per-feature details used to build the network
#       "num": {"age": {...}, "income": {...}},
#       "cat": {"city": {...}},
#       "emb": {},
#   },
#   "schema": {...},             # full preprocessing-derived schema snapshot
# }
```

This single description does several jobs. The architecture reads it to size its input and embedding layers, so you never wire feature counts by hand. It records which columns the model expects, in what order and of what type, which is what lets `InferenceModel.validate_input()` reject a mismatched request at serving time. Because it is saved inside the artifact, a reloaded model knows its feature layout without re-fitting.

```{note}
The schema grows with the number of features, not the number of rows. It is the piece that lets a saved model carry "how to feed me" alongside its weights, so think of it as the bridge between preprocessing, the network, and deployment.
```

---

## Model Inspection

All DeepTab estimators inherit `InspectionMixin`, which provides four read-only methods and one dry-run profiler. `describe()`, `summary()`, and `runtime_info()` are safe to call before or after fitting; `parameter_table()` requires a built model and raises otherwise.

### `describe()`: structured dict

Returns a structured snapshot of the estimator and its fitted state:

```python
info = model.describe()
# {
#   "estimator":            "MLPClassifier",
#   "architecture":         "MLP",
#   "task":                 "classification",
#   "built":                True,
#   "fitted":               True,
#   "model_config":         "MLPConfig",
#   "preprocessing_config": "PreprocessingConfig",
#   "trainer_config":       "TrainerConfig",
#   "feature_counts":       {"numerical": 8, "categorical": 2, "embedding": 0, "total": 10},
#   "num_classes":          3,
#   "family":               None,
#   "returns_ensemble":     False,
#   "parameters":           {"total": 45312, "trainable": 45312, "non_trainable": 0},
# }
```

Safe to call before fitting: parameter and feature metadata are omitted when the model is not yet built.

### `summary()`: human-readable string

Compact text report combining `describe()` and `runtime_info()`:

```python
print(model.summary())
# MLPClassifier summary
#   Architecture: MLP
#   Task: classification
#   Built: True
#   Fitted: True
#   Model config: MLPConfig
#   Features: 10 total (8 numerical, 2 categorical, 0 embedding)
#   Parameters: 45,312 total, 45,312 trainable, 0 non-trainable
#   Device: cpu
#   Precision: 32-true
#   Accelerator: CPUAccelerator
```

The `Device`, `Precision`, and `Accelerator` lines appear only once a trainer is attached (after building or fitting); they are omitted when the value is unknown.

### `parameter_table()`: per-parameter DataFrame

Returns one row per parameter:

```python
df = model.parameter_table()
df.head()
# name                       module               shape       num_params  trainable  dtype    device
# estimator.embedding.weight estimator.embedding  (50, 32)    1600        True       float32  cpu
# ...

# Trainable only
df_train = model.parameter_table(trainable_only=True)
```

### `runtime_info()`: device and training setup

```python
info = model.runtime_info()
# {
#   "built":        True,
#   "fitted":       True,
#   "device":       "cpu",
#   "dtype":        "float32",
#   "precision":    "32-true",
#   "accelerator":  "CPUAccelerator",
#   "max_epochs":   100,
#   "current_epoch": 87,
#   "batch_size":   64,
#   "lr":           0.0001,
#   "weight_decay": 1e-06,
#   ...
# }
```

### `profile()`: pre-training dry run

`profile()` builds the model on a small sample, runs a forward pass, and returns a complete picture of what training will look like, without any gradient updates.

```python
result = model.profile(X, y)   # dry_run=True by default
# {
#   "builds":             True,
#   "error":              None,
#   "device":             "cpu",
#   "dtype":              "float32",
#   "total_params":       45312,
#   "trainable_params":   45312,
#   "memory_mb":          0.173,
#   "batch_shape":        {"num_features": [[64, 20], ...], "cat_features": [], "labels": [64, 1]},
#   "output_shape":       [64, 1],
#   "loss_fct":           "BCEWithLogitsLoss",
#   "forward_ms_median":  1.4,
#   "forward_ms_min":     1.1,
#   "describe":           {...},
#   "runtime":            {...},
# }
```

Key parameters:

| Parameter          | Default | Effect                                                                        |
| ------------------ | ------- | ----------------------------------------------------------------------------- |
| `dry_run`          | `True`  | Discard temporary build after profiling; leaves estimator unfitted            |
| `n_forward_passes` | `3`     | Number of passes used to estimate timing; median is reported                  |
| `batch_size`       | `None`  | Override batch size for timing (defaults to `TrainerConfig.batch_size` or 64) |
| `random_state`     | `0`     | Seed for the dry-run build                                                    |

When `dry_run=False`, the estimator is left built after the call and can proceed directly to `fit()`.

If the build fails for any reason, `result["builds"]` is `False` and `result["error"]` contains the exception message, while all other keys are still present.

---

## Next Steps

- [Training and Evaluation](training_and_evaluation)
- [sklearn API](sklearn_api)
- [Imbalanced Classification Tutorial](../tutorials/imbalance_classification)
