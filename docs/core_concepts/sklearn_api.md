# scikit-learn Compatible API

DeepTab estimators follow the scikit-learn pattern while training PyTorch models under the hood. You instantiate an estimator, call `fit`, then use `predict`, `evaluate`, `score`, `save`, and `load`.

## What "scikit-learn compatible" means

scikit-learn defines a small set of conventions that every estimator is expected to honour. Meeting them is what lets a model drop into tools like `Pipeline`, `GridSearchCV`, and `cross_val_score` without special-casing. The table below lists each convention, what it requires, and whether DeepTab satisfies it.

| Convention                     | What it requires                                                                  | DeepTab |
| ------------------------------ | --------------------------------------------------------------------------------- | :-----: |
| Subclasses `BaseEstimator`     | Inherit from sklearn's base class for shared machinery                            |    ✓    |
| Params set in `__init__` only  | The constructor stores arguments verbatim and does no heavy work                  |    ✓    |
| `get_params` / `set_params`    | Expose and update hyperparameters by name (also nested, e.g. `model_config__...`) |    ✓    |
| `fit(X, y)` returns `self`     | Training mutates the estimator in place and returns it for chaining               |    ✓    |
| `predict(X)`                   | Produce predictions from a fitted estimator                                       |    ✓    |
| `score(X, y)`                  | Default metric, higher is better (R² for regression, accuracy for classification) |    ✓    |
| Fitted attributes end with `_` | Learned state is exposed as `classes_`, `n_features_in_`, etc.                    |    ✓    |
| `check_is_fitted` support      | Defines `__sklearn_is_fitted__` so fitted state is detected correctly             |    ✓    |
| Clone friendly                 | `sklearn.base.clone` reproduces the estimator from its params                     |    ✓    |
| `predict_proba` (classifiers)  | Probability estimates for classification tasks                                    |    ✓    |

```{note}
DeepTab classifiers inherit `ClassifierMixin`, and point-estimate regressors
inherit `RegressorMixin`. Their sklearn task tags make `is_classifier()` and
`is_regressor()` identify them correctly. Classification cross-validation uses
stratified folds by default, and classifiers can be used in `VotingClassifier`
with hard or soft voting. DeepTab still provides its own `score()` methods,
following the "higher is better" convention.
```

Task recognition does not imply full sklearn compliance. The estimator contract
suite executes sklearn's checks against `MLPClassifier` and `MLPRegressor` on CPU,
including Pipeline consistency, fixed-seed refits, prediction order/subset
invariance, and read-only memmaps. Passing these checks does not establish the
same behavior for every architecture or accelerator.

Arbitrary array-like wrappers and some error or warning conventions still have
tracked gaps. Missing targets, continuous classifier targets, and non-finite
numeric targets are rejected before fitted state changes. Sparse input and
standard fitted-estimator pickle are unsupported; use dense inputs and the documented `save()`/`load()`
workflow. Classifier sampling weights do not implement sklearn's weighted-loss
contract.

```{important}
Because every constructor argument is stored untouched and all heavy lifting happens in `fit`, DeepTab estimators are safe to clone and reuse inside `Pipeline` and cross-validation. Avoid mutating private (underscore-prefixed) attributes if you rely on cloning, since those are deliberately hidden from `get_params`.
```

---

## Basic Workflow

```python
from deeptab.configs import MambularConfig, TrainerConfig
from deeptab.models import MambularClassifier

model = MambularClassifier(
    model_config=MambularConfig(d_model=64, n_layers=4),
    trainer_config=TrainerConfig(max_epochs=50, patience=10),
    random_state=101,
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)
metrics = model.evaluate(X_test, y_test)
```

## Estimator Families

Most architectures expose three task variants:

| Suffix       | Task                                | Example              |
| ------------ | ----------------------------------- | -------------------- |
| `Classifier` | Binary or multiclass classification | `MambularClassifier` |
| `Regressor`  | Point-estimate regression           | `MambularRegressor`  |
| `LSS`        | Distributional regression           | `MambularLSS`        |

Stable models are imported from `deeptab.models`. Experimental models are imported from `deeptab.models.experimental`.

## Accepted Inputs

Use pandas DataFrames when possible:

```python
import pandas as pd

X = pd.DataFrame({
    "age": [25, 32, 47],
    "city": pd.Series(["NYC", "Boston", "Chicago"], dtype="category"),
    "income": [50000.0, 75000.0, 90000.0],
})
```

NumPy arrays are accepted, but they lose column names and dtype semantics:

```python
import numpy as np

X = np.random.randn(1000, 10)
```

For mixed numerical/categorical data, DataFrames are strongly preferred.

A DataFrame whose column labels are not all strings, for example the integer
labels of `pd.read_csv(path, header=None)`, is treated like an array: its
columns are used by position, and `feature_names_in_` is not set.

Targets are required and must be finite. Classifiers require discrete labels;
point regressors accept one numeric target column. Distributional models retain
their task-specific target dimensions, including Dirichlet component columns.
When supplying an explicit validation set, provide both `X_val` and `y_val`.
Feature widths, ordered DataFrame columns, and target widths must match training
data; classifier validation labels must occur in the training classes. When `X`
is a DataFrame with string column names, `X_val` must carry the same names in
the same order: an unnamed array, a list of rows, or a frame with positional
labels is rejected with a `ColumnNameError` before any fitted state changes.
Training on an array and validating on a named frame remains possible, because
array columns are used by position.

Preflight input rejection leaves a previously fitted estimator unchanged,
including classes, preprocessing, weights, and predictions. A failure during
rebuilding or training instead invalidates prediction and raises `NotFittedError`
on subsequent prediction calls. Fit again with valid data to recover. See
{ref}`failed fits and recovery <failed-fits-and-recovery>`.
`InvalidDataError` is a `DataError` and a `ValueError`, so either handler can
catch errors for missing or non-finite numeric targets, mismatched row counts,
unpaired validation data, and invalid sampling weights. Other granular errors
retain their existing inheritance. Import granular
error types from `deeptab.core.exceptions`.

```{warning}
SciPy sparse matrices and sparse arrays are not supported. Convert to a dense
array before fitting only when it fits in memory. Current rejection errors do
not consistently identify sparse input; a failed sklearn sparse check records
that validation gap, not support for sparse training.
```

## Constructor Pattern

```python
from deeptab.configs import MLPConfig, PreprocessingConfig, TrainerConfig
from deeptab.models import MLPRegressor

model = MLPRegressor(
    model_config=MLPConfig(layer_sizes=[256, 128, 32], dropout=0.2),
    preprocessing_config=PreprocessingConfig(numerical_method="standardization"),
    trainer_config=TrainerConfig(lr=1e-3, batch_size=256, max_epochs=100),
    random_state=101,
)
```

The split-config API is the recommended style for new code.

### Cloning and observability

`get_params()` reports `observability_config` alongside the model, preprocessing,
trainer, and seed parameters. `set_params(observability_config=...)` replaces it.
Cloning copies the observability configuration in both the split-config and
default-constructor paths, but does not copy fitted state or an active run.

```python
from sklearn.base import clone
from deeptab.core.observability import ObservabilityConfig
from deeptab.models import MLPClassifier

obs = ObservabilityConfig(root_dir="experiments", experiment_name="cv")
classifier = MLPClassifier(observability_config=obs, random_state=42)
cloned = clone(classifier)
cloned_obs = cloned.get_params()["observability_config"]
assert cloned_obs == obs
assert cloned_obs is not obs
```

```{note}
Each cloned estimator creates its own run directory when fitted. Cross-validation
and parameter searches therefore retain run tracking, but may create many runs.
Optional structured logging and experiment trackers still require their usual
dependencies.
```

## Fit

You can train in one of two ways. Pass `X` and `y` alone and DeepTab holds out a validation fraction internally, or pass your own `X_val` and `y_val` to control the split yourself.

```python
# Auto split: DeepTab holds out val_size (default 0.2) for validation
model.fit(X, y)

# Explicit split: you supply the validation set, e.g. a time-based holdout
model.fit(
    X_train,
    y_train,
    X_val=X_val,
    y_val=y_val,
)
```

```{note}
`X` and `y` are required; `X_val` and `y_val` are optional. When you pass `X_val` you must also pass `y_val`, and `val_size` is then ignored because nothing is held out from `X`. There is no separate test set inside `fit()`: keep your test data aside and use `predict()` or `evaluate()` on it afterwards.
```

Early stopping, the learning-rate scheduler, and checkpointing all watch the validation metric, so a meaningful validation set, whether automatic or explicit, matters for good results.

Useful fit arguments:

| Argument                                     | Use                                                                                                  |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `X`, `y`                                     | Training features and targets.                                                                       |
| `X_val`, `y_val`                             | Explicit validation set. If omitted, DeepTab creates one.                                            |
| `embeddings`, `embeddings_val`               | Optional external embeddings for train/validation data.                                              |
| `max_epochs`, `batch_size`, `lr`, `patience` | Legacy fit-time overrides; prefer `TrainerConfig` for reusable experiments.                          |
| `train_metrics`, `val_metrics`               | Optional metrics logged during training; accepts `torchmetrics.Metric` or `DeepTabMetric` instances. |
| `dataloader_kwargs`                          | PyTorch loader options; `drop_last` affects training only.                                           |
| `**trainer_kwargs`                           | Additional Lightning trainer keyword arguments.                                                      |

### Sampling Is Not Weighted Loss

Classifiers accept `class_weight` for class-level loss weighting,
`balanced_sampler=True` for balanced row draws, and `sample_weight` for explicit
per-row sampling probabilities. `sample_weight` drives a `WeightedRandomSampler`;
it does not multiply individual loss terms. Sampling
weights must be one-dimensional, finite, non-negative, match the training row
count, and include at least one positive value. Invalid weights are rejected
before fitted state changes.
Passing a list or pandas Series of
weights, or validating their shape, does not establish sklearn-style weighted
fitting or equivalence with removing/repeating rows.

Point-estimate regressors and LSS models do not accept `sample_weight`, including
an explicit `None`. They raise `UnsupportedParamError` before input validation,
model construction, or estimator-state changes. This is a `DeepTabError` that
also inherits `ValueError`, so either exception hierarchy can catch it:

```python
from deeptab.core import UnsupportedParamError
from deeptab.models import MLPRegressor

regressor = MLPRegressor()
try:
    regressor.fit(X_train, y_train, sample_weight=weights)
except UnsupportedParamError as error:
    print(error)
# sample_weight is not supported for weighted-loss fitting.
# Fix: omit sample_weight from this call.
```

For LSS models, `family` is required:

```python
from deeptab.models import MambularLSS

model = MambularLSS()
model.fit(X_train, y_train, family="normal")
```

LSS models can also be built before fitting. Choose the family and its constructor
options at build time; a fresh build without a family defaults to `"normal"`:

```python
from deeptab.models import MLPLSS

model = MLPLSS(random_state=42)
model.build_model(
    X_train, y_train,
    family="quantile",
    distributional_kwargs={"quantiles": [0.1, 0.5, 0.9]},
)
model.fit(X_train, y_train, family="quantile", rebuild=False)
```

For the same family, omitted `distributional_kwargs` reuse the selected options.
Changing the family or options requires `rebuild=True`. `rebuild=False` continues
training the existing network; it does not reinitialize its weights.

Continuation also reuses fitted preprocessing while rebuilding data and loaders
from the supplied compatible inputs. It creates a new trainer, optimizer and
scheduler rather than resuming their checkpoint state. See
{ref}`weight continuation <weight-continuation>` for overrides and failure
semantics. To select a validation metric for callbacks and a plateau scheduler,
pass `monitor` and `mode` to `fit`; explicitly configured callback or scheduler
settings retain their documented precedence in the
{ref}`training guide <monitoring-precedence>`.

## Predict

```python
labels = classifier.predict(X_test)
values = regressor.predict(X_test)
params = lss_model.predict(X_test)
```

For classifiers:

```python
probabilities = classifier.predict_proba(X_test)
```

For external embeddings at inference:

```python
predictions = model.predict(X_test, embeddings=test_embeddings)
```

## Evaluate

`evaluate()` returns a `{metric_name: score}` dictionary. With no `metrics` argument it uses the task defaults from the metric registry, so the keys are the metric short names:

```python
classifier.evaluate(X_test, y_test)
# {"accuracy": ..., "auroc": ..., "log_loss": ...}

regressor.evaluate(X_test, y_test)
# {"rmse": ..., "mae": ..., "r2": ...}
```

For tutorials and papers, pass explicit metrics. The dictionary values are callables with the signature `metric(y_true, y_pred)`; the built-in `DeepTabMetric` classes route probability-based metrics (such as `LogLoss` and `AUROC`) to `predict_proba` automatically:

```python
from deeptab.metrics import Accuracy, AUROC, LogLoss

classifier.evaluate(
    X_test,
    y_test,
    metrics={
        "accuracy": Accuracy(),
        "auroc": AUROC(),
        "log_loss": LogLoss(),
    },
)
```

Accuracy and F1 consume class labels; AUROC and log loss consume probabilities.
String labels are supported by `Accuracy` and by macro or weighted `F1Score`.
For binary F1, select the positive class explicitly:

```python
from deeptab.metrics import Accuracy, F1Score

classifier.evaluate(
    X_test,
    y_test,
    metrics={"accuracy": Accuracy(), "f1": F1Score(pos_label="yes")},
)
```

Here `"yes"` must be one of the classifier's two target labels. The default
positive label remains `1` for numeric binary targets. Direct metric calls accept
the same labels as `predict()`; `Accuracy` and `F1Score` also accept numeric
binary probability scores or matrices whose columns use class-index order.

For ensembles, member probabilities are averaged before probability-based
evaluation. Training and validation epoch metrics use the epoch's accumulated
inputs or metric state, not an unweighted mean of per-batch scores. Metric state
resets between sanity validation and training epochs. A valid probability shape
or finite score alone is not evidence that a model learned the task.

## Score

`score()` follows the scikit-learn convention of one default metric per estimator family (higher is better):

| Estimator  | Default `score()` |
| ---------- | ----------------- |
| Classifier | accuracy          |
| Regressor  | R2                |
| LSS        | negative mean NLL |

LSS `score()` returns a single float, computed from raw network outputs so that
parameter transforms are applied exactly once. Higher is better; use
`-lss_model.score(X_test, y_test)` to report mean negative log-likelihood (NLL)
as a loss. LSS accepts only `metric="NLL"`. For quantile models, the returned
value is the negative mean training pinball loss, not a likelihood.

Pass a metric explicitly if you need F1, log loss, or another convention:

```python
from sklearn.metrics import log_loss

loss = classifier.score(X_test, y_test, metric=(log_loss, True))
```

## Learned Attributes

After `fit()` or `build_model()`, DeepTab estimators expose common sklearn-style fitted attributes:

| Attribute           | Available on                                          | Meaning                                      |
| ------------------- | ----------------------------------------------------- | -------------------------------------------- |
| `n_features_in_`    | Classifier, regressor, LSS                            | Number of input columns seen during fitting. |
| `feature_names_in_` | Estimators fitted with string-named DataFrame columns | Feature names and order seen during fitting. |
| `classes_`          | Classifiers and categorical LSS                       | Class labels seen during fitting.            |

Prediction inputs are checked against the fitted feature count. When the model was fitted with named DataFrame columns, prediction DataFrames must use the same feature names in the same order. This catches accidental column drops, additions, and reordering before inference.

## Save and Load

DeepTab has two persistence layers:

| Method                                          | Scope                                 | Use case                                                                                                |
| ----------------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `model.save(...)` / `Estimator.load(...)`       | Full fitted estimator artifact        | Reuse a trained classifier, regressor, or LSS model for inference or reproducible experiments.          |
| `BaseModel.save_model(...)` / `load_model(...)` | Raw PyTorch architecture weights only | Low-level architecture work where you already know how to rebuild the model and preprocessing pipeline. |

For normal user workflows, prefer the estimator-level API:

```python
model.fit(X_train, y_train)
model.save("model.deeptab")

loaded = type(model).load("model.deeptab")
predictions = loaded.predict(X_test)
score = loaded.score(X_test, y_test)
```

The constructor's model, preprocessing, trainer configs, and seed are restored
for parameter inspection, cloning, and refitting. A normal refit starts fresh
rather than resuming a Lightning checkpoint. See
[model operations](model_operations.md)
for an example and the limits of recovering settings from older bundles.

To reuse neural weights and fitted preprocessing with compatible new training
data, call `fit(..., rebuild=False)`. Data, splits, and loaders are refreshed;
optimizer and scheduler state are not resumed. Class labels, transformed
feature widths, and the output head must remain compatible. Task-object
replacements require rebuilding. See
{ref}`weight continuation <weight-continuation>` for an executable example,
supported overrides, sampling restrictions, and pretraining behavior.

The saved estimator bundle is designed as a fitted inference artifact. It includes:

| Artifact field             | Why it matters                                                                                                                     |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Architecture metadata      | Stores the model class, module, registry status, config class, and resolved config values.                                         |
| Trained weights            | Restores the fitted `TaskModel` state.                                                                                             |
| Fitted preprocessing state | Reuses the exact fitted preprocessing object instead of refitting on future data.                                                  |
| Retrieval candidate data   | TabR and ModernNCA retain transformed training candidates and encoded targets required for inference.                              |
| Feature schema             | Stores column order, numerical/categorical/embedding feature groups, dimensions, and feature preprocessing metadata.               |
| Task metadata              | Stores the task type, regression/LSS flags, distribution family for LSS, number of output classes, and `classes_` for classifiers. |
| Runtime/debug metadata     | Stores Python, platform, DeepTab, PyTorch, Lightning, pandas, NumPy, scikit-learn, pretab, and related dependency versions.        |

Using pandas DataFrames is recommended because the saved schema can preserve meaningful column names. NumPy inputs are supported, but their inferred column order is positional.

```python
loaded = MambularClassifier.load("model.deeptab")

loaded.input_columns_
loaded.feature_schema_
loaded.task_info_
loaded.versions_
```

LSS artifacts also retain `distributional_kwargs`, including configured quantiles,
Tweedie power, mixture component count, and inferred categorical or Dirichlet width.
The options are available as `loaded.distributional_kwargs_` and in
`loaded.task_info_["distributional_kwargs"]`.

When older artifacts omit family options, loading falls back to constructor
defaults. Missing custom options cannot be recovered from weights alone. See
[model operations](model_operations.md)
for the supported artifact versions.

Retrieval artifacts require training-data-level access controls. Older files
without their required candidate bank need original-data refitting, and the
new payload does not repair incompatible historical PreTab pickles. Standard
Python pickle is not a replacement for the supported estimator save/load API.
See {ref}`retrieval-artifacts` and {ref}`historical-artifacts` for the limits.

## Model Inspection

DeepTab estimators expose a small inspection layer for understanding a configured or fitted model.

| Method              | Returns                                                                                                            | When to use                                               |
| ------------------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| `describe()`        | Dictionary with estimator, architecture, task, feature counts, config classes, and parameter counts when available | Programmatic metadata for reports and experiment tracking |
| `summary()`         | Compact human-readable string                                                                                      | Notebook/log output before or after training              |
| `parameter_table()` | `pandas.DataFrame` with parameter name, module, shape, count, trainability, dtype, and device                      | Auditing model size and trainable layers                  |
| `runtime_info()`    | Dictionary with device, dtype, precision, accelerator, strategy, batch size, optimizer, and trainer state          | Checking how the model is actually running                |

```python
model.fit(X_train, y_train)

print(model.summary())
metadata = model.describe()
params = model.parameter_table()
runtime = model.runtime_info()
```

`describe()`, `summary()`, and `runtime_info()` are safe to call before fitting. `parameter_table()` requires a built or fitted model because the PyTorch modules do not exist until DeepTab has seen the feature schema.

```python
model = MambularClassifier()

print(model.describe()["built"])
print(model.runtime_info()["batch_size"])

# Raises ValueError until fit() or build_model() has created the network.
model.parameter_table()
```

```{tip}
Use `runtime_info()` in benchmark notebooks and experiment logs. It records the resolved runtime state, which can differ from what you intended if Lightning chooses a different accelerator or if the model was loaded on CPU.
```

## scikit-learn Integration

DeepTab implements `get_params` and `set_params`, including nested config parameters:

```python
from deeptab.configs import MambularConfig, TrainerConfig
from deeptab.models import MambularClassifier

model = MambularClassifier(model_config=MambularConfig(), trainer_config=TrainerConfig())
model.get_params()

model.set_params(
    model_config__d_model=128,
    trainer_config__lr=3e-4,
)
```

Nested `<config>__<field>` keys need an estimator constructed with config
objects, as above. On a default-constructed estimator, which stores `None` for
every config, they raise `ValueError`. Such an estimator takes the fields of its
model config as flat names instead, such as `set_params(layer_sizes=[64, 32])`.
It also takes the v1 preprocessing names, such as `numerical_preprocessing` or
`n_bins`, which are resolved like the deprecated `PreprocessingConfig` fields of
the same name. Prefer passing a `PreprocessingConfig` for new code. Flat
preprocessing parameters describe the next `fit()`: they leave the fitted
preprocessor of the current model untouched, and an estimator returned by
`load()` refits with the parameters `get_params()` reports.

The same nested keys work in `GridSearchCV`:

```python
from sklearn.model_selection import GridSearchCV
from deeptab.configs import MambularConfig, PreprocessingConfig, TrainerConfig
from deeptab.models import MambularClassifier

estimator = MambularClassifier(
    model_config=MambularConfig(),
    preprocessing_config=PreprocessingConfig(),
    trainer_config=TrainerConfig(max_epochs=30, patience=5),
)

search = GridSearchCV(
    estimator=estimator,
    param_grid={
        "model_config__d_model": [32, 64],
        "trainer_config__lr": [1e-3, 3e-4],
    },
    cv=3,
    n_jobs=1,
)
```

## Practical Differences From sklearn

DeepTab models train neural networks, so `fit()` is slower than fitting most classical sklearn estimators. Validation data, early stopping, checkpoints, GPU settings, and random seeds matter.

For reproducible research:

1. Use explicit train/validation/test splits.
2. Set `random_state` on the estimator and split functions.
3. Save model, preprocessing, and config choices.
4. Report the exact DeepTab version.

## Next Steps

- [Config System](config_system)
- [Training and Evaluation](training_and_evaluation)
