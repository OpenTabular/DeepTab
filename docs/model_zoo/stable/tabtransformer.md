# TabTransformer

**Available as:** `TabTransformerClassifier`, `TabTransformerRegressor`, and `TabTransformerLSS` in `deeptab.models`.

## Overview

TabTransformer uses self-attention to contextualize categorical feature embeddings. DeepTab's implementation follows that core idea: categorical and external embedding features pass through a Transformer encoder, while numerical features are normalized and concatenated afterward before the prediction head.

Use it when categorical interactions are central to the task. If the dataset has no categorical features, use FTTransformer, MLP, ResNet, or TabM instead.

Categorical-only datasets are supported. When there are no numerical features, the pooled categorical representation passes directly to the prediction head, with no numerical normalization or concatenation.

## Architectural Details

DeepTab's `TabTransformer` pipeline is:

1. Validate that categorical feature information is present.
2. Embed categorical and external embedding features with `EmbeddingLayer`.
3. Apply a Transformer encoder to the categorical token sequence.
4. Pool the contextualized categorical tokens.
5. Concatenate the pooled categorical representation with the normalized numerical inputs, if any.
6. Predict with `MLPhead`.

```text
categorical tokens -> TransformerEncoder -> pooling
numerical features -> LayerNorm
[pooled categorical, normalized numerical] -> MLPhead
```

## Main Building Blocks

| Component             | DeepTab implementation                                      | Role                                                |
| --------------------- | ----------------------------------------------------------- | --------------------------------------------------- |
| Categorical tokenizer | `EmbeddingLayer(*({}, cat_feature_info, emb_feature_info))` | Embeds categorical columns only.                    |
| Transformer           | `CustomTransformerEncoderLayer` in `nn.TransformerEncoder`  | Contextualizes categorical tokens.                  |
| Numerical path        | `nn.LayerNorm(num_input_dim)`                               | Normalizes each row across its numerical inputs.    |
| Pooling               | `pool_sequence`                                             | Reduces categorical tokens.                         |
| Head                  | `MLPhead`                                                   | Combines categorical and numerical representations. |

## Implementation Notes

DeepTab raises a `ValueError` if no categorical features are available. This is intentional for this implementation, because the Transformer body is applied only to categorical tokens.

The default config uses `d_model=128`, `n_layers=4`, `n_heads=8`, `transformer_activation=ReGLU()`, and `transformer_dim_feedforward=512`.

Each encoder layer follows PyTorch's `nn.TransformerEncoderLayer` ordering. `attn_dropout` sets dropout on the attention weights and on each sublayer output before its residual addition. The feed-forward hidden activations are not dropped out, and `ff_dropout` is part of the config but is not used by this encoder layer.

> **Configuration note:** `norm_first=True` is the default and builds pre-norm encoder layers: each attention and feed-forward sublayer normalizes its own input, and the residual stream itself stays unnormalized until the encoder's final `norm`. `norm_first=False` selects post-norm. Previously, the encoder layer accepted `norm_first` but always ran post-norm, so default TabTransformer models now compute differently. Models saved by earlier versions load without error but no longer reproduce their old predictions; retrain them.

> **Numerical path note:** The layer normalization runs across the numerical inputs of one row, not across rows. It therefore keeps how a row's numerical inputs relate to each other and drops their common level and scale. With `numerical_method="ple"`, the default, every numerical column becomes several inputs and most of the information is kept. In a table with a single numerical column, values inside the lowest bin still share one representation, and so do values inside the highest bin. With a method that gives one input per column, such as `"standardization"` or `"minmax"`, a table with two numerical columns keeps only which of the two is larger in each row. A model with exactly one numerical input skips the normalization and applies only the layer's scale and shift, because a single value normalized against itself is a constant. Previously that constant was all the model saw, so the table's only numerical column had no effect on predictions. Models saved before this change still load and keep computing what they were trained to compute, also in continued training with `rebuild=False`. A new `fit()` uses the column. A model with exactly one numerical input stores this choice as a flag with its weights, so DeepTab 2.1.1 and earlier cannot load an artifact that such a model writes, including a re-saved older model.

> **Pooling note:** Pooling uses width `d_model` and counts only categorical and external embedding tokens. Numerical features bypass this sequence and are concatenated afterward. With two categorical tokens of width 16, learned flattening uses `Linear(32, 16)`, regardless of how many numerical features are present. A list of feature-group counts is not a valid token count.

## Practical Config

```python
from deeptab.configs import PreprocessingConfig, TabTransformerConfig, TrainerConfig
from deeptab.models import TabTransformerClassifier

model = TabTransformerClassifier(
    model_config=TabTransformerConfig(
        d_model=128,
        n_layers=4,
        n_heads=8,
        attn_dropout=0.2,
        ff_dropout=0.1,
        pooling_method="avg",
    ),
    preprocessing_config=PreprocessingConfig(
        numerical_method="standardization",
        categorical_method="int",
    ),
    trainer_config=TrainerConfig(lr=3e-4, batch_size=128, max_epochs=100),
    random_state=101,
)
```

Key settings:

| Setting            | Typical range       | Effect                              |
| ------------------ | ------------------- | ----------------------------------- |
| `d_model`          | `64` to `256`       | Categorical token width.            |
| `n_layers`         | `2` to `6`          | Contextualization depth.            |
| `n_heads`          | `4` to `8`          | Attention heads.                    |
| `pooling_method`   | `"avg"` or `"cls"`  | How categorical tokens are reduced. |
| `head_layer_sizes` | `[]` to `[128, 64]` | Extra capacity after concatenation. |

## When To Use

Use TabTransformer for categorical-heavy datasets where context-dependent categorical embeddings are likely to matter. Prefer FTTransformer for numerical-heavy datasets.

## References

- Huang et al., [TabTransformer: Tabular Data Modeling Using Contextual Embeddings](https://arxiv.org/abs/2012.06678).
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
