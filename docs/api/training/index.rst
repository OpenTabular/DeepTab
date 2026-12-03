.. -*- mode: rst -*-

.. currentmodule:: deeptab.training

Training
========

Low-level training utilities and Lightning modules. Most users should use the high-level
model API (``MambularClassifier``, etc.) instead of these classes directly.

Core Classes
------------

=======================================    =======================================================================================================
Class                                       Description
=======================================    =======================================================================================================
:class:`TaskModel`                         PyTorch Lightning module wrapping DeepTab architectures for training.
:class:`ContrastivePretrainer`             Self-supervised pretraining using contrastive learning on tabular data.
:func:`pretrain_embeddings`                Convenience function for pretraining feature embeddings.
=======================================    =======================================================================================================

When to Use
-----------

**Use the high-level API** (recommended):

.. code-block:: python

    from deeptab.models import MambularClassifier

    model = MambularClassifier()
    model.fit(X_train, y_train, max_epochs=50)

**Use these classes** when you need:

- Custom training loops with PyTorch Lightning
- Self-supervised pretraining before supervised training
- Integration with Lightning callbacks and loggers
- Multi-GPU or TPU training beyond the built-in support

TaskModel
---------

``TaskModel`` is the Lightning module used internally by all DeepTab estimators.
It wraps the base architecture and handles:

- Forward pass and loss computation
- Optimizer and scheduler configuration
- Metric logging

.. code-block:: python

    import lightning.pytorch as pl
    from pretab import Preprocessor

    from deeptab.training import TaskModel
    from deeptab.architectures import Mambular
    from deeptab.configs import MambularConfig
    from deeptab.data import TabularDataModule

    preprocessor = Preprocessor(
        numerical_method="standardization",
        categorical_method="int",
        output_structure="blocks",
        output_format="dense",
    )
    datamodule = TabularDataModule(
        preprocessor=preprocessor,
        batch_size=128,
        shuffle=True,
        regression=False,
        X_val=X_val,
        y_val=y_val,
    )
    datamodule.preprocess_data(X_train, y_train)

    model = TaskModel(
        model_class=Mambular,
        config=MambularConfig(d_model=128, n_layers=6),
        feature_information=(
            datamodule.num_feature_info,
            datamodule.cat_feature_info,
            datamodule.embedding_feature_info,
        ),
        num_classes=datamodule.num_classes,
    )

    trainer = pl.Trainer(max_epochs=50)
    trainer.fit(model, datamodule=datamodule)

Use contiguous integer class labels starting at zero. ``TaskModel`` constructs
the backbone from its class, configuration, and fitted feature metadata; it does
not accept an already constructed backbone through a ``model`` argument.

Contrastive Pretraining
------------------------

Contrastive pretraining warm-starts a model's **embedding layer** before
supervised training by pulling together rows that are close in target space and
pushing apart rows that are far. Pairs are built from the labels: same-class rows
(classification) or nearest-in-target rows (regression) form positives, and the
rest form negatives. It is most useful on **small or label-scarce datasets**,
where good embeddings are hard to learn from the supervised signal alone.

Only architectures with an embedding layer *and* a contextualizing block
(``mamba``, ``rnn``/``lstm`` or ``encoder``) support it: Mambular,
MambAttention, FTTransformer, TabTransformer, SAINT and TabulaRNN. The
high-level ``pretrain()`` raises ``ValueError`` for models without an embedding
layer (for example MLP, ResNet, NODE, TabM) and for embedding models without a
contextualizing block (AutoInt, ENODE). The low-level :func:`pretrain_embeddings`
raises ``ArchitectureRequirementError`` when the backbone has no
``embedding_layer``, and the same ``ValueError`` as ``pretrain()`` when it has
no contextualizing block.

High-level API (recommended)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``pretrain()`` is available on the ``*Classifier`` and ``*Regressor``
estimators; the ``*LSS`` estimators do not expose it. Build the model first so
the backbone and data pipeline exist, warm-start the embeddings in place, then
fit as usual:

.. code-block:: python

    from deeptab.models import FTTransformerClassifier

    model = FTTransformerClassifier()
    model.build_model(X_train, y_train)          # build backbone + data pipeline
    model.pretrain(pretrain_epochs=15, k_neighbors=10)
    model.fit(X_train, y_train, max_epochs=50)   # supervised fine-tuning

``pretrain()`` updates the live model's embeddings, so the following ``fit()``
continues from the pretrained weights. It also writes the embedding weights to
``save_path`` for reuse.

.. note::

   ``fit()``'s ``rebuild`` argument defaults to ``None``, which resolves to
   ``False`` right after ``pretrain()`` and to ``True`` otherwise, so a plain
   ``fit()`` call never has to say which one it wants. Passing ``rebuild=True``
   explicitly still rebuilds the architecture from scratch, discarding the
   pretrained embeddings, and raises a ``UserWarning`` when it does so.

Low-level API
~~~~~~~~~~~~~~

:func:`pretrain_embeddings` runs the same procedure on a raw architecture
instance and a PyTorch ``DataLoader`` that yields ``(data, labels)`` batches,
saving the learned embedding weights to ``save_path``:

.. code-block:: python

    import torch
    from deeptab.training import pretrain_embeddings

    # train_dataloader yields (data, labels): ``data`` is whatever the backbone's
    # encode() expects; ``labels`` drive the positive/negative pairing.
    pretrain_embeddings(
        base_model,
        train_dataloader,
        pretrain_epochs=5,
        k_neighbors=5,
        save_path="pretrained_embeddings.pth",
    )

    # Reuse the weights in a model that shares the same architecture.
    base_model.load_embedding_state_dict(torch.load("pretrained_embeddings.pth"))

For full control over the objective (margin, positive/negative terms, sequence
pooling), use :class:`ContrastivePretrainer` directly.

.. note::

   Pairs are formed **within each batch**. For classification, a sample acts as
   an anchor only when its batch holds at least one same-class and one
   different-class neighbor; other samples are skipped, and pretraining raises a
   ``ValueError`` only when no sample in a batch qualifies. Use a batch size
   large enough to cover the classes, or a stratified sampler.

   Batches too small to form any pair are skipped rather than raising: a
   one-row batch (for example the last batch of an epoch) and, for
   classification, a two-row batch, where no sample can have both a same-class
   and a different-class neighbor.

See Also
--------

- :doc:`../../core_concepts/training_and_evaluation`: Training guide
- :doc:`../models/index`: High-level model API
- `PyTorch Lightning docs <https://lightning.ai/docs/pytorch/stable/>`_

Reference
---------

.. toctree::
   :maxdepth: 1
   :hidden:

   training_ref
