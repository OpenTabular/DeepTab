from __future__ import annotations

import warnings

import lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelSummary

from deeptab.core.exceptions import ArchitectureRequirementError


def _validate_pretrainable_model(
    model: object,
    *,
    pool_sequence: bool,
    save_embeddings: bool,
) -> None:
    """Check that *model* has the interface required for contrastive pretraining.

    Parameters
    ----------
    model:
        The architecture instance to validate.
    pool_sequence:
        Whether sequence pooling will be used during pretraining.
    save_embeddings:
        Whether the pretrainer will call ``get_embedding_state_dict()`` at the end.

    Raises
    ------
    ArchitectureRequirementError
        If any required method or attribute is missing.
    """
    missing = []
    if not hasattr(model, "embedding_layer"):
        missing.append("embedding_layer (attribute)")
    if not hasattr(model, "encode"):
        missing.append("encode() method")
    if pool_sequence and not hasattr(model, "pool_sequence"):
        missing.append("pool_sequence() method (required when pool_sequence=True)")
    if save_embeddings and not hasattr(model, "get_embedding_state_dict"):
        missing.append("get_embedding_state_dict() method (required to save embeddings)")

    if missing:
        raise ArchitectureRequirementError(
            "This architecture does not support contrastive pretraining.\n"
            "Missing:\n" + "\n".join(f"  \u2022 {m}" for m in missing) + "\n"
            "Suggestion: use an architecture with embedding layers "
            "(e.g. TabTransformerClassifier, FTTransformerClassifier, MambularClassifier)."
        )


class ContrastivePretrainer(pl.LightningModule):
    """Lightning module for contrastive pretraining of feature embeddings.

    Wraps an architecture's embedding and encoder layers and trains them with a
    label-aware contrastive objective: representations of rows with similar
    targets (k nearest neighbors in label space) are pulled together while
    dissimilar rows are pushed apart, using a cosine embedding loss. The
    pretrained embedding weights can then be loaded into a fresh estimator to
    warm-start supervised training.

    Parameters
    ----------
    base_model : BaseModel
        The architecture instance whose embeddings are pretrained. Must expose
        ``embedding_layer``, ``encode()`` and, when ``pool_sequence`` is set,
        ``pool_sequence()``.
    k_neighbors : int, optional (default=5)
        Number of label-space neighbors treated as positives per anchor.
    temperature : float, optional (default=0.1)
        Unused with the cosine embedding loss; reserved for a future InfoNCE
        objective. A non-default value raises a ``FutureWarning``.
    lr : float, optional (default=1e-4)
        Learning rate for the Adam optimizer.
    regression : bool, optional (default=True)
        Whether the target is continuous. Controls how neighbors are selected.
    margin : float, optional (default=0.5)
        Margin for the cosine embedding loss applied to negative pairs.
    use_positive : bool, optional (default=True)
        Whether to include the positive (pull-together) term in the loss.
    use_negative : bool, optional (default=True)
        Whether to include the negative (push-apart) term in the loss.
    pool_sequence : bool, optional (default=True)
        Whether to pool the sequence dimension of the encoded representation.

    Attributes
    ----------
    estimator : BaseModel
        The wrapped architecture being pretrained.
    loss_fn : nn.CosineEmbeddingLoss
        The contrastive loss function.
    """

    def __init__(
        self,
        base_model,
        k_neighbors=5,
        temperature=0.1,
        lr=1e-4,
        regression=True,
        margin=0.5,
        use_positive=True,
        use_negative=True,
        pool_sequence=True,
    ):
        super().__init__()
        self.estimator = base_model
        self.estimator.eval()
        self.k_neighbors = k_neighbors
        self.lr = lr
        self.regression = regression
        self.margin = margin
        self.use_positive = use_positive
        self.use_negative = use_negative
        self.pool_sequence = pool_sequence
        self.loss_fn = nn.CosineEmbeddingLoss(margin=margin, reduction="mean")

        if temperature != 0.1:
            warnings.warn(
                "ContrastivePretrainer: temperature is not used with CosineEmbeddingLoss "
                "and has no effect. Set objective='infonce' to use temperature-scaled "
                "contrastive loss (future feature).",
                FutureWarning,
                stacklevel=2,
            )
        self.temperature = temperature

    def _sample_indices(self, indices: torch.Tensor, k: int) -> torch.Tensor:
        """Sample *k* entries from *indices*, with replacement when ``len < k``.

        When *indices* is empty (single-class batch) an empty tensor is returned
        and the caller is responsible for handling that case.

        Parameters
        ----------
        indices:
            1-D tensor of candidate indices.
        k:
            Number of indices to return.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(k,)`` drawn from *indices*, or an empty tensor
            when *indices* is empty.
        """
        n = indices.numel()
        if n == 0:
            return indices  # caller must handle the empty case
        if n >= k:
            perm = torch.randperm(n, device=indices.device)[:k]
            return indices[perm]
        # With replacement to fill the deficit
        extra = torch.randint(n, (k - n,), device=indices.device)
        return torch.cat([indices, indices[extra]])

    def forward(self, x):
        x = self.estimator.encode(x, grad=True)
        if self.pool_sequence:
            return self.estimator.pool_sequence(x)
        return x  # Return unpooled sequence embeddings (N, S, D)

    def get_knn(self, labels):
        """Return the positive and negative neighbor indices for a batch.

        For classification, rows without both a same-class and a
        different-class neighbor are left out, so row ``i`` of the result need
        not belong to batch row ``i``.

        Parameters
        ----------
        labels : torch.Tensor
            Batch targets: class indices of shape ``(N,)`` for classification,
            or target values of shape ``(N, 1)`` for regression.

        Returns
        -------
        knn_indices, neg_indices : torch.Tensor
            Positive and negative neighbor indices, each of shape ``(A, k)``.
        """
        knn_indices, neg_indices, _ = self._pair_indices(labels)
        return knn_indices, neg_indices

    def _pair_indices(self, labels):
        """Return ``(knn_indices, neg_indices, anchor_indices)`` for a batch.

        Row ``i`` of the neighbor indices belongs to the anchor row
        ``anchor_indices[i]`` of the batch.
        """
        batch_size = labels.size(0)
        k_neighbors = min(self.k_neighbors, batch_size - 1)

        if not self.regression:
            knn_indices_list = []
            neg_indices_list = []

            for i in range(batch_size):
                pos = (labels == labels[i]).nonzero(as_tuple=True)[0]
                neg = (labels != labels[i]).nonzero(as_tuple=True)[0]
                pos = pos[pos != i]

                knn_indices_list.append(self._sample_indices(pos, k_neighbors))
                neg_indices_list.append(self._sample_indices(neg, k_neighbors))

            # Filter out samples where either positive or negative set was empty
            valid = [
                i for i in range(batch_size) if knn_indices_list[i].numel() > 0 and neg_indices_list[i].numel() > 0
            ]
            if not valid:
                raise ValueError(
                    "Contrastive pretraining: every sample in this batch has either "
                    "no same-class or no different-class neighbors. "
                    "Use a larger batch size or stratified sampling."
                )
            knn_indices = torch.stack([knn_indices_list[i] for i in valid])
            neg_indices = torch.stack([neg_indices_list[i] for i in valid])
            anchor_indices = torch.tensor(valid, dtype=torch.long)
        else:
            with torch.no_grad():
                target_distances = torch.cdist(labels.float(), labels.float(), p=2).squeeze(-1)
            knn_indices = target_distances.topk(k_neighbors + 1, largest=False).indices[:, 1:]
            neg_indices = target_distances.topk(k_neighbors, largest=True).indices
            anchor_indices = torch.arange(batch_size)

        return knn_indices.to(self.device), neg_indices.to(self.device), anchor_indices.to(self.device)

    def contrastive_loss(self, embeddings, knn_indices, neg_indices, anchor_indices=None):
        """Cosine-embedding loss between anchors and their positive/negative neighbors.

        Parameters
        ----------
        embeddings : torch.Tensor
            Batch embeddings, shape ``(N, D)``, or ``(N, S, D)`` when
            ``pool_sequence=False``.
        knn_indices, neg_indices : torch.Tensor
            Positive and negative neighbor indices, shape ``(A, k)``; row ``i``
            belongs to the anchor ``anchor_indices[i]``.
        anchor_indices : torch.Tensor, optional
            Batch rows used as anchors, shape ``(A,)``. ``None`` uses every row.

        Returns
        -------
        torch.Tensor
            Scalar loss (summed over sequence positions when
            ``pool_sequence=False``).
        """
        if not self.pool_sequence:
            N, S, D = embeddings.shape
            loss = 0.0
            for i in range(S):
                embs = embeddings[:, i, :]
                k_neighbors = knn_indices.shape[1]
                embs = F.normalize(embs, p=2, dim=-1)
                anchors = embs if anchor_indices is None else embs[anchor_indices]
                N = anchors.shape[0]

                positive_pairs = embs[knn_indices] if self.use_positive else None
                negative_pairs = embs[neg_indices] if self.use_negative else None

                pairs = []
                pair_labels = []

                if self.use_positive:
                    pairs.append(positive_pairs.view(-1, D))  # type: ignore[union-attr]
                    pair_labels.append(torch.ones(N * k_neighbors, device=self.device))
                if self.use_negative:
                    pairs.append(negative_pairs.view(-1, D))  # type: ignore[union-attr]
                    pair_labels.append(-torch.ones(N * k_neighbors, device=self.device))

                if not pairs:
                    raise ValueError("At least one of use_positive or use_negative must be True.")

                all_pairs = torch.cat(pairs, dim=0)
                all_pair_labels = torch.cat(pair_labels, dim=0)

                # Anchor layout must match cat(pairs): one anchor-major block of
                # k rows per anchor, tiled once per pair type.
                embeddings_s = anchors.repeat_interleave(k_neighbors, dim=0).repeat(len(pairs), 1)
                _loss = self.loss_fn(embeddings_s, all_pairs, all_pair_labels)
                loss += _loss

            return loss

        else:
            D = embeddings.shape[1]
            k_neighbors = knn_indices.shape[1]
            embeddings = F.normalize(embeddings, p=2, dim=-1)
            anchors = embeddings if anchor_indices is None else embeddings[anchor_indices]
            N = anchors.shape[0]

            positive_pairs = embeddings[knn_indices] if self.use_positive else None
            negative_pairs = embeddings[neg_indices] if self.use_negative else None

            pairs = []
            pair_labels = []

            if self.use_positive:
                pairs.append(positive_pairs.view(-1, D))  # type: ignore[union-attr]
                pair_labels.append(torch.ones(N * k_neighbors, device=self.device))
            if self.use_negative:
                pairs.append(negative_pairs.view(-1, D))  # type: ignore[union-attr]
                pair_labels.append(-torch.ones(N * k_neighbors, device=self.device))

            if not pairs:
                raise ValueError("At least one of use_positive or use_negative must be True.")

            all_pairs = torch.cat(pairs, dim=0)
            all_pair_labels = torch.cat(pair_labels, dim=0)

            # Anchor layout must match cat(pairs): one anchor-major block of
            # k rows per anchor, tiled once per pair type.
            embeddings_s = anchors.repeat_interleave(k_neighbors, dim=0).repeat(len(pairs), 1)
            loss = self.loss_fn(embeddings_s, all_pairs, all_pair_labels)
            return loss

    def _cannot_form_pairs(self, batch) -> bool:
        """Whether *batch* is too small for any row to be an anchor.

        Regression needs two rows. Classification needs three, because an
        anchor needs both a same-class and a different-class neighbor. Such a
        batch (e.g. the last batch of an epoch) is skipped instead of failing.
        """
        _, labels = batch
        return labels.size(0) < (2 if self.regression else 3)

    def training_step(self, batch, batch_idx):
        if self._cannot_form_pairs(batch):
            return None
        self.estimator.embedding_layer.train()

        data, labels = batch
        embeddings = self(data)
        knn_indices, neg_indices, anchor_indices = self._pair_indices(labels)
        loss = self.contrastive_loss(embeddings, knn_indices, neg_indices, anchor_indices)

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def test_step(self, batch, batch_idx):
        if self._cannot_form_pairs(batch):
            return None
        data, labels = batch
        embeddings = self(data)
        knn_indices, neg_indices, anchor_indices = self._pair_indices(labels)
        loss = self.contrastive_loss(embeddings, knn_indices, neg_indices, anchor_indices)
        self.log("test_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if self._cannot_form_pairs(batch):
            return None
        data, labels = batch
        embeddings = self(data)
        knn_indices, neg_indices, anchor_indices = self._pair_indices(labels)
        loss = self.contrastive_loss(embeddings, knn_indices, neg_indices, anchor_indices)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.estimator.parameters(), lr=self.lr)


def pretrain_embeddings(
    base_model,
    train_dataloader,
    pretrain_epochs=5,
    k_neighbors=5,
    temperature=0.1,
    save_path="pretrained_embeddings.pth",
    regression=True,
    lr=1e-3,
    use_positive=True,
    use_negative=True,
    pool_sequence=True,
):
    """Contrastively pretrain an architecture's embeddings and save them to disk.

    Validates that *base_model* supports pretraining, runs the
    :class:`ContrastivePretrainer` for ``pretrain_epochs`` epochs over
    *train_dataloader*, and writes the resulting embedding state dict to
    *save_path*. The saved weights can later be loaded via
    ``base_model.load_embedding_state_dict()`` to warm-start supervised
    training.

    Parameters
    ----------
    base_model : BaseModel
        The architecture instance whose embeddings are pretrained. Must expose
        ``embedding_layer``, ``encode()``, ``get_embedding_state_dict()`` and,
        when ``pool_sequence`` is set, ``pool_sequence()``.
    train_dataloader : torch.utils.data.DataLoader
        Dataloader yielding training batches for the contrastive objective.
    pretrain_epochs : int, optional (default=5)
        Number of pretraining epochs.
    k_neighbors : int, optional (default=5)
        Number of label-space neighbors treated as positives per anchor.
    temperature : float, optional (default=0.1)
        Unused with the cosine embedding loss; reserved for a future InfoNCE
        objective.
    save_path : str, optional (default="pretrained_embeddings.pth")
        Path to write the pretrained embedding state dict to.
    regression : bool, optional (default=True)
        Whether the target is continuous. Controls how neighbors are selected.
    lr : float, optional (default=1e-3)
        Learning rate for the Adam optimizer.
    use_positive : bool, optional (default=True)
        Whether to include the positive (pull-together) term in the loss.
    use_negative : bool, optional (default=True)
        Whether to include the negative (push-apart) term in the loss.
    pool_sequence : bool, optional (default=True)
        Whether to pool the sequence dimension of the encoded representation.

    Raises
    ------
    ~deeptab.core.exceptions.ArchitectureRequirementError
        If *base_model* does not expose the interface required for pretraining.
    """
    _validate_pretrainable_model(
        base_model,
        pool_sequence=pool_sequence,
        save_embeddings=True,
    )

    print("Pretraining embeddings...")
    model = ContrastivePretrainer(
        base_model=base_model,
        k_neighbors=k_neighbors,
        temperature=temperature,
        lr=lr,
        regression=regression,
        use_positive=use_positive,
        use_negative=use_negative,
        pool_sequence=pool_sequence,
    )

    trainer = pl.Trainer(
        max_epochs=pretrain_epochs,
        enable_progress_bar=True,
        callbacks=[
            ModelSummary(max_depth=2),
        ],
    )
    model.train()
    trainer.fit(model, train_dataloader)

    torch.save(base_model.get_embedding_state_dict(), save_path)
    print(f"Embeddings saved to {save_path}")
