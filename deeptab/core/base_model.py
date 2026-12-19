import logging
from argparse import Namespace

import torch
import torch.nn as nn

from .serialization import load_state_dict, save_state_dict

logger = logging.getLogger(__name__)


class BaseModel(nn.Module):
    def __init__(self, config=None, **kwargs):
        """Initializes the BaseModel with a configuration file and optional extra parameters.

        Parameters
        ----------
        config : object, optional
            Configuration object with model hyperparameters.
        **kwargs : dict
            Additional hyperparameters to be saved.
        """
        super().__init__()

        # Store the configuration object
        self.config = config if config is not None else {}

        # Store any additional keyword arguments
        self.extra_hparams = kwargs

    def save_hyperparameters(self, ignore=None):
        """Saves the configuration and additional hyperparameters while ignoring specified keys.

        Parameters
        ----------
        ignore : list, optional
            List of keys to ignore while saving hyperparameters, by default None.
        """
        if ignore is None:
            ignore = []

        # Filter the config and extra hparams for ignored keys. A config's
        # private attributes are its own bookkeeping, not hyperparameters.
        config_hparams = (
            {k: v for k, v in vars(self.config).items() if k not in ignore and not k.startswith("_")}
            if self.config
            else {}
        )
        extra_hparams = {k: v for k, v in self.extra_hparams.items() if k not in ignore}
        config_hparams.update(extra_hparams)

        # Merge config and extra hparams and convert to Namespace for dot notation
        self.hparams = Namespace(**config_hparams)

    def save_model(self, path):
        """Save the model parameters to the given path.

        Parameters
        ----------
        path : str
            Path to save the model parameters.
        """
        save_state_dict(self, path)
        logger.info(f"Model parameters saved to {path}")

    def load_model(self, path, device="cpu"):
        """Load the model parameters from the given path.

        Parameters
        ----------
        path : str
            Path to load the model parameters from.
        device : str, optional
            Device to map the model parameters, by default 'cpu'.
        """
        load_state_dict(self, path, device=device)
        logger.info(f"Model parameters loaded from {path}")

    def count_parameters(self):
        """Count the number of trainable parameters in the model.

        Returns
        -------
        int
            Total number of trainable parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_parameters(self):
        """Freeze the model parameters by setting `requires_grad` to False."""
        for param in self.parameters():
            param.requires_grad = False
        print("All model parameters have been frozen.")

    def unfreeze_parameters(self):
        """Unfreeze the model parameters by setting `requires_grad` to True."""
        for param in self.parameters():
            param.requires_grad = True
        print("All model parameters have been unfrozen.")

    def log_parameters(self, logger=None):
        """Log the hyperparameters and model parameters.

        Parameters
        ----------
        logger : logging.Logger, optional
            Logger instance to log the parameters, by default None.
        """
        if logger is None:
            logger = logging.getLogger(__name__)
        logger.info("Hyperparameters:")
        for key, value in vars(self.hparams).items():
            logger.info(f"  {key}: {value}")
        logger.info(f"Total number of trainable parameters: {self.count_parameters()}")

    def parameter_count(self):
        """Get a dictionary of parameter counts for each layer in the model.

        Returns
        -------
        dict
            Dictionary where keys are layer names and values are parameter counts.
        """
        param_count = {}
        for name, param in self.named_parameters():
            param_count[name] = param.numel()
        return param_count

    def get_device(self):
        """Get the device on which the model is located.

        Returns
        -------
        torch.device
            Device on which the model is located.
        """
        return next(self.parameters()).device

    def to_device(self, device):
        """Move the model to the specified device.

        Parameters
        ----------
        device : torch.device or str
            Device to move the model to.
        """
        self.to(device)
        print(f"Model moved to {device}")

    def print_summary(self):
        """Print a summary of the model, including the architecture and parameter counts."""
        print(self)
        print(f"\nTotal number of trainable parameters: {self.count_parameters()}")
        print("\nParameter counts by layer:")
        for name, count in self.parameter_count().items():
            print(f"  {name}: {count}")

    def initialize_pooling_layers(self, config, n_inputs, hidden_size=None):
        """Initializes the layers needed for learnable pooling methods based on self.hparams.pooling_method.

        Parameters
        ----------
        config : BaseModelConfig
            The model's configuration object.
        n_inputs : int
            Sequence length the pooling layers are sized for.
        hidden_size : int, optional
            Width of the sequence being pooled. Defaults to ``config.d_model``,
            which is correct for the transformer/Mamba-style architectures
            whose sequence width equals ``d_model``. Pass this explicitly for
            architectures whose pooled sequence has a different width (e.g.
            TabulaRNN pools its RNN output, sized to ``dim_feedforward``, not
            ``d_model``).
        """
        hidden_size = hidden_size if hidden_size is not None else getattr(config, "d_model", 128)

        if self.hparams.pooling_method == "learned_flatten":
            # Flattening + Linear layer
            self.learned_flatten_pooling = nn.Linear(n_inputs * hidden_size, hidden_size)

        elif self.hparams.pooling_method == "attention":
            # Attention-based pooling with learnable attention weights
            self.attention_weights = nn.Parameter(torch.randn(hidden_size))

        elif self.hparams.pooling_method == "gated":
            # Gated pooling with a learned gating layer
            self.gate_layer = nn.Linear(hidden_size, hidden_size)

        elif self.hparams.pooling_method == "rnn":
            # RNN-based pooling: Use a small RNN (e.g., LSTM)
            self.pooling_rnn = nn.LSTM(
                input_size=hidden_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
                bidirectional=False,
            )

        elif self.hparams.pooling_method == "conv":
            # Conv1D-based pooling with global max pooling
            self.conv1d_pooling = nn.Conv1d(
                in_channels=hidden_size,
                out_channels=hidden_size,
                kernel_size=3,  # or a configurable kernel size
                padding=1,  # ensures output has the same sequence length
            )

    def pool_sequence(self, out):
        """Pools the sequence dimension based on self.hparams.pooling_method.

        Parameters
        ----------
        out : Tensor
            Sequence of shape (batch_size, seq_len, hidden_size).

        Returns
        -------
        Tensor
            Pooled tensor of shape (batch_size, hidden_size).

        Notes
        -----
        Supported methods are ``"avg"``, ``"max"``, ``"sum"``, ``"last"``,
        ``"cls"``, and the learnable ``"learned_flatten"``, ``"attention"``,
        ``"gated"``, ``"rnn"`` (LSTM output at the last step), and ``"conv"``
        (1-D convolution followed by global max pooling).
        """

        if self.hparams.pooling_method == "avg":
            # Shape: (batch_size, ensemble_size, hidden_size) or (batch_size, hidden_size)
            return out.mean(dim=1)
        elif self.hparams.pooling_method == "max":
            return out.max(dim=1)[0]
        elif self.hparams.pooling_method == "sum":
            return out.sum(dim=1)
        elif self.hparams.pooling_method == "last":
            return out[:, -1, :]
        elif self.hparams.pooling_method == "cls":
            position = 0 if getattr(self.hparams, "cls_position", 0) == 0 else -1
            return out[:, position, :]
        elif self.hparams.pooling_method == "learned_flatten":
            # Flatten sequence and apply a learned linear layer
            batch_size, _, _ = out.shape
            # Shape: (batch_size, seq_len * hidden_size)
            out = out.reshape(batch_size, -1)
            # Shape: (batch_size, hidden_size)
            return self.learned_flatten_pooling(out)
        elif self.hparams.pooling_method == "attention":
            # Attention-based pooling
            # Shape: (batch_size, seq_len)
            attention_scores = torch.einsum("bsh,h->bs", out, self.attention_weights)
            # Shape: (batch_size, seq_len, 1)
            attention_weights = torch.softmax(attention_scores, dim=1).unsqueeze(-1)
            out = (out * attention_weights).sum(
                dim=1
            )  # Weighted sum across the sequence, Shape: (batch_size, hidden_size)
            return out
        elif self.hparams.pooling_method == "gated":
            # Gated pooling
            # Shape: (batch_size, seq_len, hidden_size)
            gates = torch.sigmoid(self.gate_layer(out))
            out = (out * gates).sum(dim=1)  # Shape: (batch_size, hidden_size)
            return out
        elif self.hparams.pooling_method == "rnn":
            # RNN-based pooling: summarize the sequence with the LSTM output
            # at the last step. Shape: (batch_size, hidden_size)
            out, _ = self.pooling_rnn(out)
            return out[:, -1, :]
        elif self.hparams.pooling_method == "conv":
            # Conv1D over the sequence followed by global max pooling
            # Shape: (batch_size, hidden_size, seq_len) -> (batch_size, hidden_size)
            out = self.conv1d_pooling(out.transpose(1, 2))
            return out.max(dim=2)[0]
        else:
            raise ValueError(f"Invalid pooling method: {self.hparams.pooling_method}")

    def encode(self, data, grad=False):
        """Produce contextualized embeddings for a batch of features.

        Runs the embedding layer followed by the model's contextualizing block
        (one of ``mamba``, ``rnn``, ``lstm``, or ``encoder``). Used for
        pretraining and feature extraction.

        Parameters
        ----------
        data : tuple
            Input tuple of tensors of num_features, cat_features, embeddings.
        grad : bool, optional (default=False)
            Whether to compute embeddings with gradients enabled. When
            ``False`` the forward pass runs under ``torch.no_grad()``.

        Returns
        -------
        Tensor
            The contextualized embeddings.

        Raises
        ------
        ValueError
            If the model has no embedding layer or does not generate
            contextualized embeddings.
        """
        if not hasattr(self, "embedding_layer"):
            raise ValueError("The model does not have an embedding layer")

        # Check if at least one of the contextualized embedding methods exists
        valid_layers = ["mamba", "rnn", "lstm", "encoder"]
        available_layer = next((attr for attr in valid_layers if hasattr(self, attr)), None)

        if not available_layer:
            raise ValueError("The model does not generate contextualized embeddings")

        # Get the actual layer and call it
        if not grad:
            with torch.no_grad():
                # Get the actual layer and call it
                x = self.embedding_layer(*data)  # type: ignore[reportCallIssue]

                if getattr(self.hparams, "shuffle_embeddings", False):
                    x = x[:, self.perm, :]

                layer = getattr(self, available_layer)
                if available_layer == "rnn":
                    embeddings, _ = layer(x)  # type: ignore[reportCallIssue]
                else:
                    embeddings = layer(x)  # type: ignore[reportCallIssue]
        else:
            x = self.embedding_layer(*data)  # type: ignore[reportCallIssue]

            if getattr(self.hparams, "shuffle_embeddings", False):
                x = x[:, self.perm, :]

            layer = getattr(self, available_layer)
            if available_layer == "rnn":
                embeddings, _ = layer(x)  # type: ignore[reportCallIssue]
            else:
                embeddings = layer(x)  # type: ignore[reportCallIssue]
        return embeddings

    def embedding_parameters(self):
        """Returns only embedding parameters for pretraining."""
        return (p for name, p in self.named_parameters() if "embedding" in name)

    def encode_features(self, num_features, cat_features, embeddings):
        """Encodes features using embeddings, returning their representations."""
        return self.forward(num_features, cat_features, embeddings, output_embeddings=True)

    def get_embedding_state_dict(self):
        """Returns only the state dict of the embeddings."""
        return {k: v for k, v in self.state_dict().items() if "embedding" in k}

    def load_embedding_state_dict(self, state_dict):
        """Loads pretrained embeddings into the model."""
        self.load_state_dict(state_dict, strict=False)
