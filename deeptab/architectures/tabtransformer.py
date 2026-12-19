import torch
import torch.nn as nn

from deeptab.core import BaseModel
from deeptab.core.exceptions import architecture_requirement_error
from deeptab.nn.blocks.common import EmbeddingLayer
from deeptab.nn.blocks.mlp import MLPhead
from deeptab.nn.blocks.transformer import CustomTransformerEncoderLayer
from deeptab.nn.normalization import get_normalization_layer

from ..configs.models.tabtransformer_config import TabTransformerConfig


class TabTransformer(BaseModel):
    """A PyTorch model for tasks utilizing the Transformer architecture and various normalization techniques.

    Parameters
    ----------
    feature_information : tuple
        A tuple containing feature information for numerical, categorical, and
        embedding features.
    num_classes : int, optional
        Number of output classes (default is 1).
    config : TabTransformerConfig, optional
        Configuration object containing default hyperparameters for the model (default is TabTransformerConfig()).
    **kwargs : dict
        Additional keyword arguments.

    Attributes
    ----------
    lr : float
        Learning rate.
    lr_patience : int
        Patience for learning rate scheduler.
    weight_decay : float
        Weight decay for optimizer.
    lr_factor : float
        Factor by which the learning rate will be reduced.
    pooling_method : str
        Method to pool the features.
    embedding_activation : callable
        Activation function for embeddings.
    encoder: callable
        stack of N encoder layers
    norm_f : nn.Module
        Normalization layer.
    num_embeddings : nn.ModuleList
        Module list for numerical feature embeddings.
    cat_embeddings : nn.ModuleList
        Module list for categorical feature embeddings.
    tabular_head : MLPhead
        Multi-layer perceptron head for tabular data.
    cls_token : nn.Parameter
        Class token parameter.
    embedding_norm : nn.Module, optional
        Layer normalization applied after embedding if specified.
    num_norm : nn.LayerNorm
        Normalization of the numerical inputs, across the inputs of one row.
    scalar_numerical_passthrough : torch.Tensor
        Scalar buffer holding ``1.0`` or ``0.0``, present only when the model
        has exactly one numerical input. See Notes.

    Notes
    -----
    ``num_norm`` normalizes each row across its numerical inputs. A single
    scalar input has nothing to be normalized against: layer normalization
    maps it to the layer's bias, whatever its value, which removes the
    feature from the model. A model with exactly one numerical input
    therefore applies only the scale and shift of ``num_norm`` to it.

    ``scalar_numerical_passthrough`` records that choice in the weights.
    Weights of a whole model saved before the buffer existed belong to a model
    that was trained with the feature removed; loading them sets the buffer to
    ``0.0`` and the model computes what it was trained to compute. Loading a
    part of a model, such as pretrained embeddings with ``strict=False``,
    leaves the buffer as it is. The buffer is a float so that callbacks which
    average the buffers of a model, such as Lightning's ``WeightAveraging``,
    can process it.
    """

    def __init__(
        self,
        feature_information: tuple,  # Expecting (num_feature_info, cat_feature_info, embedding_feature_info)
        num_classes=1,
        config: TabTransformerConfig = TabTransformerConfig(),  # noqa: B008
        **kwargs,
    ):
        super().__init__(config=config, **kwargs)
        self.save_hyperparameters(ignore=["feature_information"])
        num_feature_info, cat_feature_info, emb_feature_info = feature_information
        if cat_feature_info == {}:
            raise architecture_requirement_error(
                "TabTransformer",
                "requires at least one categorical feature column, but the dataset contains only numerical features.",
                "Use a model suited for purely numerical data, such as "
                "MambularClassifier, FTTransformerClassifier, ResNetClassifier, or MLPClassifier.",
            )

        self.returns_ensemble = False

        # embedding layer
        self.embedding_layer = EmbeddingLayer(
            *({}, cat_feature_info, emb_feature_info),
            config=config,
        )

        # transformer encoder
        self.norm_f = get_normalization_layer(config)
        encoder_layer = CustomTransformerEncoderLayer(config=config)
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.hparams.n_layers,
            norm=self.norm_f,
            enable_nested_tensor=False,
        )

        mlp_input_dim = 0
        for feature_name, info in num_feature_info.items():
            mlp_input_dim += info["dimension"]
        num_input_dim = mlp_input_dim  # save before adding d_model
        mlp_input_dim += self.hparams.d_model

        self.num_norm = nn.LayerNorm(num_input_dim)
        # One scalar cannot be normalized across itself: LayerNorm would map it
        # to its bias and the feature would never reach the head. The buffer is
        # saved with the weights, so weights from before it existed stay apart.
        if num_input_dim == 1:
            self.register_buffer("scalar_numerical_passthrough", torch.ones(()))

        self.tabular_head = MLPhead(
            input_dim=mlp_input_dim,
            config=config,
            output_dim=num_classes,
        )

        # pooling
        # Only cat/embedding features (plus the CLS token, if enabled) pass
        # through the encoder whose output gets pooled (numerical features are
        # concatenated in separately), so n_inputs excludes num_feature_info.
        n_inputs = self.embedding_layer.n_tokens
        self.initialize_pooling_layers(config=config, n_inputs=n_inputs, hidden_size=self.hparams.d_model)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load weights saved before ``scalar_numerical_passthrough`` existed.

        Such weights have no entry for the buffer. They were trained with the
        single numerical input normalized to a constant, so the buffer is set
        to ``0.0`` for them and the model keeps computing that. They are
        recognized by the weights of ``num_norm``: a state dict without them
        holds only a part of a model and says nothing about the numerical
        path, so the buffer keeps its value.
        """
        key = f"{prefix}scalar_numerical_passthrough"
        saved_before_the_buffer = key not in state_dict and f"{prefix}num_norm.weight" in state_dict
        if hasattr(self, "scalar_numerical_passthrough") and saved_before_the_buffer:
            state_dict[key] = torch.zeros(())
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, *data):
        """Defines the forward pass of the model.

        Parameters
        ----------
        data : tuple
            Input tuple of tensors of num_features, cat_features, embeddings.

        Returns
        -------
        Tensor
            The output predictions of the model.
        """
        num_features, cat_features, emb_features = data
        cat_embeddings = self.embedding_layer(*(None, cat_features, emb_features))

        x = self.encoder(cat_embeddings)

        x = self.pool_sequence(x)

        if num_features:
            numerical = torch.cat(num_features, dim=1)
            if bool(getattr(self, "scalar_numerical_passthrough", False)):
                numerical = numerical * self.num_norm.weight + self.num_norm.bias
            else:
                numerical = self.num_norm(numerical)
            x = torch.cat((x, numerical), dim=1)
        preds = self.tabular_head(x)

        return preds
