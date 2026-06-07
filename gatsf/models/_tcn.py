"""
Feature-wise Temporal Convolutional Network for Forecasting.

Each feature has independent convolution kernels to preserve interpretability.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import List

__all__ = ['FeaturewiseTCN']


class CausalConv1d(nn.Module):
    """Causal convolution with proper padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1
    ):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.padding,
            groups=groups
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        # Remove future values (causal)
        if self.padding > 0:
            x = x[:, :, :-self.padding]
        return x


class TCNBlock(nn.Module):
    """Single TCN block with residual connection."""

    def __init__(
        self,
        n_features: int,
        embed_dim: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1
    ):
        super().__init__()

        channels = n_features * embed_dim

        self.conv1 = CausalConv1d(
            channels, channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=n_features  # Feature-wise
        )
        self.conv2 = CausalConv1d(
            channels, channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=n_features
        )

        self.norm1 = nn.GroupNorm(n_features, channels)
        self.norm2 = nn.GroupNorm(n_features, channels)

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [batch, n_features * embed_dim, seq_len]
        Returns:
            [batch, n_features * embed_dim, seq_len]
        """
        residual = x

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.conv2(x)
        x = self.norm2(x)
        x = self.activation(x)
        x = self.dropout(x)

        return x + residual


class FeaturewiseTCN(nn.Module):
    """
    Feature-wise Temporal Convolutional Network.

    Applies causal convolutions independently per feature using grouped convolutions.
    Supports multi-scale temporal patterns with different kernel sizes.

    Args:
        n_features: Number of features
        embed_dim: Embedding dimension per feature
        kernel_sizes: List of kernel sizes for multi-scale
        n_layers: Number of TCN layers per scale
        dropout: Dropout rate
    """

    def __init__(
        self,
        n_features: int,
        embed_dim: int = 16,
        kernel_sizes: List[int] = [3, 5, 7],
        n_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()

        self.n_features = n_features
        self.embed_dim = embed_dim
        self.kernel_sizes = kernel_sizes
        self.n_layers = n_layers

        # Multi-scale TCN blocks - organized by scale
        self.scale_blocks = nn.ModuleList()
        for kernel_size in kernel_sizes:
            scale_layers = nn.ModuleList()
            for layer in range(n_layers):
                dilation = 2 ** layer
                scale_layers.append(
                    TCNBlock(
                        n_features=n_features,
                        embed_dim=embed_dim,
                        kernel_size=kernel_size,
                        dilation=dilation,
                        dropout=dropout
                    )
                )
            self.scale_blocks.append(scale_layers)

        # Combine multi-scale outputs
        n_scales = len(kernel_sizes)
        if n_scales > 1:
            self.combine = nn.Conv1d(
                n_features * embed_dim * n_scales,
                n_features * embed_dim,
                kernel_size=1,
                groups=n_features
            )
        else:
            self.combine = None

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [batch, seq_len, n_features, embed_dim]
        Returns:
            [batch, seq_len, n_features, embed_dim]
        """
        batch, seq_len, n_features, embed_dim = x.shape

        # Reshape for convolution: [B, F*E, T]
        x = x.permute(0, 2, 3, 1).reshape(batch, -1, seq_len)

        # Process each scale independently and collect final outputs
        scale_outputs = []
        for scale_layers in self.scale_blocks:
            scale_x = x
            for block in scale_layers:
                scale_x = block(scale_x)
            scale_outputs.append(scale_x)

        # Combine multi-scale outputs
        if len(scale_outputs) > 1:
            combined = torch.cat(scale_outputs, dim=1)
            combined = self.combine(combined)
        else:
            combined = scale_outputs[0]

        # Reshape back: [B, T, F, E]
        x = combined.reshape(batch, n_features, embed_dim, seq_len)
        x = x.permute(0, 3, 1, 2)

        return x
