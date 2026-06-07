"""
Time-Sharing Neural Basis Model for Forecasting.

Adapted from GATSM's TimeNBM with modifications for forecasting tasks.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import List

__all__ = ['TimeNBM']


class TimeNBM(nn.Module):
    """
    Time-Sharing Neural Basis Model.

    Transforms each feature at each timestep independently using shared basis functions.
    Preserves feature-wise interpretability for forecasting.

    Architecture:
        x_{t,m} -> Basis h_b(x_{t,m}) -> Projection w_{m,b} -> output_{t,m}

    Args:
        n_features: Number of input features
        hidden_dims: Hidden layer dimensions
        n_bases: Number of basis functions
        batchnorm: Use batch normalization
        dropout: Dropout rate
    """

    def __init__(
        self,
        n_features: int,
        hidden_dims: List[int] = [128, 64],
        n_bases: int = 64,
        batchnorm: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()

        self.n_features = n_features
        self.n_bases = n_bases

        # Shared basis network using Conv2d (efficient for [B, 1, T, F] input)
        dims = [1] + hidden_dims + [n_bases]
        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Conv2d(in_dim, out_dim, kernel_size=1))
            if batchnorm:
                layers.append(nn.BatchNorm2d(out_dim))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.ELU())

        self.basis_net = nn.Sequential(*layers)

        # Feature-specific projection (grouped convolution)
        self.feature_proj = nn.Conv1d(
            in_channels=n_features * n_bases,
            out_channels=n_features,
            kernel_size=1,
            groups=n_features
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor [batch_size, seq_len, n_features]

        Returns:
            Transformed tensor [batch_size, seq_len, n_features]
        """
        # Add channel dimension: [B, 1, T, F]
        x = x.unsqueeze(1)

        # Apply basis functions: [B, n_bases, T, F]
        x = self.basis_net(x)

        # Reshape for feature projection: [B, F*n_bases, T]
        x = x.permute(0, 3, 1, 2).flatten(start_dim=1, end_dim=2)

        # Feature-specific projection: [B, F, T]
        x = self.feature_proj(x)

        # Return to [B, T, F]
        x = x.transpose(2, 1)

        return x

    def get_shape_functions(
        self,
        x: Tensor,
        feature_idx: int,
        time_idx: int = -1,
        n_points: int = 100
    ) -> tuple:
        """
        Extract shape function for a specific feature at a specific time.

        Args:
            x: Sample input [batch_size, seq_len, n_features]
            feature_idx: Feature index
            time_idx: Time index (-1 for last)
            n_points: Number of points for shape function

        Returns:
            (x_values, y_values) for plotting
        """
        self.eval()

        # Get feature values at time_idx
        feat_vals = x[:, time_idx, feature_idx]
        x_min, x_max = feat_vals.min().item(), feat_vals.max().item()
        x_range = torch.linspace(x_min, x_max, n_points).to(x.device)

        # Create synthetic input varying only target feature
        x_sample = x[0:1].clone().expand(n_points, -1, -1).clone()
        x_sample[:, time_idx, feature_idx] = x_range

        with torch.no_grad():
            y_out = self(x_sample)[:, time_idx, feature_idx]

        return x_range.cpu().numpy(), y_out.cpu().numpy()
