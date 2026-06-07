"""
GATSF: Generalized Additive Time Series Forecasting Model.

Transparent forecasting model based on GATSM architecture.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, List, Optional, Tuple
import numpy as np

from ._base import BaseForecastModel
from ._nbm import TimeNBM
from ._tcn import FeaturewiseTCN
from ._attention import FeaturewiseAttention
from ._pairwise import TemporalPairwise

__all__ = ['GATSF']


class FeatureEmbedding(nn.Module):
    """Feature-wise embedding layer."""

    def __init__(
        self,
        n_features: int,
        embed_dim: int = 16,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            for _ in range(n_features)
        ])

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [batch, seq_len, n_features]
        Returns:
            [batch, seq_len, n_features, embed_dim]
        """
        outputs = []
        for m, emb in enumerate(self.embeddings):
            feat = x[:, :, m:m+1]  # [B, T, 1]
            outputs.append(emb(feat))  # [B, T, E]
        return torch.stack(outputs, dim=2)  # [B, T, F, E]


class ForecastHead(nn.Module):
    """Forecasting output head."""

    def __init__(
        self,
        n_features: int,
        embed_dim: int,
        seq_len: int,
        pred_len: int,
        target_idx: Optional[int] = None
    ):
        super().__init__()

        self.n_features = n_features
        self.target_idx = target_idx
        self.pred_len = pred_len

        # Determine output features
        n_outputs = 1 if target_idx is not None else n_features

        # Temporal projection
        self.temporal_proj = nn.Linear(seq_len, pred_len)

        # Feature projection
        self.feature_proj = nn.Linear(n_features * embed_dim, n_outputs)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [batch, seq_len, n_features, embed_dim]
        Returns:
            [batch, pred_len, n_outputs]
        """
        batch, seq_len, n_features, embed_dim = x.shape

        # Flatten features: [B, T, F*E]
        x = x.reshape(batch, seq_len, -1)

        # Project to output features: [B, T, n_outputs]
        x = self.feature_proj(x)

        # Project to prediction length: [B, pred_len, n_outputs]
        x = x.transpose(1, 2)  # [B, n_outputs, T]
        x = self.temporal_proj(x)  # [B, n_outputs, pred_len]
        x = x.transpose(1, 2)  # [B, pred_len, n_outputs]

        return x


class GATSF(BaseForecastModel):
    """
    Generalized Additive Time Series Forecasting Model.

    Transparent forecasting with decomposable predictions:
    - Feature-wise contributions via NBM
    - Temporal patterns via TCN + Attention
    - Feature interactions via Pairwise

    Args:
        n_features: Number of input features
        seq_len: Input sequence length
        pred_len: Prediction horizon
        target_idx: Target feature index (None = multivariate)
        use_tcn: Enable TCN for local temporal patterns
        use_attention: Enable attention for long-range dependencies
        use_pairwise: Enable pairwise feature interactions
        nbm_hidden_dims: NBM hidden dimensions
        nbm_n_bases: Number of basis functions
        embed_dim: Feature embedding dimension
        tcn_kernel_sizes: TCN kernel sizes
        attn_n_heads: Number of attention heads
        pairwise_n_pairs: Number of pairs (None = all)
        dropout: Dropout rate
        lr: Learning rate
        weight_decay: Weight decay
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        pred_len: int,
        target_idx: Optional[int] = None,
        use_tcn: bool = True,
        use_attention: bool = True,
        use_pairwise: bool = False,
        nbm_hidden_dims: List[int] = [128, 64],
        nbm_n_bases: int = 64,
        embed_dim: int = 16,
        tcn_kernel_sizes: List[int] = [3, 5, 7],
        tcn_n_layers: int = 2,
        attn_n_heads: int = 4,
        pairwise_n_pairs: Optional[int] = None,
        pairwise_hidden_dim: int = 32,
        dropout: float = 0.1,
        pairwise_lambda: float = 0.01,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        loss_type: str = 'mse'
    ):
        self.save_hyperparameters()

        super().__init__(
            n_features=n_features,
            seq_len=seq_len,
            pred_len=pred_len,
            target_idx=target_idx,
            lr=lr,
            weight_decay=weight_decay,
            loss_type=loss_type
        )

        self.use_tcn = use_tcn
        self.use_attention = use_attention
        self.use_pairwise = use_pairwise
        self.pairwise_lambda = pairwise_lambda
        self.embed_dim = embed_dim

        # Neural Basis Model
        self.nbm = TimeNBM(
            n_features=n_features,
            hidden_dims=nbm_hidden_dims,
            n_bases=nbm_n_bases,
            dropout=dropout
        )

        # Feature Embedding
        self.embedding = FeatureEmbedding(
            n_features=n_features,
            embed_dim=embed_dim,
            dropout=dropout
        )

        # Optional: TCN
        if use_tcn:
            self.tcn = FeaturewiseTCN(
                n_features=n_features,
                embed_dim=embed_dim,
                kernel_sizes=tcn_kernel_sizes,
                n_layers=tcn_n_layers,
                dropout=dropout
            )
        else:
            self.tcn = None

        # Optional: Attention
        if use_attention:
            self.attention = FeaturewiseAttention(
                n_features=n_features,
                embed_dim=embed_dim,
                n_heads=attn_n_heads,
                dropout=dropout,
                causal=True
            )
        else:
            self.attention = None

        # Optional: Pairwise
        if use_pairwise:
            self.pairwise = TemporalPairwise(
                n_features=n_features,
                embed_dim=embed_dim,
                hidden_dim=pairwise_hidden_dim,
                n_pairs=pairwise_n_pairs,
                dropout=dropout
            )
        else:
            self.pairwise = None

        # Forecast head
        self.forecast_head = ForecastHead(
            n_features=n_features,
            embed_dim=embed_dim,
            seq_len=seq_len,
            pred_len=pred_len,
            target_idx=target_idx
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: [batch, seq_len, n_features]

        Returns:
            predictions: [batch, pred_len, n_outputs]
        """
        # NBM transform
        x = self.nbm(x)  # [B, T, F]

        # Feature embedding
        x = self.embedding(x)  # [B, T, F, E]

        # TCN for local patterns
        if self.use_tcn:
            x = x + self.tcn(x)

        # Attention for long-range dependencies
        if self.use_attention:
            attn_out, _ = self.attention(x)
            x = x + attn_out

        # Pairwise interactions
        if self.use_pairwise:
            pair_out = self.pairwise(x)  # [B, T, E]
            # Broadcast to all features
            x = x + pair_out.unsqueeze(2)

        # Forecast
        output = self.forecast_head(x)

        return output

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)

        loss = self._compute_loss(y_hat, y)

        # Pairwise regularization
        if self.use_pairwise and self.pairwise_lambda > 0:
            loss = loss + self.pairwise_lambda * self.pairwise.l1_regularization()

        self.log('train_loss', loss, prog_bar=True)
        return loss

    def get_contributions(
        self,
        x: Tensor
    ) -> Dict[str, Tensor]:
        """
        Get feature contributions to predictions.

        Args:
            x: [batch, seq_len, n_features]

        Returns:
            Dict with contribution tensors
        """
        self.eval()

        with torch.no_grad():
            # Get intermediate representations
            nbm_out = self.nbm(x)
            emb_out = self.embedding(nbm_out)

            result = {
                'nbm_output': nbm_out,
                'embedded_output': emb_out
            }

            if self.use_attention:
                _, attn_weights = self.attention(emb_out, return_attention=True)
                result['attention_weights'] = attn_weights

            if self.use_pairwise:
                result['pairwise_contributions'] = self.pairwise.get_pair_contributions(emb_out)
                result['pairwise_importance'] = self.pairwise.get_pair_importance()

        return result

    def get_time_importance(self, x: Tensor) -> Tensor:
        """
        Get temporal importance weights.

        Args:
            x: [batch, seq_len, n_features]

        Returns:
            importance: [batch, seq_len, n_features]
        """
        if not self.use_attention:
            raise ValueError("Attention not enabled, cannot get time importance")

        self.eval()
        with torch.no_grad():
            nbm_out = self.nbm(x)
            emb_out = self.embedding(nbm_out)
            importance = self.attention.get_time_importance(emb_out)

        return importance
