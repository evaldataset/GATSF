"""
Feature-wise Attention for Forecasting.

Additive attention mechanism that operates independently per feature,
preserving interpretability through attention weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional

__all__ = ["FeaturewiseAttention", "VectorizedAttention"]


class FeaturewiseAttention(nn.Module):
    """
    Feature-wise Additive Attention.

    Applies causal additive attention independently per feature.
    Uses LeakyReLU(Q + K) scoring (Bahdanau-style) for stability.

    Args:
        n_features: Number of features
        embed_dim: Embedding dimension per feature
        n_heads: Number of attention heads
        dropout: Dropout rate
        causal: Whether to use causal masking
    """

    def __init__(
        self,
        n_features: int,
        embed_dim: int = 16,
        n_heads: int = 4,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()

        self.n_features = n_features
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.causal = causal

        # Per-feature, per-head Q, K projections
        self.q_proj = nn.ModuleList(
            [nn.Conv1d(embed_dim, n_heads, kernel_size=1) for _ in range(n_features)]
        )
        self.k_proj = nn.ModuleList(
            [nn.Conv1d(embed_dim, n_heads, kernel_size=1) for _ in range(n_features)]
        )

        # Value projection (feature-wise)
        self.v_proj = nn.Conv1d(
            n_features * embed_dim, n_features * embed_dim, kernel_size=1, groups=n_features
        )

        # Output projection
        self.out_proj = nn.Conv1d(
            n_features * embed_dim * n_heads,
            n_features * embed_dim,
            kernel_size=1,
            groups=n_features,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, return_attention: bool = False) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Args:
            x: [batch, seq_len, n_features, embed_dim]
            return_attention: Whether to return attention weights

        Returns:
            output: [batch, seq_len, n_features, embed_dim]
            attention: [batch, n_features, n_heads, seq_len, seq_len] (if requested)
        """
        batch, seq_len, n_features, embed_dim = x.shape

        # Compute attention per feature
        all_attn = []
        all_outputs = []

        for m in range(n_features):
            # Feature m: [B, T, E] -> [B, E, T]
            x_m = x[:, :, m, :].transpose(1, 2)

            # Q, K projections: [B, n_heads, T]
            q = self.q_proj[m](x_m)  # [B, H, T]
            k = self.k_proj[m](x_m)  # [B, H, T]

            # Additive attention scores: [B, H, T, T]
            # score[t, u] = LeakyReLU(q[t] + k[u])
            q = q.unsqueeze(-1)  # [B, H, T, 1]
            k = k.unsqueeze(-2)  # [B, H, 1, T]
            scores = F.leaky_relu(q + k, negative_slope=0.01)

            # Causal masking
            if self.causal:
                mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).triu(
                    diagonal=1
                )
                scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), -1e9)

            # Softmax over keys (dim=-1)
            attn = F.softmax(scores, dim=-1)
            attn = self.dropout(attn)

            all_attn.append(attn)

        # Stack attention weights: [B, F, H, T, T]
        attn_weights = torch.stack(all_attn, dim=1)

        # Apply attention to values
        # Reshape x for value projection: [B, F*E, T]
        x_flat = x.permute(0, 2, 3, 1).reshape(batch, -1, seq_len)
        v = self.v_proj(x_flat)  # [B, F*E, T]
        v = v.reshape(batch, n_features, embed_dim, seq_len)

        # Apply attention per feature per head
        outputs = []
        for m in range(n_features):
            v_m = v[:, m, :, :]  # [B, E, T]
            attn_m = attn_weights[:, m, :, :, :]  # [B, H, T, T]

            # Weighted sum over keys for each head
            # [B, H, T, T] @ [B, 1, T, E] -> [B, H, T, E]
            v_m_expanded = v_m.transpose(1, 2).unsqueeze(1)  # [B, 1, T, E]
            out_m = torch.matmul(attn_m, v_m_expanded)  # [B, H, T, E]
            outputs.append(out_m)

        # Stack and reshape: [B, F, H, T, E] -> [B, F*E*H, T]
        output = torch.stack(outputs, dim=1)  # [B, F, H, T, E]
        output = output.permute(0, 1, 4, 2, 3).reshape(batch, -1, seq_len)

        # Output projection: [B, F*E, T]
        output = self.out_proj(output)

        # Reshape to [B, T, F, E]
        output = output.reshape(batch, n_features, embed_dim, seq_len)
        output = output.permute(0, 3, 1, 2)

        if return_attention:
            return output, attn_weights
        return output, None

    def get_time_importance(self, x: Tensor) -> Tensor:
        """
        Get temporal importance weights.

        Args:
            x: [batch, seq_len, n_features, embed_dim]

        Returns:
            importance: [batch, seq_len, n_features] - importance of each timestep
        """
        _, attn_weights = self(x, return_attention=True)
        # Average over heads and query positions
        # attn_weights: [B, F, H, T_q, T_k]
        importance = attn_weights.mean(dim=[2, 3])  # [B, F, T]
        return importance.transpose(1, 2)  # [B, T, F]


class VectorizedAttention(nn.Module):
    """
    Vectorized Feature-wise Additive Attention.

    Optimized implementation without per-feature loops.
    Uses batched operations for 2-3x speedup over FeaturewiseAttention.

    Maintains same interpretability guarantees:
    - Additive attention (Q + K, not Q @ K.T)
    - Per-feature independence
    - Extractable attention weights
    """

    def __init__(
        self,
        n_features: int,
        embed_dim: int = 16,
        n_heads: int = 4,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()

        self.n_features = n_features
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.causal = causal

        self.qk_proj = nn.Conv1d(
            n_features * embed_dim, n_features * n_heads * 2, kernel_size=1, groups=n_features
        )

        self.v_proj = nn.Conv1d(
            n_features * embed_dim, n_features * embed_dim, kernel_size=1, groups=n_features
        )

        self.out_proj = nn.Conv1d(
            n_features * embed_dim * n_heads,
            n_features * embed_dim,
            kernel_size=1,
            groups=n_features,
        )

        self.dropout = nn.Dropout(dropout)
        self._causal_mask: Optional[Tensor] = None

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> Tensor:
        if self._causal_mask is None or self._causal_mask.size(0) != seq_len:
            self._causal_mask = torch.ones(seq_len, seq_len, device=device, dtype=torch.bool).triu(
                diagonal=1
            )
        return self._causal_mask.to(device)

    def forward(self, x: Tensor, return_attention: bool = False) -> Tuple[Tensor, Optional[Tensor]]:
        batch, seq_len, n_features, embed_dim = x.shape

        x_flat = x.permute(0, 2, 3, 1).reshape(batch, n_features * embed_dim, seq_len)

        qk = self.qk_proj(x_flat)
        qk = qk.reshape(batch, n_features, self.n_heads * 2, seq_len)
        q, k = qk[:, :, : self.n_heads, :], qk[:, :, self.n_heads :, :]

        q = q.unsqueeze(-1)
        k = k.unsqueeze(-2)
        scores = F.leaky_relu(q + k, negative_slope=0.01)

        if self.causal:
            mask = self._get_causal_mask(seq_len, x.device)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0).unsqueeze(0), -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        v = self.v_proj(x_flat)
        v = v.reshape(batch, n_features, embed_dim, seq_len)
        v = v.permute(0, 1, 3, 2).unsqueeze(2)

        output = torch.matmul(attn_weights, v)
        output = output.permute(0, 1, 4, 2, 3).reshape(batch, -1, seq_len)

        output = self.out_proj(output)
        output = output.reshape(batch, n_features, embed_dim, seq_len)
        output = output.permute(0, 3, 1, 2)

        if return_attention:
            return output, attn_weights
        return output, None

    def get_time_importance(self, x: Tensor) -> Tensor:
        _, attn_weights = self(x, return_attention=True)
        importance = attn_weights.mean(dim=[2, 3])
        return importance.transpose(1, 2)
