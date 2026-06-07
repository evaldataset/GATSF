"""
Temporal Pairwise Interactions for Forecasting.

GA²M-style pairwise interactions adapted for time series forecasting.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, Tuple, Optional, List
import itertools

__all__ = ["TemporalPairwise", "VectorizedPairwise"]


class TemporalPairwise(nn.Module):
    """
    Temporal Pairwise Feature Interactions.

    Models interactions between feature pairs over time.
    Each pair (i, j) has a dedicated network for interpretable interactions.

    Args:
        n_features: Number of features
        embed_dim: Embedding dimension per feature
        hidden_dim: Hidden dimension for pair networks
        n_pairs: Maximum number of pairs (None = all)
        dropout: Dropout rate
    """

    def __init__(
        self,
        n_features: int,
        embed_dim: int = 16,
        hidden_dim: int = 32,
        n_pairs: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.n_features = n_features
        self.embed_dim = embed_dim

        # Generate all pairs
        all_pairs = list(itertools.combinations(range(n_features), 2))
        total_pairs = len(all_pairs)

        if n_pairs is not None:
            self.n_pairs = min(n_pairs, total_pairs)
        else:
            self.n_pairs = total_pairs

        # Store pair indices
        self.register_buffer("pair_indices", torch.tensor(all_pairs[: self.n_pairs]))

        # Pair interaction networks (process concatenated embeddings)
        self.pair_networks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim * 2, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, embed_dim),
                )
                for _ in range(self.n_pairs)
            ]
        )

        # Learnable importance weights
        self.pair_importance = nn.Parameter(torch.zeros(self.n_pairs))

        # Output projection
        self.output_proj = nn.Linear(self.n_pairs * embed_dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        """
        Compute pairwise interactions.

        Args:
            x: [batch, seq_len, n_features, embed_dim]

        Returns:
            interaction_output: [batch, seq_len, embed_dim]
        """
        batch, seq_len, n_features, embed_dim = x.shape

        # Compute each pair's interaction
        pair_outputs = []
        for idx, (i, j) in enumerate(self.pair_indices.tolist()):
            # Concatenate pair embeddings: [B, T, 2*E]
            pair_input = torch.cat([x[:, :, i, :], x[:, :, j, :]], dim=-1)

            # Process: [B, T, E]
            pair_out = self.pair_networks[idx](pair_input)
            pair_outputs.append(pair_out)

        # Stack: [B, T, n_pairs, E]
        pair_stack = torch.stack(pair_outputs, dim=2)

        # Apply importance weighting
        importance = torch.sigmoid(self.pair_importance)
        weighted = pair_stack * importance.view(1, 1, -1, 1)

        # Combine pairs: [B, T, n_pairs * E] -> [B, T, E]
        combined = weighted.reshape(batch, seq_len, -1)
        output = self.output_proj(combined)

        return output

    def get_pair_contributions(self, x: Tensor) -> Dict[Tuple[int, int], Tensor]:
        """
        Get individual contribution of each pair over time.

        Args:
            x: [batch, seq_len, n_features, embed_dim]

        Returns:
            Dict[(i, j) -> contribution [batch, seq_len, embed_dim]]
        """
        self.eval()
        importance = torch.sigmoid(self.pair_importance).detach()

        contributions = {}
        with torch.no_grad():
            for idx, (i, j) in enumerate(self.pair_indices.tolist()):
                pair_input = torch.cat([x[:, :, i, :], x[:, :, j, :]], dim=-1)
                pair_out = self.pair_networks[idx](pair_input)
                contributions[(i, j)] = pair_out * importance[idx]

        return contributions

    def get_pair_importance(self) -> Dict[Tuple[int, int], float]:
        """Get importance weight for each feature pair."""
        importance = torch.sigmoid(self.pair_importance).detach().cpu().numpy()
        return {
            (i, j): float(importance[idx]) for idx, (i, j) in enumerate(self.pair_indices.tolist())
        }

    def l1_regularization(self) -> Tensor:
        """L1 regularization on importance weights."""
        return torch.abs(torch.sigmoid(self.pair_importance)).sum()


class VectorizedPairwise(nn.Module):
    """
    Vectorized GA²M Pairwise Interactions with Independent Per-Pair Parameters.

    Each pair (i,j) has its OWN network weights (W1, b1, W2, b2), maintaining
    the strict GA²M guarantee that f_ij is a distinct learned function.

    Uses batched einsum operations for vectorization WITHOUT weight sharing.
    """

    def __init__(
        self,
        n_features: int,
        embed_dim: int = 16,
        hidden_dim: int = 32,
        n_pairs: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.n_features = n_features
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        all_pairs = list(itertools.combinations(range(n_features), 2))
        total_pairs = len(all_pairs)

        if n_pairs is not None:
            self.n_pairs = min(n_pairs, total_pairs)
        else:
            self.n_pairs = total_pairs

        pair_list = all_pairs[: self.n_pairs]
        self.register_buffer("pair_indices", torch.tensor(pair_list))
        self.register_buffer("pair_i", torch.tensor([p[0] for p in pair_list]))
        self.register_buffer("pair_j", torch.tensor([p[1] for p in pair_list]))

        # Per-pair parameters (TRUE GA²M: each f_ij has independent weights)
        # Layer 1: [n_pairs, 2*embed_dim, hidden_dim]
        self.W1 = nn.Parameter(torch.randn(self.n_pairs, embed_dim * 2, hidden_dim) * 0.02)
        self.b1 = nn.Parameter(torch.zeros(self.n_pairs, hidden_dim))
        # Layer 2: [n_pairs, hidden_dim, embed_dim]
        self.W2 = nn.Parameter(torch.randn(self.n_pairs, hidden_dim, embed_dim) * 0.02)
        self.b2 = nn.Parameter(torch.zeros(self.n_pairs, embed_dim))

        self.dropout = nn.Dropout(dropout)
        self.pair_importance = nn.Parameter(torch.zeros(self.n_pairs))
        self.output_proj = nn.Linear(self.n_pairs * embed_dim, embed_dim)

    def _apply_per_pair_mlp(self, pair_input: Tensor) -> Tensor:
        """Apply per-pair MLP using batched einsum. Input: [B, T, P, 2E] -> [B, T, P, E]"""
        # Layer 1: einsum for batched matmul across pairs
        h = torch.einsum("btpi,pio->btpo", pair_input, self.W1) + self.b1
        h = nn.functional.gelu(h)
        h = self.dropout(h)
        # Layer 2
        out = torch.einsum("btph,pho->btpo", h, self.W2) + self.b2
        return out

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, n_features, embed_dim = x.shape

        x_i = x[:, :, self.pair_i, :]
        x_j = x[:, :, self.pair_j, :]
        pair_input = torch.cat([x_i, x_j], dim=-1)  # [B, T, P, 2E]

        pair_stack = self._apply_per_pair_mlp(pair_input)  # [B, T, P, E]

        importance = torch.sigmoid(self.pair_importance)
        weighted = pair_stack * importance.view(1, 1, -1, 1)

        combined = weighted.reshape(batch, seq_len, -1)
        return self.output_proj(combined)

    def get_pair_contributions(self, x: Tensor) -> Dict[Tuple[int, int], Tensor]:
        self.eval()
        batch, seq_len, n_features, embed_dim = x.shape
        importance = torch.sigmoid(self.pair_importance).detach()

        with torch.no_grad():
            x_i = x[:, :, self.pair_i, :]
            x_j = x[:, :, self.pair_j, :]
            pair_input = torch.cat([x_i, x_j], dim=-1)
            pair_stack = self._apply_per_pair_mlp(pair_input)

            contributions = {}
            for idx, (i, j) in enumerate(self.pair_indices.tolist()):
                contributions[(i, j)] = pair_stack[:, :, idx, :] * importance[idx]

        return contributions

    def get_pair_importance(self) -> Dict[Tuple[int, int], float]:
        importance = torch.sigmoid(self.pair_importance).detach().cpu().numpy()
        return {
            (i, j): float(importance[idx]) for idx, (i, j) in enumerate(self.pair_indices.tolist())
        }

    def l1_regularization(self) -> Tensor:
        return torch.abs(torch.sigmoid(self.pair_importance)).sum()
