"""
GATSF Improvement Modules.

Implements state-of-the-art techniques for time series forecasting:
- RevIN (Reversible Instance Normalization)
- Patching mechanism
- Channel Independence option
- Series Decomposition
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple

__all__ = [
    "RevIN",
    "SliceAdaptiveNorm",
    "PatchEmbedding",
    "SeriesDecomposition",
    "MovingAverage",
    "ChannelIndependence",
    "FrequencyWeightedLoss",
    "SparseLinear",
    "FrequencyBandProjector",
    "InterpretablePatcher",
    "InterpretableMoE",
]


class RevIN(nn.Module):
    """
    Reversible Instance Normalization.

    From: "Reversible Instance Normalization for Accurate Time-Series Forecasting
           against Distribution Shift" (ICLR 2022)

    Normalizes input and provides denormalization for output.
    Helps handle non-stationary time series by removing and restoring
    instance-specific statistics.

    Args:
        num_features: Number of features/channels
        eps: Small constant for numerical stability
        affine: Whether to use learnable affine parameters
        subtract_last: If True, subtract last value instead of mean
    """

    def __init__(
        self, num_features: int, eps: float = 1e-5, affine: bool = True, subtract_last: bool = False
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last

        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

        # Statistics storage (set during forward)
        self.mean: Optional[Tensor] = None
        self.stdev: Optional[Tensor] = None
        self.last: Optional[Tensor] = None

    def forward(self, x: Tensor, mode: str = "norm") -> Tensor:
        """
        Args:
            x: [batch, seq_len, n_features]
            mode: 'norm' for normalization, 'denorm' for denormalization

        Returns:
            Normalized or denormalized tensor
        """
        if mode == "norm":
            return self._normalize(x)
        elif mode == "denorm":
            return self._denormalize(x)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'norm' or 'denorm'.")

    def _normalize(self, x: Tensor) -> Tensor:
        """Normalize input and store statistics."""
        # Store last value for subtract_last mode
        self.last = x[:, -1:, :].detach()

        if self.subtract_last:
            # NLinear style: subtract last value
            self.mean = self.last
        else:
            # Standard: subtract mean
            self.mean = x.mean(dim=1, keepdim=True).detach()

        # Compute standard deviation
        self.stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()

        # Normalize
        x = (x - self.mean) / self.stdev

        # Apply affine transformation
        if self.affine:
            x = x * self.affine_weight + self.affine_bias

        return x

    def _denormalize(self, x: Tensor) -> Tensor:
        """Denormalize output using stored statistics."""
        if self.mean is None or self.stdev is None:
            raise RuntimeError("Must call forward with mode='norm' before 'denorm'")

        # Remove affine transformation
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps)

        # Denormalize
        x = x * self.stdev + self.mean

        return x


class SliceAdaptiveNorm(nn.Module):
    """
    Slice-level Adaptive Normalization (SAN).

    From: "SAN: Inducing Metrizability of GAN with Discriminative Normalized
           Linear Layer" adapted for time series (NeurIPS 2023 concept).

    Unlike RevIN which uses global statistics, SAN:
    1. Divides sequence into temporal slices
    2. Computes per-slice statistics
    3. Predicts future slice statistics for denormalization

    This handles non-stationary distribution shifts better than global normalization.

    Args:
        num_features: Number of features/channels
        seq_len: Input sequence length
        pred_len: Prediction length
        n_slices: Number of slices to divide the sequence
        eps: Small constant for numerical stability
    """

    def __init__(
        self, num_features: int, seq_len: int, pred_len: int, n_slices: int = 4, eps: float = 1e-5
    ):
        super().__init__()
        self.num_features = num_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_slices = n_slices
        self.eps = eps

        self.slice_len = seq_len // n_slices
        self.pred_slices = max(1, pred_len // self.slice_len)

        self.stat_predictor = nn.Linear(n_slices * 2, self.pred_slices * 2)

        self.slice_means: Optional[Tensor] = None
        self.slice_stds: Optional[Tensor] = None
        self.pred_means: Optional[Tensor] = None
        self.pred_stds: Optional[Tensor] = None

    def forward(self, x: Tensor, mode: str = "norm") -> Tensor:
        """
        Args:
            x: [batch, seq_len, n_features] for norm, [batch, pred_len, n_features] for denorm
            mode: 'norm' for normalization, 'denorm' for denormalization

        Returns:
            Normalized or denormalized tensor
        """
        if mode == "norm":
            return self._normalize(x)
        elif mode == "denorm":
            return self._denormalize(x)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'norm' or 'denorm'.")

    def _normalize(self, x: Tensor) -> Tensor:
        """Normalize input using slice-level statistics and predict future statistics."""
        B, T, n_feats = x.shape

        actual_slices = min(self.n_slices, T // max(1, T // self.n_slices))
        slice_len = T // actual_slices

        x_sliced = x[:, : actual_slices * slice_len, :].reshape(
            B, actual_slices, slice_len, n_feats
        )

        self.slice_means = x_sliced.mean(dim=2).detach()
        self.slice_stds = (x_sliced.std(dim=2) + self.eps).detach()

        x_norm = x.clone()
        for i in range(actual_slices):
            start_idx = i * slice_len
            end_idx = (i + 1) * slice_len
            x_norm[:, start_idx:end_idx, :] = (
                x[:, start_idx:end_idx, :] - self.slice_means[:, i : i + 1, :]
            ) / self.slice_stds[:, i : i + 1, :]

        if T > actual_slices * slice_len:
            last_mean = self.slice_means[:, -1:, :]
            last_std = self.slice_stds[:, -1:, :]
            x_norm[:, actual_slices * slice_len :, :] = (
                x[:, actual_slices * slice_len :, :] - last_mean
            ) / last_std

        stats_input = torch.cat(
            [self.slice_means.mean(dim=-1), self.slice_stds.mean(dim=-1)], dim=-1
        )

        pred_stats = self.stat_predictor(stats_input)
        self.pred_means = pred_stats[:, : self.pred_slices].unsqueeze(-1).expand(-1, -1, n_feats)
        self.pred_stds = (
            F.softplus(pred_stats[:, self.pred_slices :]).unsqueeze(-1).expand(-1, -1, n_feats)
            + self.eps
        )

        return x_norm

    def _denormalize(self, x: Tensor) -> Tensor:
        """Denormalize output using predicted future statistics."""
        if self.pred_means is None or self.pred_stds is None:
            raise RuntimeError("Must call forward with mode='norm' before 'denorm'")

        B, T, n_feats = x.shape
        x_denorm = x.clone()

        slice_len = max(1, T // self.pred_slices)

        for i in range(self.pred_slices):
            start_idx = i * slice_len
            end_idx = min((i + 1) * slice_len, T)
            if start_idx >= T:
                break
            x_denorm[:, start_idx:end_idx, :] = (
                x[:, start_idx:end_idx, :] * self.pred_stds[:, i : i + 1, :]
                + self.pred_means[:, i : i + 1, :]
            )

        if self.pred_slices * slice_len < T:
            last_mean = self.pred_means[:, -1:, :]
            last_std = self.pred_stds[:, -1:, :]
            x_denorm[:, self.pred_slices * slice_len :, :] = (
                x[:, self.pred_slices * slice_len :, :] * last_std + last_mean
            )

        return x_denorm

    def get_slice_statistics(self) -> dict:
        """Return slice statistics for interpretability."""
        return {
            "input_slice_means": self.slice_means,
            "input_slice_stds": self.slice_stds,
            "predicted_means": self.pred_means,
            "predicted_stds": self.pred_stds,
        }


class MovingAverage(nn.Module):
    """
    Moving average for series decomposition.

    Args:
        kernel_size: Size of moving average kernel
    """

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        padding = kernel_size // 2
        self.avg = nn.AvgPool1d(kernel_size, stride=1, padding=padding)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [batch, seq_len, n_features]
        Returns:
            Smoothed tensor [batch, seq_len, n_features]
        """
        # AvgPool1d expects [B, C, L]
        front = x[:, :1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x_padded = torch.cat([front, x, end], dim=1)

        x_t = x_padded.transpose(1, 2)  # [B, F, T]
        x_avg = self.avg(x_t)  # [B, F, T]
        x_avg = x_avg.transpose(1, 2)  # [B, T, F]

        return x_avg[:, : x.size(1), :]


class SeriesDecomposition(nn.Module):
    """
    Series decomposition block from DLinear/Autoformer.

    Decomposes time series into trend and seasonal components
    using moving average.

    Args:
        kernel_size: Size of moving average kernel for trend extraction
    """

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: [batch, seq_len, n_features]

        Returns:
            seasonal: Seasonal component [batch, seq_len, n_features]
            trend: Trend component [batch, seq_len, n_features]
        """
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class PatchEmbedding(nn.Module):
    """
    Patch embedding for time series.

    From PatchTST: "A Time Series is Worth 64 Words"

    Divides time series into patches and embeds them,
    similar to Vision Transformer's patch embedding.

    Args:
        seq_len: Input sequence length
        patch_len: Length of each patch
        stride: Stride between patches
        embed_dim: Output embedding dimension
        dropout: Dropout rate
        padding_patch: Whether to pad for additional patch
    """

    def __init__(
        self,
        seq_len: int,
        patch_len: int = 16,
        stride: int = 8,
        embed_dim: int = 16,
        dropout: float = 0.1,
        padding_patch: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.embed_dim = embed_dim
        self.padding_patch = padding_patch

        # Calculate number of patches
        if padding_patch:
            self.pad_len = stride
            self.n_patches = (seq_len + self.pad_len - patch_len) // stride + 1
        else:
            self.pad_len = 0
            self.n_patches = (seq_len - patch_len) // stride + 1

        # Patch projection (per feature)
        self.value_embedding = nn.Linear(patch_len, embed_dim)

        # Position embedding for patches
        self.position_embedding = nn.Parameter(torch.randn(1, self.n_patches, embed_dim) * 0.02)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tuple[Tensor, int]:
        """
        Args:
            x: [batch, seq_len, n_features]

        Returns:
            patches: [batch, n_patches, n_features, embed_dim]
            n_patches: Number of patches
        """
        batch, seq_len, n_features = x.shape

        # Padding if needed
        if self.padding_patch:
            x = F.pad(x, (0, 0, 0, self.pad_len), mode="replicate")

        # Unfold to create patches: [B, n_patches, F, patch_len]
        x = x.unfold(1, self.patch_len, self.stride)  # [B, n_patches, F, patch_len]

        # Project patches to embedding dimension
        x = self.value_embedding(x)  # [B, n_patches, F, E]

        # Add position embedding (broadcast over features)
        x = x + self.position_embedding.unsqueeze(2)

        x = self.dropout(x)

        return x, self.n_patches

    def get_output_length(self) -> int:
        """Get the number of output patches."""
        return self.n_patches


class ChannelIndependence(nn.Module):
    """
    Channel Independence wrapper.

    Processes each channel/feature independently through a shared model.
    From PatchTST: treating each channel as a separate univariate series.

    Args:
        model: Model to apply to each channel
        n_features: Number of features/channels
    """

    def __init__(self, n_features: int):
        super().__init__()
        self.n_features = n_features

    def forward(self, x: Tensor, model: nn.Module) -> Tensor:
        """
        Args:
            x: [batch, seq_len, n_features]
            model: Model that processes [batch * n_features, seq_len, 1]

        Returns:
            [batch, pred_len, n_features]
        """
        batch, seq_len, n_features = x.shape

        # Reshape to process each channel independently
        # [B, T, F] -> [B*F, T, 1]
        x = x.transpose(1, 2)  # [B, F, T]
        x = x.reshape(batch * n_features, seq_len, 1)  # [B*F, T, 1]

        # Apply model
        out = model(x)  # [B*F, pred_len, 1]

        # Reshape back
        pred_len = out.size(1)
        out = out.reshape(batch, n_features, pred_len)  # [B, F, pred_len]
        out = out.transpose(1, 2)  # [B, pred_len, F]

        return out


class InstanceNorm(nn.Module):
    """
    Simple Instance Normalization for time series.

    Non-learnable version used in many forecasting models.

    Args:
        eps: Small constant for numerical stability
    """

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.mean: Optional[Tensor] = None
        self.stdev: Optional[Tensor] = None

    def forward(self, x: Tensor, mode: str = "norm") -> Tensor:
        """
        Args:
            x: [batch, seq_len, n_features]
            mode: 'norm' or 'denorm'
        """
        if mode == "norm":
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            return (x - self.mean) / self.stdev
        elif mode == "denorm":
            return x * self.stdev + self.mean
        else:
            raise ValueError(f"Unknown mode: {mode}")


class FlattenHead(nn.Module):
    """
    Flatten head for patch-based models.

    Converts patch embeddings to predictions.

    Args:
        n_features: Number of input features
        n_patches: Number of patches
        embed_dim: Embedding dimension
        pred_len: Prediction length
        head_dropout: Dropout rate
        individual: Whether to use individual heads per feature
    """

    def __init__(
        self,
        n_features: int,
        n_patches: int,
        embed_dim: int,
        pred_len: int,
        head_dropout: float = 0.0,
        individual: bool = False,
    ):
        super().__init__()
        self.individual = individual
        self.n_features = n_features

        flatten_dim = n_patches * embed_dim

        if individual:
            self.linears = nn.ModuleList(
                [nn.Linear(flatten_dim, pred_len) for _ in range(n_features)]
            )
        else:
            self.linear = nn.Linear(flatten_dim, pred_len)

        self.dropout = nn.Dropout(head_dropout)
        self.flatten = nn.Flatten(start_dim=-2)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [batch, n_patches, n_features, embed_dim]

        Returns:
            [batch, pred_len, n_features]
        """
        # [B, n_patches, F, E] -> [B, F, n_patches, E]
        x = x.transpose(1, 2)

        # Flatten: [B, F, n_patches * E]
        x = self.flatten(x)
        x = self.dropout(x)

        if self.individual:
            outputs = []
            for i, linear in enumerate(self.linears):
                outputs.append(linear(x[:, i, :]))
            x = torch.stack(outputs, dim=-1)  # [B, pred_len, F]
        else:
            x = self.linear(x)  # [B, F, pred_len]
            x = x.transpose(1, 2)  # [B, pred_len, F]

        return x


class FrequencyWeightedLoss(nn.Module):
    """
    Frequency-weighted loss emphasizing low-frequency (trend) components.
    Low frequencies get higher weight to improve trend prediction.
    """

    def __init__(self, low_weight: float = 1.5, high_weight: float = 0.5, freq_ratio: float = 0.3):
        super().__init__()
        self.low_weight = low_weight
        self.high_weight = high_weight
        self.freq_ratio = freq_ratio

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        pred_fft = torch.fft.rfft(pred, dim=1)
        target_fft = torch.fft.rfft(target, dim=1)

        n_freqs = pred_fft.shape[1]
        cutoff = int(n_freqs * self.freq_ratio)

        weights = torch.ones(n_freqs, device=pred.device)
        weights[:cutoff] = self.low_weight
        weights[cutoff:] = self.high_weight

        freq_loss = (torch.abs(pred_fft - target_fft) ** 2 * weights.view(1, -1, 1)).mean()
        time_loss = F.mse_loss(pred, target)

        return 0.7 * time_loss + 0.3 * freq_loss


class SparseLinear(nn.Module):
    """
    Linear layer with L1 regularization for interpretable sparse weights.
    Sparse weights reveal which timesteps are most important.
    """

    def __init__(self, in_features: int, out_features: int, l1_lambda: float = 0.01):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.l1_lambda = l1_lambda

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x)

    def get_l1_loss(self) -> Tensor:
        return self.l1_lambda * torch.abs(self.linear.weight).sum()

    def get_weight_sparsity(self) -> float:
        with torch.no_grad():
            w = self.linear.weight
            return float((torch.abs(w) < 0.01).sum() / w.numel())


class FrequencyBandProjector(nn.Module):
    """
    Decomposes input into learnable frequency bands and projects each separately.
    Each band has interpretable contribution to the final prediction.
    """

    def __init__(self, seq_len: int, pred_len: int, n_features: int, n_bands: int = 3):
        super().__init__()
        self.n_bands = n_bands
        self.seq_len = seq_len

        self.band_boundaries = nn.Parameter(torch.linspace(0.2, 0.8, n_bands - 1))
        self.band_projectors = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(n_bands)])
        self.band_importance = nn.Parameter(torch.ones(n_bands) / n_bands)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        batch, seq_len, n_feats = x.shape
        x_fft = torch.fft.rfft(x, dim=1)
        n_freqs = x_fft.shape[1]

        boundaries = torch.sigmoid(self.band_boundaries) * n_freqs
        boundaries = torch.cat(
            [torch.zeros(1, device=x.device), boundaries, torch.tensor([n_freqs], device=x.device)]
        )

        outputs = []
        for i in range(self.n_bands):
            mask = torch.zeros(n_freqs, device=x.device)
            low_idx = int(boundaries[i].item())
            high_idx = int(boundaries[i + 1].item())
            mask[low_idx:high_idx] = 1.0

            band_fft = x_fft * mask.view(1, -1, 1)
            band_signal = torch.fft.irfft(band_fft, n=seq_len, dim=1)
            band_out = self.band_projectors[i](band_signal.transpose(1, 2)).transpose(1, 2)
            outputs.append(band_out)

        weights = F.softmax(self.band_importance, dim=0)
        output = torch.zeros_like(outputs[0])
        for i in range(self.n_bands):
            output = output + weights[i] * outputs[i]

        return output, weights

    def get_band_importance(self) -> Tensor:
        return F.softmax(self.band_importance, dim=0).detach()


class InterpretablePatcher(nn.Module):
    """
    Extracts interpretable patch statistics (mean, std, slope, range).
    Each statistic has clear semantic meaning for explanation.
    """

    def __init__(
        self, seq_len: int, pred_len: int, n_features: int, patch_size: int = 16, stride: int = 8
    ):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.n_patches = (seq_len - patch_size) // stride + 1
        self.n_stats = 4

        self.stat_projector = nn.Linear(self.n_patches * self.n_stats, pred_len)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        batch, seq_len, n_feats = x.shape

        patches = x.unfold(dimension=1, size=self.patch_size, step=self.stride)

        patch_mean = patches.mean(dim=-1)
        patch_std = patches.std(dim=-1) + 1e-5
        patch_min = patches.min(dim=-1).values
        patch_max = patches.max(dim=-1).values

        stats = torch.stack([patch_mean, patch_std, patch_min, patch_max], dim=-1)
        stats_flat = stats.reshape(batch, n_feats, -1)

        output = self.stat_projector(stats_flat).transpose(1, 2)

        return output, stats

    def get_patch_statistics(self, x: Tensor) -> dict:
        _, stats = self.forward(x)
        return {
            "mean": stats[..., 0],
            "std": stats[..., 1],
            "min": stats[..., 2],
            "max": stats[..., 3],
        }


class InterpretableMoE(nn.Module):
    """
    Mixture of Experts with interpretable gating based on input statistics.
    Gate decisions explain which expert (pattern type) handles each sample.
    """

    def __init__(self, seq_len: int, pred_len: int, n_features: int, n_experts: int = 4):
        super().__init__()
        self.n_experts = n_experts

        self.experts = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(n_experts)])

        self.gate = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, n_experts),
        )

    def _extract_statistics(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=(1, 2))
        std = x.std(dim=(1, 2))

        t = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
        t = t - t.mean()
        x_mean = x.mean(dim=2)
        trend = (x_mean * t).sum(dim=1) / (t**2).sum()

        x_lag = torch.roll(x, shifts=1, dims=1)
        x_centered = x[:, 1:] - x[:, 1:].mean(dim=1, keepdim=True)
        x_lag_centered = x_lag[:, 1:] - x_lag[:, 1:].mean(dim=1, keepdim=True)
        autocorr = (x_centered * x_lag_centered).mean(dim=(1, 2))

        return torch.stack([mean, std, trend, autocorr], dim=1)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        batch, seq_len, n_feats = x.shape

        stats = self._extract_statistics(x)
        gate_logits = self.gate(stats)
        gate_weights = F.softmax(gate_logits, dim=-1)

        expert_outputs = []
        for expert in self.experts:
            out = expert(x.transpose(1, 2)).transpose(1, 2)
            expert_outputs.append(out)

        output = sum(
            gate_weights[:, i : i + 1, None] * expert_outputs[i] for i in range(self.n_experts)
        )

        return output, gate_weights

    def get_expert_assignments(self, x: Tensor) -> Tensor:
        stats = self._extract_statistics(x)
        gate_logits = self.gate(stats)
        return F.softmax(gate_logits, dim=-1).detach()
