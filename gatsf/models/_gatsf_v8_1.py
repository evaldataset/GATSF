"""
GATSFv8.1: Adaptive Transparent Forecasting for Non-Stationary Series.

Key improvements over v8:
1. Dynamic instance-conditioned patch weighting (not static global)
2. Frequency-split additive branches (low-freq trend + high-freq detail)
3. Instance-adaptive gates based on input statistics
4. Frequency-aware loss for better spectral matching
5. Optional GA²M pairwise interactions (target-centric cross-feature modeling)

All components remain 100% transparent and decomposable.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ._base import BaseForecastModel
from ._improvements import RevIN

__all__ = ["GATSFv8_1"]


class FrequencySplit(nn.Module):
    """
    Transparent frequency split using FFT masking.

    Split signal into low-frequency (trend) and high-frequency (detail).
    Fully transparent: cutoff ratio is explicit and interpretable.
    """

    def __init__(self, cutoff_ratio: float = 0.15, learnable: bool = True):
        super().__init__()
        self.init_cutoff = cutoff_ratio
        if learnable:
            self.cutoff_logit = nn.Parameter(
                torch.tensor(math.log(cutoff_ratio / (1 - cutoff_ratio)))
            )
        else:
            self.register_buffer(
                "cutoff_logit", torch.tensor(math.log(cutoff_ratio / (1 - cutoff_ratio)))
            )

    @property
    def cutoff_ratio(self) -> float:
        return torch.sigmoid(self.cutoff_logit).item()

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict]:
        B, T = x.shape

        x_fft = torch.fft.rfft(x, dim=1)
        n_freqs = x_fft.shape[1]

        cutoff = torch.sigmoid(self.cutoff_logit)
        cutoff_idx = max(1, int(n_freqs * cutoff))

        low_mask = torch.zeros(n_freqs, device=x.device)
        low_mask[:cutoff_idx] = 1.0
        high_mask = 1.0 - low_mask

        x_low_fft = x_fft * low_mask
        x_high_fft = x_fft * high_mask

        x_low = torch.fft.irfft(x_low_fft, n=T, dim=1)
        x_high = torch.fft.irfft(x_high_fft, n=T, dim=1)

        info = {
            "cutoff_ratio": cutoff.detach(),
            "cutoff_idx": cutoff_idx,
            "n_freqs": n_freqs,
        }

        return x_low, x_high, info


class DynamicPatchPath(nn.Module):
    """
    Instance-conditioned patch weighting.

    Instead of static global weights, compute patch importance based on
    patch-level statistics: [mean, std, slope, last_value].

    Fully transparent: weights are explicit functions of interpretable statistics.
    """

    def __init__(
        self,
        seq_len: int,
        patch_len: int = 16,
        stride: int = 8,
        basis_dim: int = 7,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (seq_len - patch_len) // stride + 1
        self.basis_dim = basis_dim

        self.patch_to_coeff = nn.ModuleList(
            [nn.Linear(patch_len, basis_dim, bias=False) for _ in range(self.n_patches)]
        )

        self.stat_dim = 4
        self.score_w = nn.Parameter(torch.zeros(self.n_patches, self.stat_dim))
        self.score_b = nn.Parameter(torch.zeros(self.n_patches))

        nn.init.normal_(self.score_w, std=0.01)

    def _compute_patch_stats(self, patches: Tensor) -> Tensor:
        B, N, P = patches.shape

        mean = patches.mean(dim=2)
        std = patches.std(dim=2) + 1e-6

        t = torch.arange(P, device=patches.device, dtype=patches.dtype)
        t_centered = t - t.mean()
        slope = (patches * t_centered).sum(dim=2) / (t_centered**2).sum()

        last_val = patches[:, :, -1]

        stats = torch.stack([mean, std, slope, last_val], dim=2)
        return stats

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        B = x.shape[0]

        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)

        stats = self._compute_patch_stats(patches)

        scores = (stats * self.score_w.unsqueeze(0)).sum(dim=2) + self.score_b
        weights = F.softmax(scores, dim=1)

        all_coeffs = []
        for p in range(self.n_patches):
            patch_p = patches[:, p, :]
            coeff_p = self.patch_to_coeff[p](patch_p)
            all_coeffs.append(coeff_p)

        all_coeffs = torch.stack(all_coeffs, dim=1)

        coefficients = torch.sum(weights.unsqueeze(-1) * all_coeffs, dim=1)

        return coefficients, weights, all_coeffs, stats


class AdaptiveLinearSkip(nn.Module):
    """
    Instance-adaptive multi-scale linear projection.

    Scale weights are computed from input statistics, not static.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        scales: Optional[List[int]] = None,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        if scales is None:
            scales = [1]
            for s in [2, 4, 8, 12, 24]:
                if seq_len // s >= 4:
                    scales.append(s)
        self.scales = scales

        self.scale_projectors = nn.ModuleList()
        for scale in scales:
            pooled_len = seq_len // scale
            self.scale_projectors.append(nn.Linear(pooled_len, pred_len, bias=False))

        self.stat_dim = 3
        self.scale_w = nn.Parameter(torch.zeros(len(scales), self.stat_dim))
        self.scale_b = nn.Parameter(torch.zeros(len(scales)))

        nn.init.normal_(self.scale_w, std=0.01)

    def _compute_input_stats(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + 1e-6

        diff = x[:, 1:] - x[:, :-1]
        volatility = diff.abs().mean(dim=1, keepdim=True)

        stats = torch.cat([mean, std, volatility], dim=1)
        return stats

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, List[Tensor], Tensor]:
        stats = self._compute_input_stats(x)

        scores = stats @ self.scale_w.T + self.scale_b
        scale_weights = F.softmax(scores, dim=1)

        scale_outputs = []
        for i, scale in enumerate(self.scales):
            if scale == 1:
                x_scaled = x
            else:
                x_scaled = F.avg_pool1d(x.unsqueeze(1), kernel_size=scale, stride=scale).squeeze(1)

            out = self.scale_projectors[i](x_scaled)
            scale_outputs.append(out)

        scale_outputs_stacked = torch.stack(scale_outputs, dim=1)
        result = (scale_weights.unsqueeze(-1) * scale_outputs_stacked).sum(dim=1)

        return result, scale_weights.mean(dim=0), scale_outputs, stats


class DualBasisHead(nn.Module):
    """
    Dual basis heads: one for low-frequency (long periods), one for high-frequency (short periods).
    """

    def __init__(
        self,
        pred_len: int,
        low_periods: List[int] = None,
        high_periods: List[int] = None,
        trend_degree: int = 3,
        harmonics: int = 1,
    ):
        super().__init__()
        self.pred_len = pred_len

        low_periods = low_periods or [48, 96, 168, 336]
        high_periods = high_periods or [6, 12, 24]

        self.low_basis_dim = trend_degree + 1 + 2 * len(low_periods) * harmonics
        self.high_basis_dim = 2 * len(high_periods) * harmonics

        B_low = self._build_basis(trend_degree, low_periods, harmonics)
        B_high = self._build_basis(-1, high_periods, harmonics)

        self.register_buffer("B_low", B_low)
        self.register_buffer("B_high", B_high)

        self.trend_degree = trend_degree
        self.low_periods = low_periods
        self.high_periods = high_periods

    def _build_basis(self, trend_degree: int, periods: List[int], harmonics: int) -> Tensor:
        t = torch.arange(self.pred_len, dtype=torch.float32)
        t_norm = t / self.pred_len

        basis_vectors = []

        for d in range(trend_degree + 1):
            basis_vectors.append(t_norm**d)

        for period in periods:
            for h in range(1, harmonics + 1):
                freq = 2 * math.pi * h / period
                basis_vectors.append(torch.sin(freq * t))
                basis_vectors.append(torch.cos(freq * t))

        if not basis_vectors:
            return torch.zeros(self.pred_len, 1)

        return torch.stack(basis_vectors, dim=1)

    def forward_low(self, coefficients: Tensor) -> Tensor:
        return coefficients @ self.B_low.T

    def forward_high(self, coefficients: Tensor) -> Tensor:
        return coefficients @ self.B_high.T


class PairwiseBlock(nn.Module):
    """
    GA²M pairwise interactions for cross-feature modeling.

    Supports two modes:
    - Univariate (target_idx set): target-centric pairs only → [B, pred_len]
    - Multivariate (target_idx=None): all directed pairs → [B, pred_len, F]

    Each pair (i,j) has its own independent MLP, maintaining strict GA²M.
    Importance weights are sigmoid-gated and L1-regularized for sparsity.
    Initialized near zero so pairwise terms only contribute when genuinely helpful.
    """

    def __init__(
        self,
        n_features: int,
        target_idx: Optional[int],
        seq_len: int,
        pred_len: int,
        hidden_dim: int = 32,
        pool_stride: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.pool_stride = pool_stride
        self.pred_len = pred_len

        if target_idx is not None:
            # Univariate mode: target-centric pairs only
            self.mode = "univariate"
            self.resolved_target = target_idx if target_idx != -1 else n_features - 1
            self.pairs = [(self.resolved_target, j) for j in range(n_features) if j != self.resolved_target]
        else:
            # Multivariate mode: all directed pairs
            self.mode = "multivariate"
            self.resolved_target = None
            self.pairs = [(i, j) for i in range(n_features) for j in range(n_features) if i != j]

        self.n_pairs = len(self.pairs)

        # Pooled input length
        pooled_len = seq_len // pool_stride
        input_dim = 2 * pooled_len

        # Per-pair MLPs (independent weights = true GA²M)
        self.pair_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, pred_len),
            )
            for _ in range(self.n_pairs)
        ])

        # Importance weights (initialized at sigmoid(-3) ≈ 0.047 — near zero)
        self.pair_importance = nn.Parameter(torch.full((self.n_pairs,), -3.0))

        # For multivariate mode: precompute which pairs belong to each feature
        if self.mode == "multivariate":
            self._feature_pair_map: Dict[int, List[int]] = {f: [] for f in range(n_features)}
            for idx, (i, j) in enumerate(self.pairs):
                self._feature_pair_map[i].append(idx)

    def _pool_features(self, x: Tensor) -> Tensor:
        """Pool all features: [B, T, F] → [B, F, T//stride]"""
        # Transpose to [B, F, T] for pool1d, then pool
        x_t = x.transpose(1, 2)  # [B, F, T]
        return F.avg_pool1d(x_t, kernel_size=self.pool_stride, stride=self.pool_stride)  # [B, F, T//s]

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: [B, T, F] normalized input
        Returns:
            Univariate: (pairwise_out [B, pred_len], importance [n_pairs])
            Multivariate: (pairwise_out [B, pred_len, F], importance [n_pairs])
        """
        x_pooled = self._pool_features(x)  # [B, F, T//s]
        importance = torch.sigmoid(self.pair_importance)  # [n_pairs]

        # Compute all pair outputs
        pair_outputs = []
        for idx, (i, j) in enumerate(self.pairs):
            pair_input = torch.cat([x_pooled[:, i, :], x_pooled[:, j, :]], dim=1)  # [B, 2*(T//s)]
            pair_out = self.pair_mlps[idx](pair_input)  # [B, pred_len]
            pair_outputs.append(pair_out * importance[idx])

        if self.mode == "univariate":
            # Sum all pair contributions for the target
            return torch.stack(pair_outputs, dim=0).sum(dim=0), importance
        else:
            # Aggregate per-feature: each feature f sums over pairs where f is the "target"
            B = x.shape[0]
            result = torch.zeros(B, self.pred_len, self.n_features, device=x.device)
            for f in range(self.n_features):
                pair_indices = self._feature_pair_map[f]
                if pair_indices:
                    f_contributions = torch.stack([pair_outputs[idx] for idx in pair_indices], dim=0)
                    result[:, :, f] = f_contributions.sum(dim=0)
            return result, importance

    def l1_regularization(self) -> Tensor:
        """L1 penalty on importance weights for sparsity."""
        return torch.sigmoid(self.pair_importance).sum()

    def get_pair_contributions(self, x: Tensor) -> Dict[Tuple[int, int], Tensor]:
        """Get individual pair contributions for interpretability."""
        x_pooled = self._pool_features(x)  # [B, F, T//s]
        importance = torch.sigmoid(self.pair_importance).detach()
        contributions = {}

        with torch.no_grad():
            for idx, (i, j) in enumerate(self.pairs):
                pair_input = torch.cat([x_pooled[:, i, :], x_pooled[:, j, :]], dim=1)
                pair_out = self.pair_mlps[idx](pair_input)
                contributions[(i, j)] = pair_out * importance[idx]

        return contributions

    def get_pair_importance(self) -> Dict[Tuple[int, int], float]:
        """Get importance weight for each feature pair."""
        importance = torch.sigmoid(self.pair_importance).detach().cpu().numpy()
        return {
            (i, j): float(importance[idx]) for idx, (i, j) in enumerate(self.pairs)
        }

class FITSHead(nn.Module):
    """
    Lever 1: per-feature learnable complex-frequency linear forecaster (FITS-style).

    Forecasts by interpolating the input spectrum to an extended length in the
    complex frequency domain with a single complex linear layer, then inverse FFT
    and taking the last ``pred_len`` steps. Fully linear per channel -> additive
    and output-equivalent. The complex weight is an inspectable per-frequency
    gain/phase response (interpretability Level 3), replacing the fixed
    trigonometric-polynomial basis (which the ablation shows is dead weight).

    Ref: Xu et al., "FITS: Modeling Time Series with 10k Parameters", ICLR 2024.
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        pred_len: int,
        cutoff_ratio: float = 0.25,
        individual: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.total_len = seq_len + pred_len
        self.individual = individual

        n_in = seq_len // 2 + 1
        self.n_out_full = self.total_len // 2 + 1
        self.dom = max(2, min(n_in, int(round(n_in * cutoff_ratio))))
        dom_out = int(round(self.dom * self.total_len / seq_len))
        self.dom_out = max(self.dom, min(dom_out, self.n_out_full))
        self.scale = self.total_len / seq_len

        n = n_features if individual else 1
        # Complex linear layer stored as real/imag real-valued parameters.
        self.w_real = nn.Parameter(torch.empty(n, self.dom, self.dom_out))
        self.w_imag = nn.Parameter(torch.empty(n, self.dom, self.dom_out))
        nn.init.normal_(self.w_real, std=0.02)
        nn.init.normal_(self.w_imag, std=0.02)

    def forward(self, x_f: Tensor, f: int = 0) -> Tensor:
        B, T = x_f.shape
        Xf = torch.fft.rfft(x_f, dim=1)[:, : self.dom]  # [B, dom] complex
        idx = f if self.individual else 0
        wr = self.w_real[idx]
        wi = self.w_imag[idx]
        out_r = Xf.real @ wr - Xf.imag @ wi  # [B, dom_out]
        out_i = Xf.real @ wi + Xf.imag @ wr
        Yf = torch.zeros(B, self.n_out_full, dtype=torch.cfloat, device=x_f.device)
        Yf[:, : self.dom_out] = torch.complex(out_r, out_i)
        y_full = torch.fft.irfft(Yf, n=self.total_len, dim=1) * self.scale
        return y_full[:, -self.pred_len :]

    def spectral_response(self, f: int = 0) -> Tensor:
        """Per-frequency complex gain matrix (L3 explanation), detached."""
        idx = f if self.individual else 0
        return torch.complex(self.w_real[idx], self.w_imag[idx]).detach()


class DataDrivenCycle(nn.Module):
    """
    Lever 2: data-driven recurrent cycle (phase-anchored empirical seasonal profile).

    Computes each window's own per-phase mean profile (phase = position mod
    ``cycle_len``), subtracts a learnable-gain fraction before the backbone, and
    adds the phase-continued profile over the horizon. Phase is anchored to the
    window itself, so no absolute timestamp is required -- a practical relaxation
    of CycleNet's RCF. Per channel -> additive and output-equivalent; the profile
    is an explicit, plottable periodic component (interpretability Level 0).

    Ref: Lin et al., "CycleNet: Modeling Periodic Patterns", NeurIPS 2024.
    """

    def __init__(self, n_features: int, seq_len: int, pred_len: int, cycle_len):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        # Single int keeps the original parameter shape (checkpoint-compatible);
        # a list enables hierarchical multi-period cycles (e.g. [24, 168]).
        self.cycle_lens = [cycle_len] if isinstance(cycle_len, int) else list(cycle_len)
        self.cycle_len = self.cycle_lens[0]
        if len(self.cycle_lens) == 1:
            self.gain = nn.Parameter(torch.ones(n_features))
        else:
            self.gain = nn.Parameter(torch.ones(n_features, len(self.cycle_lens)))

    def _profile(self, x_f: Tensor, L: Optional[int] = None) -> Tensor:
        B, T = x_f.shape
        L = L or self.cycle_len
        phase = torch.arange(T, device=x_f.device) % L
        prof_sum = torch.zeros(B, L, device=x_f.device, dtype=x_f.dtype)
        prof_sum.index_add_(1, phase, x_f)
        cnt = torch.zeros(L, device=x_f.device, dtype=x_f.dtype)
        cnt.index_add_(0, phase, torch.ones(T, device=x_f.device, dtype=x_f.dtype))
        return prof_sum / cnt.clamp(min=1.0).unsqueeze(0)  # [B, L]

    def forward(self, x_f: Tensor, f: int) -> Tuple[Tensor, Tensor]:
        T, H = self.seq_len, self.pred_len
        resid = x_f
        cin_total = torch.zeros_like(x_f)
        cfore_total = x_f.new_zeros(x_f.shape[0], H)
        for j, L in enumerate(self.cycle_lens):
            prof = self._profile(resid, L)
            g = self.gain[f] if self.gain.dim() == 1 else self.gain[f, j]
            in_phase = torch.arange(T, device=x_f.device) % L
            fore_phase = torch.arange(T, T + H, device=x_f.device) % L
            cin = g * prof[:, in_phase]
            resid = resid - cin
            cin_total = cin_total + cin
            cfore_total = cfore_total + g * prof[:, fore_phase]
        return cin_total, cfore_total


class InstanceDetrend(nn.Module):
    """
    Lever 3: invertible per-feature instance detrending for non-stationarity.

    Fits the window's OLS linear trend, subtracts it before the backbone, and
    extrapolates the same line over the horizon to add back. Invertible and per
    channel -> output-equivalent; the trend (slope, intercept) is explicit. A
    robust, low-risk instantiation of distribution-shift handling that
    complements RevIN (which then normalizes the detrended residual).
    """

    def __init__(self, seq_len: int, pred_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

    def forward(self, x_f: Tensor) -> Tuple[Tensor, Tensor]:
        B, T = x_f.shape
        H = self.pred_len
        t = torch.arange(T, device=x_f.device, dtype=x_f.dtype)
        tbar = t.mean()
        tc = t - tbar
        denom = (tc**2).sum().clamp(min=1e-6)
        slope = (x_f * tc).sum(dim=1, keepdim=True) / denom  # [B, 1]
        intercept = x_f.mean(dim=1, keepdim=True)  # value at tbar
        trend_in = intercept + slope * (t - tbar).unsqueeze(0)  # [B, T]
        t_fore = torch.arange(T, T + H, device=x_f.device, dtype=x_f.dtype)
        trend_fore = intercept + slope * (t_fore - tbar).unsqueeze(0)  # [B, H]
        return trend_in, trend_fore


class GATSFv8_1(BaseForecastModel):
    """
    GATSFv8.1: Adaptive Transparent Forecasting.

    Improvements:
    1. Dynamic instance-conditioned routing (patch weights, scale weights, path gates)
    2. Frequency-split processing (low-freq trend + high-freq detail branches)
    3. Optional GA²M pairwise interactions for cross-feature modeling
    4. All components remain 100% transparent and decomposable

    Architecture:
        ŷ_i = (1-gate_i) × LinearSkip_i + gate_i × (LowFreq_i + HighFreq_i)
        ŷ = Σ_i ŷ_i [+ Σ_j importance_j × f_{target,j}(x_target, x_j)]

    Where:
        - gate_i is instance-adaptive (computed from input stats)
        - LinearSkip uses adaptive multi-scale weights
        - LowFreq/HighFreq use dynamic patch weighting
        - Optional pairwise terms capture cross-feature interactions (GA²M)
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        pred_len: int,
        target_idx: Optional[int] = None,
        patch_len: int = 16,
        patch_stride: int = 8,
        trend_degree: int = 3,
        low_periods: Optional[List[int]] = None,
        high_periods: Optional[List[int]] = None,
        harmonics: int = 1,
        linear_scales: Optional[List[int]] = None,
        freq_cutoff: float = 0.15,
        use_revin: bool = True,
        use_basis_path: bool = True,
        basis_type: str = "dualbasis",
        fits_cutoff: float = 0.25,
        use_cycle: bool = False,
        cycle_len: Optional[int] = 24,
        use_detrend: bool = False,
        use_pairwise: bool = False,
        pairwise_hidden_dim: int = 32,
        pairwise_pool_stride: int = 4,
        pairwise_l1_weight: float = 0.01,
        loss_type: str = "mse",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 30,
    ):
        super().__init__(
            n_features=n_features,
            seq_len=seq_len,
            pred_len=pred_len,
            target_idx=target_idx,
            lr=lr,
            weight_decay=weight_decay,
            loss_type=loss_type,
            max_epochs=max_epochs,
        )

        self.n_features = n_features
        self.target_idx = target_idx
        self.use_basis_path = use_basis_path
        self.basis_type = basis_type
        self.use_cycle = use_cycle
        self.cycle_len = cycle_len
        self.use_detrend = use_detrend
        self.use_pairwise = use_pairwise
        self.pairwise_l1_weight = pairwise_l1_weight

        if use_revin:
            self.revin = RevIN(n_features, affine=True)
        else:
            self.revin = None

        # --- Lever 3: invertible instance detrending (per feature, output-equivalent) ---
        self.detrend = InstanceDetrend(seq_len, pred_len) if use_detrend else None

        # --- Lever 2: data-driven recurrent cycle (per feature, output-equivalent) ---
        if use_cycle:
            self.cycle = DataDrivenCycle(n_features, seq_len, pred_len, cycle_len or 24)
        else:
            self.cycle = None

        # --- Linear paths (always created — the performance backbone) ---
        self.linear_paths = nn.ModuleList(
            [
                AdaptiveLinearSkip(seq_len=seq_len, pred_len=pred_len, scales=linear_scales)
                for _ in range(n_features)
            ]
        )

        # --- Basis path components (conditional) ---
        if use_basis_path:
            # Instance-adaptive path gate (linear-skip vs basis) -- shared by
            # both basis variants and the source of Level-2 explanations.
            self.gate_stat_dim = 4
            self.path_gate_w = nn.Parameter(torch.zeros(n_features, self.gate_stat_dim))
            self.path_gate_b = nn.Parameter(torch.zeros(n_features))
            nn.init.normal_(self.path_gate_w, std=0.01)

            if basis_type == "fits":
                # Lever 1: learnable complex-frequency linear basis path.
                self.fits_head = FITSHead(
                    n_features=n_features,
                    seq_len=seq_len,
                    pred_len=pred_len,
                    cutoff_ratio=fits_cutoff,
                    individual=True,
                )
            elif basis_type == "dualbasis":
                low_periods = low_periods or [48, 96, 168, 336]
                high_periods = high_periods or [6, 12, 24]

                self.dual_basis = DualBasisHead(
                    pred_len=pred_len,
                    low_periods=low_periods,
                    high_periods=high_periods,
                    trend_degree=trend_degree,
                    harmonics=harmonics,
                )

                self.freq_splits = nn.ModuleList(
                    [
                        FrequencySplit(cutoff_ratio=freq_cutoff, learnable=True)
                        for _ in range(n_features)
                    ]
                )

                self.low_patch_paths = nn.ModuleList(
                    [
                        DynamicPatchPath(
                            seq_len=seq_len,
                            patch_len=patch_len,
                            stride=patch_stride,
                            basis_dim=self.dual_basis.low_basis_dim,
                        )
                        for _ in range(n_features)
                    ]
                )

                self.high_patch_paths = nn.ModuleList(
                    [
                        DynamicPatchPath(
                            seq_len=seq_len,
                            patch_len=patch_len,
                            stride=patch_stride,
                            basis_dim=self.dual_basis.high_basis_dim,
                        )
                        for _ in range(n_features)
                    ]
                )

                # Frequency gate (low/high mix) -- Level-3 explanation, dualbasis only.
                self.freq_gate_w = nn.Parameter(torch.zeros(n_features, self.gate_stat_dim))
                self.freq_gate_b = nn.Parameter(torch.zeros(n_features))
                nn.init.normal_(self.freq_gate_w, std=0.01)
            else:
                raise ValueError(f"Unknown basis_type: {basis_type!r}")

        # --- Pairwise interactions (conditional, GA²M) ---
        if use_pairwise:
            self.pairwise_block = PairwiseBlock(
                n_features=n_features,
                target_idx=target_idx,
                seq_len=seq_len,
                pred_len=pred_len,
                hidden_dim=pairwise_hidden_dim,
                pool_stride=pairwise_pool_stride,
            )
        else:
            self.pairwise_block = None

        self.save_hyperparameters()

    def _compute_feature_stats(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + 1e-6

        diff = x[:, 1:] - x[:, :-1]
        volatility = diff.abs().mean(dim=1, keepdim=True)

        trend = (x[:, -1:] - x[:, :1]) / x.shape[1]

        stats = torch.cat([mean, std, volatility, trend], dim=1)
        return stats

    def forward(self, x: Tensor) -> Tensor:
        if self.revin is not None:
            x = self.revin(x, mode="norm")

        B, T, n_feat = x.shape

        outputs = []
        for f in range(n_feat):
            x_f = x[:, :, f]
            resid = x_f

            # Lever 3: subtract per-feature linear trend (added back over horizon).
            trend_fore = None
            if self.detrend is not None:
                trend_in, trend_fore = self.detrend(resid)
                resid = resid - trend_in

            # Lever 2: subtract data-driven cycle (added back over horizon).
            cycle_fore = None
            if self.cycle is not None:
                cyc_in, cycle_fore = self.cycle(resid, f)
                resid = resid - cyc_in

            # Linear skip path (always active — the backbone)
            linear_out, _, _, _ = self.linear_paths[f](resid)

            if self.use_basis_path:
                stats = self._compute_feature_stats(resid)

                if self.basis_type == "fits":
                    # Lever 1: learnable complex-frequency linear basis.
                    basis_out = self.fits_head(resid, f)
                else:
                    x_low, x_high, _ = self.freq_splits[f](resid)
                    low_coeffs, _, _, _ = self.low_patch_paths[f](x_low)
                    high_coeffs, _, _, _ = self.high_patch_paths[f](x_high)
                    low_out = self.dual_basis.forward_low(low_coeffs)
                    high_out = self.dual_basis.forward_high(high_coeffs)
                    freq_gate = torch.sigmoid(
                        (stats * self.freq_gate_w[f]).sum(dim=1, keepdim=True) + self.freq_gate_b[f]
                    )
                    basis_out = freq_gate * low_out + (1 - freq_gate) * high_out

                path_gate = torch.sigmoid(
                    (stats * self.path_gate_w[f]).sum(dim=1, keepdim=True) + self.path_gate_b[f]
                )
                out_f = (1 - path_gate) * linear_out + path_gate * basis_out
            else:
                # No basis path — pure linear skip
                out_f = linear_out

            # Add back the components removed before the backbone (output-equivalent).
            if cycle_fore is not None:
                out_f = out_f + cycle_fore
            if trend_fore is not None:
                out_f = out_f + trend_fore

            outputs.append(out_f)

        output = torch.stack(outputs, dim=-1)

        # Add pairwise contributions
        if self.pairwise_block is not None:
            pairwise_out, _ = self.pairwise_block(x)
            if self.pairwise_block.mode == "univariate":
                # [B, pred_len] → add to target feature only
                resolved_idx = self.target_idx if self.target_idx != -1 else n_feat - 1
                output[:, :, resolved_idx] = output[:, :, resolved_idx] + pairwise_out
            else:
                # [B, pred_len, F] → add to all features
                output = output + pairwise_out

        if self.revin is not None:
            output = self.revin(output, mode="denorm")

        if self.target_idx is not None:
            if self.target_idx == -1:
                output = output[:, :, -1:]
            else:
                output = output[:, :, self.target_idx : self.target_idx + 1]

        return output

    def training_step(self, batch, batch_idx):
        # NOTE: GATSFv8_1 intentionally trains with a FIXED 0.7*Huber + 0.3*MSE
        # objective (paper Eq. 6), independent of the `loss_type` argument.
        # `loss_type` only selects the val/test reporting metric in the base
        # class; it does not change this training objective.
        x, y = batch
        y_hat = self(x)

        huber = F.huber_loss(y_hat, y, delta=1.0)
        mse = F.mse_loss(y_hat, y)

        loss = 0.7 * huber + 0.3 * mse

        # L1 regularization on pairwise importance for sparsity
        if self.pairwise_block is not None:
            loss = loss + self.pairwise_l1_weight * self.pairwise_block.l1_regularization()

        self.log("train_loss", loss, prog_bar=True)
        return loss

    def get_full_decomposition(self, x: Tensor) -> Dict:
        self.eval()

        with torch.no_grad():
            if self.revin is not None:
                x_norm = self.revin(x, mode="norm")
            else:
                x_norm = x

            B, T, n_feat = x_norm.shape

            decomposition = {
                "feature_contributions": [],
                "linear_contributions": [],
                "scale_weights": [],
            }
            if self.cycle is not None:
                decomposition["cycle_contributions"] = []  # L0 periodic component
            if self.detrend is not None:
                decomposition["trend_contributions"] = []  # L0 trend component

            if self.use_basis_path:
                decomposition["path_gates"] = []
                if self.basis_type == "dualbasis":
                    decomposition.update(
                        {
                            "low_freq_contributions": [],
                            "high_freq_contributions": [],
                            "freq_gates": [],
                            "low_patch_weights": [],
                            "high_patch_weights": [],
                            "cutoff_ratios": [],
                        }
                    )

            for f in range(n_feat):
                x_f = x_norm[:, :, f]
                resid = x_f

                trend_fore = None
                if self.detrend is not None:
                    trend_in, trend_fore = self.detrend(resid)
                    resid = resid - trend_in
                    decomposition["trend_contributions"].append(trend_fore)

                cycle_fore = None
                if self.cycle is not None:
                    cyc_in, cycle_fore = self.cycle(resid, f)
                    resid = resid - cyc_in
                    decomposition["cycle_contributions"].append(cycle_fore)

                linear_out, scale_w, _, _ = self.linear_paths[f](resid)
                decomposition["linear_contributions"].append(linear_out)
                decomposition["scale_weights"].append(scale_w)

                if self.use_basis_path:
                    stats = self._compute_feature_stats(resid)

                    if self.basis_type == "fits":
                        basis_out = self.fits_head(resid, f)
                    else:
                        x_low, x_high, split_info = self.freq_splits[f](resid)
                        decomposition["cutoff_ratios"].append(split_info["cutoff_ratio"])
                        low_coeffs, low_patch_w, _, _ = self.low_patch_paths[f](x_low)
                        high_coeffs, high_patch_w, _, _ = self.high_patch_paths[f](x_high)
                        low_out = self.dual_basis.forward_low(low_coeffs)
                        high_out = self.dual_basis.forward_high(high_coeffs)
                        decomposition["low_freq_contributions"].append(low_out)
                        decomposition["high_freq_contributions"].append(high_out)
                        decomposition["low_patch_weights"].append(low_patch_w)
                        decomposition["high_patch_weights"].append(high_patch_w)
                        freq_gate = torch.sigmoid(
                            (stats * self.freq_gate_w[f]).sum(dim=1, keepdim=True) + self.freq_gate_b[f]
                        )
                        basis_out = freq_gate * low_out + (1 - freq_gate) * high_out
                        decomposition["freq_gates"].append(freq_gate.mean().item())

                    path_gate = torch.sigmoid(
                        (stats * self.path_gate_w[f]).sum(dim=1, keepdim=True) + self.path_gate_b[f]
                    )
                    out_f = (1 - path_gate) * linear_out + path_gate * basis_out
                    decomposition["path_gates"].append(path_gate.mean().item())
                else:
                    out_f = linear_out

                if cycle_fore is not None:
                    out_f = out_f + cycle_fore
                if trend_fore is not None:
                    out_f = out_f + trend_fore

                decomposition["feature_contributions"].append(out_f)

            # Normalized-space sub-components used for the frequency/scale
            # explanations (L3/L4); these remain relative diagnostics.
            decomposition["linear_contributions"] = torch.stack(
                decomposition["linear_contributions"], dim=-1)
            feat_norm = torch.stack(decomposition["feature_contributions"], dim=-1)
            if self.cycle is not None:
                decomposition["cycle_contributions"] = torch.stack(
                    decomposition["cycle_contributions"], dim=-1)
            if self.detrend is not None:
                decomposition["trend_contributions"] = torch.stack(
                    decomposition["trend_contributions"], dim=-1)
            if self.use_basis_path and self.basis_type == "dualbasis":
                for key in ["low_freq_contributions", "high_freq_contributions"]:
                    decomposition[key] = torch.stack(decomposition[key], dim=-1)

            # Reconstruct the ACTUAL model output exactly (same ops as forward:
            # add pairwise in normalized space, then RevIN-denormalize), so the
            # decomposition is output-equivalent rather than a tautological
            # normalized-space internal sum.
            output_norm = feat_norm
            if self.pairwise_block is not None:
                pairwise_total, _ = self.pairwise_block(x_norm)
                if self.pairwise_block.mode == "univariate":
                    resolved = self.target_idx if self.target_idx not in (None, -1) else n_feat - 1
                    output_norm = output_norm.clone()
                    output_norm[:, :, resolved] = output_norm[:, :, resolved] + pairwise_total
                else:
                    output_norm = output_norm + pairwise_total
                decomposition["pairwise_total"] = pairwise_total
                if self.target_idx is not None:
                    decomposition["pairwise_contributions"] = self.pairwise_block.get_pair_contributions(x_norm)
                    decomposition["pairwise_importance"] = self.pairwise_block.get_pair_importance()

            if self.revin is not None:
                output_real = self.revin(output_norm, mode="denorm")
            else:
                output_real = output_norm

            # Per-channel real-space contribution == the model's per-channel
            # forecast. For the multivariate model this IS the model output;
            # for a target-centric model the chosen channel is the prediction.
            decomposition["feature_contributions"] = output_real
            decomposition["per_channel_forecast"] = output_real

            pred = output_real
            if self.target_idx is not None:
                if self.target_idx == -1:
                    pred = output_real[:, :, -1:]
                else:
                    pred = output_real[:, :, self.target_idx : self.target_idx + 1]
            decomposition["prediction"] = pred

            return decomposition

    def explain_prediction(self, x: Tensor, feature_names: Optional[List[str]] = None) -> str:
        decomp = self.get_full_decomposition(x)

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(self.n_features)]

        lines = [
            "=" * 70,
            "GATSFv8.1 Prediction Explanation (100% Transparent)",
            "=" * 70,
            "",
        ]

        feature_contrib = decomp["feature_contributions"].mean(dim=(0, 1))
        total = feature_contrib.sum().item()

        lines.append("LEVEL 1: Feature Contributions (Additive)")
        lines.append("-" * 40)
        for i, name in enumerate(feature_names):
            contrib = feature_contrib[i].item()
            pct = 100 * abs(contrib) / (abs(total) + 1e-8)
            lines.append(f"  {name}: {contrib:+.4f} ({pct:.1f}%)")

        if self.use_basis_path:
            lines.append("")
            lines.append("LEVEL 2: Path Routing (Linear vs Basis)")
            lines.append("-" * 40)
            for i, name in enumerate(feature_names):
                gate = decomp["path_gates"][i]
                lines.append(f"  {name}: Linear={100 * (1 - gate):.0f}% | Basis={100 * gate:.0f}%")

            if self.basis_type == "dualbasis":
                lines.append("")
                lines.append("LEVEL 3: Frequency Split (Low vs High)")
                lines.append("-" * 40)
                for i, name in enumerate(feature_names):
                    freq_gate = decomp["freq_gates"][i]
                    cutoff = decomp["cutoff_ratios"][i]
                    lines.append(
                        f"  {name}: LowFreq={100 * freq_gate:.0f}% | HighFreq={100 * (1 - freq_gate):.0f}% (cutoff={cutoff:.2f})"
                    )
            else:
                lines.append("")
                lines.append("LEVEL 3: Learned Spectral Response (FITS) — see spectral_response(f)")
                lines.append("-" * 40)

        lines.append("")
        lines.append(f"LEVEL {'4' if self.use_basis_path else '2'}: Scale Weights (Linear Path)")
        lines.append("-" * 40)
        for i, name in enumerate(feature_names):
            scale_w = decomp["scale_weights"][i]
            scales = self.linear_paths[i].scales
            scale_str = ", ".join([f"s={s}:{w:.2f}" for s, w in zip(scales, scale_w)])
            lines.append(f"  {name}: [{scale_str}]")

        # Pairwise contributions
        if "pairwise_contributions" in decomp:
            lines.append("")
            level = "5" if self.use_basis_path else "3"
            lines.append(f"LEVEL {level}: Pairwise Interactions (GA²M)")
            lines.append("-" * 40)
            importance = decomp["pairwise_importance"]
            for j, imp in importance.items():
                j_name = feature_names[j] if j < len(feature_names) else f"feature_{j}"
                lines.append(f"  (target, {j_name}): importance={imp:.3f}")

        lines.append("")
        lines.append("=" * 70)

        return "\n".join(lines)
