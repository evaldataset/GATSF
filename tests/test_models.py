"""
Unit tests for the GATSF paper model (GATSFv8_1).

The repository contains many research variants; the paper model is GATSFv8_1.
These tests pin the behavior the paper relies on: forward shapes, the
four-level decomposition, exact reconstruction (completeness), and the
optional pairwise variant.

Run with: pytest tests/test_models.py -v
"""

import pytest
import torch

from gatsf.models import GATSFv8_1

BATCH_SIZE = 4
SEQ_LEN = 336
PRED_LEN = 96


@pytest.fixture
def x7():
    return torch.randn(BATCH_SIZE, SEQ_LEN, 7)


@pytest.fixture
def x21():
    return torch.randn(BATCH_SIZE, SEQ_LEN, 21)


class TestForwardShapes:
    def test_multivariate_forward(self, x7):
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN).eval()
        with torch.no_grad():
            out = model(x7)
        assert out.shape == (BATCH_SIZE, PRED_LEN, 7)

    def test_high_dim_forward(self, x21):
        model = GATSFv8_1(n_features=21, seq_len=SEQ_LEN, pred_len=PRED_LEN).eval()
        with torch.no_grad():
            out = model(x21)
        assert out.shape == (BATCH_SIZE, PRED_LEN, 21)

    def test_target_centric_forward(self, x7):
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN,
                          target_idx=-1).eval()
        with torch.no_grad():
            out = model(x7)
        # target-centric model forecasts a single channel
        assert out.shape[0] == BATCH_SIZE and out.shape[1] == PRED_LEN

    @pytest.mark.parametrize("h", [96, 192, 336, 720])
    def test_all_horizons(self, h):
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=h).eval()
        with torch.no_grad():
            out = model(torch.randn(2, SEQ_LEN, 7))
        assert out.shape == (2, h, 7)


class TestParameterCount:
    def test_params_f7(self):
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN)
        n = sum(p.numel() for p in model.parameters())
        assert 4e5 < n < 8e5, f"expected ~0.54M, got {n:,}"

    def test_params_f21(self):
        model = GATSFv8_1(n_features=21, seq_len=SEQ_LEN, pred_len=PRED_LEN)
        n = sum(p.numel() for p in model.parameters())
        assert 1.3e6 < n < 2.0e6, f"expected ~1.61M, got {n:,}"


class TestDecomposition:
    def test_four_levels_exposed(self, x7):
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN).eval()
        with torch.no_grad():
            d = model.get_full_decomposition(x7)
        for k in ("feature_contributions", "path_gates", "freq_gates",
                  "cutoff_ratios", "scale_weights", "prediction"):
            assert k in d, f"missing decomposition key: {k}"

    def test_completeness_multivariate(self, x7):
        """Output-equivalent completeness: the decomposition reconstructs the
        ACTUAL model output exactly (not a tautological internal sum)."""
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN).eval()
        with torch.no_grad():
            out = model(x7)                       # [B, H, F]
            d = model.get_full_decomposition(x7)
        # prediction matches the real model output, same shape
        assert d["prediction"].shape == out.shape
        assert torch.allclose(d["prediction"], out, atol=1e-5), \
            "decomposition prediction must equal model(x)"
        # per-channel forecast equals the model's per-channel output
        assert torch.allclose(d["per_channel_forecast"], out, atol=1e-5), \
            "per-channel decomposition must equal model(x) channel-by-channel"

    def test_completeness_target_centric(self, x7):
        """For a target-centric model the single forecast equals its additive
        shape-function output exactly."""
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN,
                          target_idx=-1).eval()
        with torch.no_grad():
            out = model(x7)
            d = model.get_full_decomposition(x7)
        assert d["prediction"].shape == out.shape
        assert torch.allclose(d["prediction"], out, atol=1e-5)


class TestPairwiseVariant:
    def test_pairwise_forward(self, x7):
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN,
                          use_pairwise=True).eval()
        with torch.no_grad():
            out = model(x7)
        assert out.shape == (BATCH_SIZE, PRED_LEN, 7)

    def test_completeness_pairwise_multivariate(self, x7):
        """Output-equivalent completeness must also hold with pairwise terms on
        (multivariate). Guards the pairwise reconstruction path in
        get_full_decomposition (adds pairwise_total in normalized space, then
        RevIN-denorm), mirroring forward()."""
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN,
                          use_pairwise=True).eval()
        with torch.no_grad():
            out = model(x7)
            d = model.get_full_decomposition(x7)
        assert d["prediction"].shape == out.shape
        assert torch.allclose(d["prediction"], out, atol=1e-5), \
            "pairwise multivariate: decomposition prediction must equal model(x)"
        assert torch.allclose(d["per_channel_forecast"], out, atol=1e-5), \
            "pairwise multivariate: per-channel decomposition must equal model(x)"

    def test_completeness_pairwise_target_centric(self, x7):
        """Output-equivalent completeness with pairwise terms on, target-centric
        (univariate pairwise path: pairwise added to the resolved target channel
        only)."""
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN,
                          target_idx=-1, use_pairwise=True).eval()
        with torch.no_grad():
            out = model(x7)
            d = model.get_full_decomposition(x7)
        assert d["prediction"].shape == out.shape
        assert torch.allclose(d["prediction"], out, atol=1e-5), \
            "pairwise target-centric: decomposition prediction must equal model(x)"


class TestConfigForwarding:
    def test_max_epochs_reaches_scheduler(self):
        """Moderate-1 regression: max_epochs must reach the cosine scheduler."""
        model = GATSFv8_1(n_features=7, seq_len=SEQ_LEN, pred_len=PRED_LEN,
                          max_epochs=30)
        assert getattr(model, "_max_epochs", None) == 30
