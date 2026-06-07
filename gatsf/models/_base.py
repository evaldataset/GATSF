"""
Base Lightning Module for GATSF forecasting models.
"""

from typing import Optional, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
import pytorch_lightning as pl

__all__ = ["BaseForecastModel"]


class BaseForecastModel(pl.LightningModule):
    """
    Base class for all GATSF forecasting models.

    Supports:
    - Univariate forecasting: predict single target variable
    - Multivariate forecasting: predict all variables
    - Different prediction horizons
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        pred_len: int,
        target_idx: Optional[int] = None,  # None = multivariate (all features)
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        loss_type: str = "mse",  # 'mse', 'mae', 'huber'
        max_epochs: int = 100,
    ):
        super().__init__()

        self._n_features = n_features
        self._seq_len = seq_len
        self._pred_len = pred_len
        self._target_idx = target_idx
        self._lr = lr
        self._weight_decay = weight_decay
        self._max_epochs = max_epochs

        # Output dimension
        if target_idx is not None:
            self._n_outputs = 1  # Univariate
        else:
            self._n_outputs = n_features  # Multivariate

        # Loss function
        if loss_type == "mse":
            self._loss_fn = nn.MSELoss()
        elif loss_type == "mae":
            self._loss_fn = nn.L1Loss()
        elif loss_type == "huber":
            self._loss_fn = nn.HuberLoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def _compute_loss(self, y_hat: Tensor, y: Tensor) -> Tensor:
        """Compute forecasting loss."""
        return self._loss_fn(y_hat, y)

    def _compute_metrics(self, y_hat: Tensor, y: Tensor) -> Dict[str, Tensor]:
        """Compute forecasting metrics."""
        mse = nn.functional.mse_loss(y_hat, y)
        mae = nn.functional.l1_loss(y_hat, y)

        # RMSE
        rmse = torch.sqrt(mse)

        # MAPE (with epsilon for numerical stability)
        eps = 1e-8
        mape = torch.mean(torch.abs((y - y_hat) / (torch.abs(y) + eps))) * 100

        return {"mse": mse, "mae": mae, "rmse": rmse, "mape": mape}

    def training_step(self, batch, batch_idx):
        x, y = batch  # x: [B, seq_len, F], y: [B, pred_len, F] or [B, pred_len, 1]
        y_hat = self(x)

        loss = self._compute_loss(y_hat, y)
        self.log("train_loss", loss, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)

        loss = self._compute_loss(y_hat, y)
        metrics = self._compute_metrics(y_hat, y)

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_mse", metrics["mse"])
        self.log("val_mae", metrics["mae"], prog_bar=True)
        self.log("val_rmse", metrics["rmse"])

        return {"val_loss": loss, **metrics}

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)

        loss = self._compute_loss(y_hat, y)
        metrics = self._compute_metrics(y_hat, y)

        self.log("test_loss", loss)
        self.log("test_mse", metrics["mse"])
        self.log("test_mae", metrics["mae"])
        self.log("test_rmse", metrics["rmse"])
        self.log("test_mape", metrics["mape"])

        return {"test_loss": loss, **metrics}

    def predict_step(self, batch, batch_idx):
        x, y = batch
        return self(x)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self._lr, weight_decay=self._weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self._max_epochs, eta_min=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
