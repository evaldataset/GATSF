#!/usr/bin/env python3
"""
(C) Re-run the interpretable-family baselines (NAM, DLinear) on the canonical
TSLib/Informer fixed-calendar ETT split, so they are directly comparable to the
GATSF calendar-split results (results/gatsf_calendar_split.csv) and to the
published Transformer numbers (all on the standard split).

Both baselines train through ForecastDataModule(ett_calendar_split=True) with the
SAME per-sample test metric used for GATSF/NAM, removing every protocol confound.

Output: results/interpretable_calendar_split.csv
Run:   python run_interpretable_calendar.py --gpu 0
"""
import argparse
import csv
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gatsf.data import ForecastDataModule

CONFIGS = {d: [96, 192, 336, 720] for d in ["etth1", "etth2", "ettm1", "ettm2"]}
CONFIGS["weather"] = [96, 192, 336, 720]
CONFIGS["exchange"] = [96, 192, 336]
SEEDS = [42, 2023, 2024]
SEQ_LEN = 336
OUT = "results/interpretable_calendar_split.csv"


# ---- NAM (channel-independent additive MLP, RevIN) -------------------------
class FeatureNet(nn.Module):
    def __init__(self, seq_len, pred_len, hidden=(128, 64), dropout=0.1):
        super().__init__()
        layers, d = [], seq_len
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, pred_len))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class NAM(nn.Module):
    def __init__(self, n_features, seq_len, pred_len):
        super().__init__()
        self.subnets = nn.ModuleList(
            [FeatureNet(seq_len, pred_len) for _ in range(n_features)]
        )

    def forward(self, x):  # [B,T,F]
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + 1e-5
        xn = (x - mean) / std
        out = torch.stack([self.subnets[f](xn[:, :, f]) for f in range(x.shape[-1])], dim=-1)
        return out * std + mean


# ---- DLinear (decomp + per-channel linear), channel-independent ------------
class DLinear(nn.Module):
    def __init__(self, n_features, seq_len, pred_len, kernel_size=25):
        super().__init__()
        self.k = kernel_size
        self.lin_trend = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(n_features)])
        self.lin_seas = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(n_features)])

    def _moving_avg(self, x):  # x [B,T] -> trend [B,T]
        pad = self.k // 2
        xp = torch.cat([x[:, :1].repeat(1, pad), x, x[:, -1:].repeat(1, pad)], dim=1)
        return F.avg_pool1d(xp.unsqueeze(1), self.k, stride=1).squeeze(1)[:, : x.shape[1]]

    def forward(self, x):  # [B,T,F]
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + 1e-5
        xn = (x - mean) / std
        outs = []
        for f in range(x.shape[-1]):
            xf = xn[:, :, f]
            trend = self._moving_avg(xf)
            seas = xf - trend
            outs.append(self.lin_trend[f](trend) + self.lin_seas[f](seas))
        out = torch.stack(outs, dim=-1)
        return out * std + mean


def train_eval(model_name, dataset, pred_len, seed, gpu):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    dm = ForecastDataModule(dataset=dataset, root="./data", seq_len=SEQ_LEN,
                            pred_len=pred_len, batch_size=32, target_idx=None,
                            num_workers=0, ett_calendar_split=True)
    dm.setup("fit"); dm.setup("test")
    F_ = dm.n_features
    model = (NAM(F_, SEQ_LEN, pred_len) if model_name == "nam"
             else DLinear(F_, SEQ_LEN, pred_len)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    crit = nn.MSELoss()
    best_val, best_state, wait = float("inf"), None, 0
    for epoch in range(30):
        model.train()
        for xb, yb in dm.train_dataloader():
            xb, yb = xb.to(dev), yb.to(dev)
            loss = crit(model(xb), yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        model.eval(); vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, yb in dm.val_dataloader():
                xb, yb = xb.to(dev), yb.to(dev)
                vl += crit(model(xb), yb).item() * xb.shape[0]; vn += xb.shape[0]
        vl /= max(vn, 1)
        if vl < best_val:
            best_val, best_state, wait = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 7:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    mses, maes = [], []
    with torch.no_grad():
        for xb, yb in dm.test_dataloader():
            xb, yb = xb.to(dev), yb.to(dev)
            pred = model(xb)
            mses.append(F.mse_loss(pred, yb, reduction="none").mean(dim=(1, 2)))
            maes.append(F.l1_loss(pred, yb, reduction="none").mean(dim=(1, 2)))
    return torch.cat(mses).mean().item(), torch.cat(maes).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["nam", "dlinear"])
    ap.add_argument("--datasets", nargs="+", default=list(CONFIGS.keys()))
    args = ap.parse_args()

    if not os.path.exists(OUT):
        os.makedirs("results", exist_ok=True)
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerow(["model", "dataset", "pred_len", "seed", "mse", "mae", "split"])

    for mname in args.models:
        for ds in args.datasets:
            for H in CONFIGS[ds]:
                vals = []
                for s in SEEDS:
                    print(f"[{mname}] {ds} H={H} seed={s}", flush=True)
                    mse, mae = train_eval(mname, ds, H, s, args.gpu)
                    print(f"  => MSE={mse:.6f} MAE={mae:.6f}", flush=True)
                    with open(OUT, "a", newline="") as f:
                        csv.writer(f).writerow([mname, ds, H, s, f"{mse:.6f}", f"{mae:.6f}",
                                                "ett_calendar"])
                    vals.append(mse)
                print(f"  {mname} {ds}/{H} mean MSE={sum(vals)/len(vals):.4f}", flush=True)
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
