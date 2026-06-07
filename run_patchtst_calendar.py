#!/usr/bin/env python3
"""PatchTST 3-seed reproduction in OUR pipeline (identical calendar split, T=336,
identical per-sample test metric), to attach confidence intervals to the published
point estimates used in Table III.

Faithful supervised PatchTST: channel-independent patching (16/8, end-padded),
linear patch embedding + learnable positions, post-norm Transformer encoder with
BatchNorm (official variant), flatten head, RevIN-style instance norm. Official
per-dataset configs: ETTh d16/h4/ff128/drop0.3, ETTm d128/h16/ff256/drop0.2;
Adam 1e-4 with OneCycle (pct_start 0.4), 100 epochs, patience 20, batch 128.

Output: results/patchtst_calendar_split.csv
Run:    python run_patchtst_calendar.py --gpu 0 --datasets etth1 etth2
"""
import argparse, csv, gc, math, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Disable cuDNN for robustness across CUDA environments (some report
# CUDNN_STATUS_NOT_INITIALIZED for conv/batch_norm). PatchTST has no convs, so
# this costs ~nothing: attention runs on cuBLAS, BatchNorm uses native kernels.
torch.backends.cudnn.enabled = False

from gatsf.data import ForecastDataModule

CONFIGS = {d: [96, 192, 336, 720] for d in ["etth1", "etth2", "ettm1", "ettm2"]}
HP = {
    "etth1": dict(d_model=16, n_heads=4, d_ff=128, dropout=0.3, fc_dropout=0.3),
    "etth2": dict(d_model=16, n_heads=4, d_ff=128, dropout=0.3, fc_dropout=0.3),
    "ettm1": dict(d_model=128, n_heads=16, d_ff=256, dropout=0.2, fc_dropout=0.2),
    "ettm2": dict(d_model=128, n_heads=16, d_ff=256, dropout=0.2, fc_dropout=0.2),
}
SEEDS = [42, 2023, 2024]
SEQ_LEN, BATCH, EPOCHS, PATIENCE, LR = 336, 128, 100, 20, 1e-4
OUT = "results/patchtst_calendar_split.csv"


class EncoderLayer(nn.Module):
    """Post-norm Transformer block with BatchNorm (official PatchTST variant)."""

    def __init__(self, d, h, dff, drop):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Dropout(drop),
                                nn.Linear(dff, d))
        self.norm1 = nn.BatchNorm1d(d)
        self.norm2 = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(drop)

    def _bn(self, norm, x):  # x [N,P,d]
        return norm(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x):
        a, _ = self.attn(x, x, x, need_weights=False)
        x = self._bn(self.norm1, x + self.drop(a))
        x = self._bn(self.norm2, x + self.drop(self.ff(x)))
        return x


class PatchTST(nn.Module):
    def __init__(self, n_features, seq_len, pred_len, d_model, n_heads, d_ff,
                 dropout, fc_dropout, e_layers=3, patch_len=16, stride=8):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (seq_len - patch_len) // stride + 2  # end-padded
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(self.n_patches, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)])
        self.head = nn.Sequential(nn.Flatten(start_dim=1), nn.Dropout(fc_dropout),
                                  nn.Linear(self.n_patches * d_model, pred_len))

    def forward(self, x):  # [B,T,F]
        B, T, F_ = x.shape
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        xn = (x - mean) / std
        z = xn.permute(0, 2, 1).reshape(B * F_, T)              # [B*F, T]
        z = torch.cat([z, z[:, -self.stride:]], dim=1)          # end padding
        z = z.unfold(1, self.patch_len, self.stride)            # [B*F, P, patch]
        z = self.drop(self.embed(z) + self.pos)
        for layer in self.layers:
            z = layer(z)
        out = self.head(z).reshape(B, F_, -1).permute(0, 2, 1)  # [B,H,F]
        return out * std + mean


def train_eval(dataset, pred_len, seed, gpu):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    dm = ForecastDataModule(dataset=dataset, root="./data", seq_len=SEQ_LEN,
                            pred_len=pred_len, batch_size=BATCH, target_idx=None,
                            num_workers=0, ett_calendar_split=True)
    dm.setup("fit"); dm.setup("test")
    model = PatchTST(dm.n_features, SEQ_LEN, pred_len, **HP[dataset]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    steps = max(1, len(dm.train_dataloader()))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, epochs=EPOCHS,
                                                steps_per_epoch=steps, pct_start=0.4)
    best_val, best_state, wait = float("inf"), None, 0
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in dm.train_dataloader():
            xb, yb = xb.to(dev), yb.to(dev)
            loss = F.mse_loss(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval(); vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, yb in dm.val_dataloader():
                xb, yb = xb.to(dev), yb.to(dev)
                vl += F.mse_loss(model(xb), yb).item() * xb.shape[0]; vn += xb.shape[0]
        vl /= max(vn, 1)
        if vl < best_val - 1e-7:
            best_val, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval(); mses, maes = [], []
    with torch.no_grad():
        for xb, yb in dm.test_dataloader():
            xb, yb = xb.to(dev), yb.to(dev)
            pred = model(xb)
            mses.append(F.mse_loss(pred, yb, reduction="none").mean(dim=(1, 2)))
            maes.append(F.l1_loss(pred, yb, reduction="none").mean(dim=(1, 2)))
    mse = torch.cat(mses).mean().item(); mae = torch.cat(maes).mean().item()
    del model; torch.cuda.empty_cache(); gc.collect()
    return mse, mae


def already_done(ds, H, s):
    if not os.path.exists(OUT):
        return False
    for r in csv.DictReader(open(OUT)):
        if r["dataset"] == ds and int(r["pred_len"]) == H and int(r["seed"]) == s:
            return True
    return False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--datasets", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()
    if not os.path.exists(OUT):
        os.makedirs("results", exist_ok=True)
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerow(["model", "dataset", "pred_len", "seed", "mse",
                                    "mae", "split"])
    for ds in args.datasets:
        for H in CONFIGS[ds]:
            vals = []
            for s in args.seeds:
                if already_done(ds, H, s):
                    print(f"SKIP {ds} {H} {s}", flush=True); continue
                print(f"[patchtst] {ds} H={H} seed={s}", flush=True)
                mse, mae = train_eval(ds, H, s, args.gpu)
                print(f"  => MSE={mse:.6f} MAE={mae:.6f}", flush=True)
                with open(OUT, "a", newline="") as f:
                    csv.writer(f).writerow(["patchtst", ds, H, s, f"{mse:.6f}",
                                            f"{mae:.6f}", "ett_calendar"])
                vals.append(mse)
            if vals:
                print(f"  patchtst {ds}/{H} mean MSE={sum(vals)/len(vals):.4f}", flush=True)
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
