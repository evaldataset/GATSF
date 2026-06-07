#!/usr/bin/env python3
"""Direct same-split comparison: the GATSM-style transparent additive backbone
(TimeNBM shape functions + featurewise TCN + additive attention), as implemented
by the repo's original LegacyGATSF, on the canonical ETT calendar split, T=336,
3 seeds, best-val checkpoint. This is the predecessor GATSFv8_1 builds on.

Output: results/gatsm_calendar_split.csv
Run:    python run_gatsm_calendar.py --gpu 0
"""
import argparse, csv, gc, os, warnings
warnings.filterwarnings("ignore")
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from gatsf.models import LegacyGATSF
from gatsf.data import ForecastDataModule


class GATSMNorm(LegacyGATSF):
    """GATSM backbone + the same per-window instance normalization our other
    interpretable baselines (NAM, DLinear) use, for a fair comparison. Without
    it the backbone collapses under distribution shift (MSE 0.8-3.2 on ETT)."""

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + 1e-5
        out = super().forward((x - mean) / std)
        return out * std + mean
torch.set_float32_matmul_precision("high")
# LegacyGATSF uses conv2d; some CUDA environments throw
# CUDNN_STATUS_NOT_INITIALIZED on that path. Fall back to native (non-cuDNN)
# convolutions — slower but robust. Results are unaffected.
torch.backends.cudnn.enabled = False

CONFIGS = {d: [96, 192, 336, 720] for d in ["etth1", "etth2", "ettm1", "ettm2"]}
SEEDS = [42, 2023, 2024]
SEQ_LEN = 336
OUT = "results/gatsm_calendar_split.csv"
CKPT_DIR = "checkpoints/gatsm_calendar"


def already_done(ds, H, s, mname="gatsm"):
    if not os.path.exists(OUT):
        return False
    for r in csv.DictReader(open(OUT)):
        if (r["model"] == mname and r["dataset"] == ds
                and int(r["pred_len"]) == H and int(r["seed"]) == s):
            return True
    return False


def run_one(ds, H, s, gpu, norm=False):
    pl.seed_everything(s, workers=True)
    dm = ForecastDataModule(dataset=ds, root="./data", seq_len=SEQ_LEN, pred_len=H,
                            target_idx=None, batch_size=32, num_workers=0,
                            ett_calendar_split=True)
    dm.setup()
    cls = GATSMNorm if norm else LegacyGATSF
    model = cls(n_features=dm.n_features, seq_len=SEQ_LEN, pred_len=H,
                target_idx=None, use_tcn=True, use_attention=True,
                use_pairwise=False, loss_type="mse", lr=1e-3)
    os.makedirs(CKPT_DIR, exist_ok=True)
    suffix = "-norm" if norm else ""
    ckpt = ModelCheckpoint(dirpath=CKPT_DIR, filename=f"{ds}-{H}-s{s}{suffix}",
                           monitor="val_loss", mode="min", save_top_k=1)
    tr = pl.Trainer(max_epochs=30, accelerator="gpu", devices=[gpu],
                    callbacks=[EarlyStopping(monitor="val_loss", patience=7, mode="min"), ckpt],
                    enable_progress_bar=False, enable_model_summary=False, logger=False)
    tr.fit(model, dm)
    res = tr.test(model, dm, ckpt_path=ckpt.best_model_path or None, verbose=False)
    mse, mae = res[0]["test_mse"], res[0]["test_mae"]
    del model, tr; torch.cuda.empty_cache(); gc.collect()
    return mse, mae


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--datasets", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--norm", action="store_true",
                    help="wrap backbone with per-window instance norm (fair baseline)")
    args = ap.parse_args()
    seeds = args.seeds
    mname = "gatsm_norm" if args.norm else "gatsm"
    if not os.path.exists(OUT):
        os.makedirs("results", exist_ok=True)
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerow(["model", "dataset", "pred_len", "seed", "mse", "mae", "split"])
    for ds in args.datasets:
        for H in CONFIGS[ds]:
            vals = []
            for s in seeds:
                if already_done(ds, H, s, mname):
                    print(f"SKIP {mname} {ds} {H} {s}", flush=True); continue
                print(f"[{mname}] {ds} H={H} seed={s}", flush=True)
                mse, mae = run_one(ds, H, s, args.gpu, norm=args.norm)
                print(f"  => MSE={mse:.6f} MAE={mae:.6f}", flush=True)
                with open(OUT, "a", newline="") as f:
                    csv.writer(f).writerow([mname, ds, H, s, f"{mse:.6f}", f"{mae:.6f}", "ett_calendar"])
                vals.append(mse)
            if vals:
                print(f"  {mname} {ds}/{H} mean MSE={sum(vals)/len(vals):.4f}", flush=True)
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
