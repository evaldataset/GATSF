#!/usr/bin/env python3
"""
Full ETT calendar-split sweep for the accuracy-improved GATSFv8_1 (Levers 1-3).

Runs a chosen lever variant on ETTh1/h2/m1/m2, H=96/192/336/720, seeds 42/2023/2024,
evaluating the best-val checkpoint under the canonical TSLib/Informer calendar split,
so results are directly comparable to PatchTST/iTransformer/DLinear/NAM calendar numbers.

Variants (--variant):
  baseline   : current paper model (dualbasis, no cycle/detrend)
  fits       : Lever 1 only (learnable complex-frequency basis)
  fits_cd    : Levers 1+2+3 (fits + data-driven cycle + instance detrend)
  full       : alias of fits_cd

Output: results/gatsf_levers_calendar.csv
Run:    python run_levers_calendar.py --gpu 0 --variant fits_cd
"""
import argparse
import csv
import gc
import os
import warnings

warnings.filterwarnings("ignore")

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from gatsf.models import GATSFv8_1
from gatsf.data import ForecastDataModule

torch.set_float32_matmul_precision("high")

CONFIGS = {d: [96, 192, 336, 720] for d in ["etth1", "etth2", "ettm1", "ettm2"]}
CONFIGS["weather"] = [96, 192, 336, 720]
CONFIGS["exchange"] = [96, 192, 336]
SEEDS = [42, 2023, 2024]
SEQ_LEN = 336
# Dominant cycle length per dataset (data resolution -> daily/weekly period).
CYCLE = {"etth1": 24, "etth2": 24, "ettm1": 96, "ettm2": 96,
         "weather": 144, "exchange": 7}
OUT = "results/gatsf_levers_calendar.csv"
CKPT_DIR = "checkpoints/levers_calendar"

VARIANTS = {
    "baseline": dict(),
    "fits": dict(basis_type="fits"),
    # Winning config from scripts/_sanity_levers.py: FITS basis + data-driven
    # cycle. Detrend (Lever 3) was tested and REJECTED (+9-25% MSE) -- the OLS
    # slope extrapolation amplifies estimation noise over long horizons.
    "fits_cycle": dict(basis_type="fits", use_cycle=True),
    "fits_cd": dict(basis_type="fits", use_cycle=True, use_detrend=True),
}


def run_one(dataset, pred_len, seed, gpu, cfg):
    pl.seed_everything(seed, workers=True)
    dm = ForecastDataModule(
        dataset=dataset, root="./data", seq_len=SEQ_LEN, pred_len=pred_len,
        target_idx=None, batch_size=32, num_workers=0, ett_calendar_split=True,
    )
    dm.setup()
    cfg = dict(cfg)
    if cfg.get("use_cycle"):
        cfg["cycle_len"] = CYCLE[dataset]
    model = GATSFv8_1(
        n_features=dm.n_features, seq_len=SEQ_LEN, pred_len=pred_len,
        target_idx=None, use_revin=True, loss_type="huber", lr=1e-3, max_epochs=30, **cfg,
    )
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt = ModelCheckpoint(dirpath=CKPT_DIR, filename=f"{dataset}-{pred_len}-s{seed}",
                           monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(
        max_epochs=30, accelerator="gpu", devices=[gpu],
        callbacks=[EarlyStopping(monitor="val_loss", patience=7, mode="min"), ckpt],
        enable_progress_bar=False, enable_model_summary=False, logger=False,
    )
    trainer.fit(model, dm)
    res = trainer.test(model, dm, ckpt_path=ckpt.best_model_path or None, verbose=False)
    mse, mae = res[0]["test_mse"], res[0]["test_mae"]
    del model, trainer
    torch.cuda.empty_cache(); gc.collect()
    return mse, mae


def already_done(out, variant, dataset, pred_len, seed):
    if not os.path.exists(out):
        return False
    with open(out) as f:
        for row in csv.DictReader(f):
            if (row["variant"] == variant and row["dataset"] == dataset
                    and int(row["pred_len"]) == pred_len and int(row["seed"]) == seed):
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--variant", default="fits_cycle", choices=list(VARIANTS))
    ap.add_argument("--datasets", nargs="+", default=list(CONFIGS))
    ap.add_argument("--pred_lens", nargs="+", type=int, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    args = ap.parse_args()
    seeds = args.seeds or SEEDS
    cfg = VARIANTS[args.variant]

    if not os.path.exists(OUT):
        os.makedirs("results", exist_ok=True)
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerow(["variant", "dataset", "pred_len", "seed", "mse", "mae", "split"])

    for ds in args.datasets:
        pls = args.pred_lens or CONFIGS[ds]
        for H in pls:
            vals = []
            for s in seeds:
                if already_done(OUT, args.variant, ds, H, s):
                    print(f"SKIP {args.variant} {ds} H={H} s={s}", flush=True)
                    continue
                print(f"[{args.variant}] {ds} H={H} seed={s}", flush=True)
                mse, mae = run_one(ds, H, s, args.gpu, cfg)
                print(f"  => MSE={mse:.6f} MAE={mae:.6f}", flush=True)
                with open(OUT, "a", newline="") as f:
                    csv.writer(f).writerow([args.variant, ds, H, s, f"{mse:.6f}",
                                            f"{mae:.6f}", "ett_calendar"])
                vals.append(mse)
            if vals:
                print(f"  {args.variant} {ds}/{H} mean MSE={sum(vals)/len(vals):.4f}", flush=True)
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
