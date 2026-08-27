#!/usr/bin/env python3
"""Component ablation of the improved GATSF (fits+cycle) on the ETT calendar split.
Configs: Full (RevIN+Cycle+FITS+LinSkip), -Cycle, -FreqBasis (LinSkip path only),
-RevIN, LinSkip-only. H=96/336, seed 42.

Run: python run_levers_ablation.py --gpu 0                     # ETTh2/ETTm2 (paper Table VIII)
     python run_levers_ablation.py --gpu 0 \
         --datasets etth1 ettm1 --out results/levers_ablation_h1m1.csv

The ETTh1/ETTm1 run tests the manuscript claim (main.tex:386,457) that the cycle and
frequency basis "contribute larger accuracy gains on the more periodic, higher-entropy
ETTh1/ETTm1" -- flagged as unsupported by ICDM'26 reviewers #1 and #3.
"""
import argparse, csv, gc, os, warnings
warnings.filterwarnings("ignore")
import torch, pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from gatsf.models import GATSFv8_1
from gatsf.data import ForecastDataModule
torch.set_float32_matmul_precision("high")

SEQ_LEN, SEED = 336, 42
CYCLE = {"etth1": 24, "etth2": 24, "ettm1": 96, "ettm2": 96}
OUT = "results/levers_ablation.csv"
ABL = {
    "Full":         dict(basis_type="fits", use_cycle=True,  use_revin=True),
    "-Cycle":       dict(basis_type="fits", use_cycle=False, use_revin=True),
    "-FreqBasis":   dict(use_basis_path=False, use_cycle=True, use_revin=True),
    "-RevIN":       dict(basis_type="fits", use_cycle=True,  use_revin=False),
    "LinSkip-only": dict(use_basis_path=False, use_cycle=False, use_revin=True),
}


def run(ds, H, name, cfg, gpu, seed=SEED):
    pl.seed_everything(seed, workers=True)
    dm = ForecastDataModule(dataset=ds, root="./data", seq_len=SEQ_LEN, pred_len=H,
                            target_idx=None, batch_size=32, num_workers=0,
                            ett_calendar_split=True)
    dm.setup()
    cfg = dict(cfg)
    if cfg.get("use_cycle"):
        cfg["cycle_len"] = CYCLE[ds]
    model = GATSFv8_1(n_features=dm.n_features, seq_len=SEQ_LEN, pred_len=H,
                      target_idx=None, loss_type="huber", lr=1e-3, max_epochs=30, **cfg)
    ckpt = ModelCheckpoint(dirpath="checkpoints/_abl", filename=f"{ds}-{H}-{name}-s{seed}",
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
    ap.add_argument("--datasets", nargs="+", default=["etth2", "ettm2"],
                    help="datasets to ablate (must have a CYCLE entry)")
    ap.add_argument("--out", type=str, default=OUT, help="output CSV path")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed")
    args = ap.parse_args()
    unknown = [d for d in args.datasets if d not in CYCLE]
    if unknown:
        raise SystemExit(f"no cycle period defined for: {unknown} (known: {sorted(CYCLE)})")
    os.makedirs("results", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerow(["config", "dataset", "pred_len", "seed", "mse", "mae"])
    for name, cfg in ABL.items():
        for ds in args.datasets:
            for H in [96, 336]:
                print(f"[{name}] {ds} H={H} seed={args.seed}", flush=True)
                mse, mae = run(ds, H, name, cfg, args.gpu, args.seed)
                print(f"  => MSE={mse:.4f} MAE={mae:.4f}", flush=True)
                with open(args.out, "a", newline="") as f:
                    csv.writer(f).writerow([name, ds, H, args.seed, f"{mse:.4f}", f"{mae:.4f}"])
    print("Wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
