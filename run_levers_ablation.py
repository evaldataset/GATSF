#!/usr/bin/env python3
"""Component ablation of the improved GATSF (fits+cycle) on the ETT calendar split.
Configs: Full (RevIN+Cycle+FITS+LinSkip), -Cycle, -FreqBasis (LinSkip path only),
-RevIN, LinSkip-only. ETTh2/ETTm2, H=96/336, seed 42. -> results/levers_ablation.csv
Run: python run_levers_ablation.py --gpu 0
"""
import argparse, csv, gc, os, warnings
warnings.filterwarnings("ignore")
import torch, pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from gatsf.models import GATSFv8_1
from gatsf.data import ForecastDataModule
torch.set_float32_matmul_precision("high")

SEQ_LEN, SEED = 336, 42
CYCLE = {"etth2": 24, "ettm2": 96}
OUT = "results/levers_ablation.csv"
ABL = {
    "Full":         dict(basis_type="fits", use_cycle=True,  use_revin=True),
    "-Cycle":       dict(basis_type="fits", use_cycle=False, use_revin=True),
    "-FreqBasis":   dict(use_basis_path=False, use_cycle=True, use_revin=True),
    "-RevIN":       dict(basis_type="fits", use_cycle=True,  use_revin=False),
    "LinSkip-only": dict(use_basis_path=False, use_cycle=False, use_revin=True),
}


def run(ds, H, name, cfg, gpu):
    pl.seed_everything(SEED, workers=True)
    dm = ForecastDataModule(dataset=ds, root="./data", seq_len=SEQ_LEN, pred_len=H,
                            target_idx=None, batch_size=32, num_workers=0,
                            ett_calendar_split=True)
    dm.setup()
    cfg = dict(cfg)
    if cfg.get("use_cycle"):
        cfg["cycle_len"] = CYCLE[ds]
    model = GATSFv8_1(n_features=dm.n_features, seq_len=SEQ_LEN, pred_len=H,
                      target_idx=None, loss_type="huber", lr=1e-3, max_epochs=30, **cfg)
    ckpt = ModelCheckpoint(dirpath="checkpoints/_abl", filename=f"{ds}-{H}-{name}",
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
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    with open(OUT, "w", newline="") as f:
        csv.writer(f).writerow(["config", "dataset", "pred_len", "mse", "mae"])
    for name, cfg in ABL.items():
        for ds in ["etth2", "ettm2"]:
            for H in [96, 336]:
                print(f"[{name}] {ds} H={H}", flush=True)
                mse, mae = run(ds, H, name, cfg, args.gpu)
                print(f"  => MSE={mse:.4f} MAE={mae:.4f}", flush=True)
                with open(OUT, "a", newline="") as f:
                    csv.writer(f).writerow([name, ds, H, f"{mse:.4f}", f"{mae:.4f}"])
    print("Wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
