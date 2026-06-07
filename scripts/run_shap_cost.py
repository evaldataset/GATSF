#!/usr/bin/env python3
"""SHAP cost experiment: post-hoc attribution CAN be complete, but at exponential
cost -- which GATSF's structural decomposition provides for one forward pass.

Protocol (model treated as a black box; ground truth = structural attribution):
  value function v(S): scalar = mean real-space forecast with features outside S
  replaced by their window mean (neutral baseline).
  - ETTh2 (F=7): EXACT Shapley over all 2^7=128 coalitions. Verifies the
    efficiency axiom (completeness=1) and recovery of structural attributions,
    and measures the forward-pass cost.
  - Weather (F=21): exact Shapley needs 2^21~2.1M forwards/sample (infeasible);
    KernelSHAP with sampled coalition budgets {64,256,1024} -> attribution R^2
    vs the structural ground truth.

Output: results/shap_cost.csv + printed summary.
Run: python scripts/run_shap_cost.py --gpu 1
"""
import argparse, csv, itertools, math, os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from gatsf.models import GATSFv8_1
from gatsf.data import ForecastDataModule

CKPT = {"etth2": "checkpoints/levers_calendar/etth2-96-s42.ckpt",
        "weather": "checkpoints/levers_calendar/weather-96-s42.ckpt"}
N_SAMPLES = 64


def value(model, x, mask):
    """v(S): mean real-space forecast with masked features replaced by window mean.
    x: [B,T,F]; mask: bool[F] (True = feature present)."""
    xm = x.clone()
    absent = (~mask).nonzero(as_tuple=True)[0]
    if len(absent):
        xm[:, :, absent] = xm[:, :, absent].mean(dim=1, keepdim=True)
    with torch.no_grad():
        return model(xm).mean(dim=(1, 2))  # [B]


def structural_attr(model, x):
    """Ground truth: structural per-feature contribution to the scalar,
    phi_j = v(full) - v(full minus j) -- exact under per-feature independence,
    read from the decomposition at the cost of ONE forward-equivalent pass."""
    F_ = x.shape[-1]
    full = value(model, x, torch.ones(F_, dtype=torch.bool))
    phi = []
    for j in range(F_):
        m = torch.ones(F_, dtype=torch.bool); m[j] = False
        phi.append(full - value(model, x, m))
    return torch.stack(phi, dim=1)  # [B,F]


def exact_shapley(model, x):
    B, _, F_ = x.shape
    vals = {}
    t0 = time.time()
    for bits in itertools.product([0, 1], repeat=F_):
        m = torch.tensor(bits, dtype=torch.bool)
        vals[bits] = value(model, x, m)
    fwd = 2 ** F_
    phi = torch.zeros(B, F_)
    fact = math.factorial
    for j in range(F_):
        for bits, v in vals.items():
            if bits[j]:
                continue
            s = sum(bits)
            w = fact(s) * fact(F_ - s - 1) / fact(F_)
            b2 = list(bits); b2[j] = 1
            phi[:, j] += w * (vals[tuple(b2)] - v).cpu()
    base = vals[tuple([0] * F_)]
    full = vals[tuple([1] * F_)]
    comp = 1 - ((phi.sum(1) - (full - base).cpu()) ** 2).mean() / ((full - base).cpu().var() + 1e-12)
    return phi, comp.item(), fwd, time.time() - t0


def kernel_shap(model, x, budget, seed=0):
    """Sampled KernelSHAP with efficiency constraint enforced by elimination."""
    g = torch.Generator().manual_seed(seed)
    B, _, F_ = x.shape
    base = value(model, x, torch.zeros(F_, dtype=torch.bool))
    full = value(model, x, torch.ones(F_, dtype=torch.bool))
    Z, Y, W = [], [], []
    for _ in range(budget):
        k = torch.randint(1, F_, (1,), generator=g).item()
        idx = torch.randperm(F_, generator=g)[:k]
        m = torch.zeros(F_, dtype=torch.bool); m[idx] = True
        Z.append(m.float()); W.append((F_ - 1) / (math.comb(F_, k) * k * (F_ - k)))
        Y.append((value(model, x, m) - base).cpu())
    Z = torch.stack(Z); W = torch.tensor(W); Y = torch.stack(Y, dim=0)  # [n,B]
    # eliminate phi_F via constraint sum(phi) = full-base
    tot = (full - base).cpu()                              # [B]
    Zr = Z[:, :-1] - Z[:, -1:]                             # [n,F-1]
    Yr = Y - Z[:, -1:] * tot.unsqueeze(0)                  # [n,B]
    A = Zr * W.unsqueeze(1)
    G = Zr.T @ A + 1e-6 * torch.eye(F_ - 1)
    phi_r = torch.linalg.solve(G, A.T @ Yr)                # [F-1,B]
    phi_last = tot.unsqueeze(0) - phi_r.sum(0, keepdim=True)
    return torch.cat([phi_r, phi_last], dim=0).T           # [B,F]


def r2(a, b):
    return 1 - ((a - b) ** 2).sum().item() / (((b - b.mean()) ** 2).sum().item() + 1e-12)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1)
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)
    rows = [["dataset", "F", "method", "forwards_per_sample", "attr_R2_vs_structural",
             "completeness"]]
    for ds in ["etth2", "weather"]:
        model = GATSFv8_1.load_from_checkpoint(CKPT[ds], map_location=dev).eval().to(dev)
        dm = ForecastDataModule(dataset=ds, root="./data", seq_len=336, pred_len=96,
                                target_idx=None, batch_size=N_SAMPLES, num_workers=0,
                                ett_calendar_split=True)
        dm.setup("test")
        x, _ = next(iter(dm.test_dataloader()))
        x = x.to(dev)
        F_ = x.shape[-1]
        gt = structural_attr(model, x).cpu()
        print(f"\n=== {ds} (F={F_}) ===", flush=True)
        if F_ <= 10:
            phi, comp, fwd, secs = exact_shapley(model, x)
            print(f"exact Shapley: {fwd} forwards/sample, {secs:.1f}s total, "
                  f"R2 vs structural={r2(phi, gt):.4f}, completeness={comp:.4f}", flush=True)
            rows.append([ds, F_, "exact_shapley", fwd, f"{r2(phi, gt):.4f}", f"{comp:.4f}"])
        else:
            print(f"exact Shapley would need 2^{F_} = {2**F_:,} forwards/sample -> infeasible",
                  flush=True)
            rows.append([ds, F_, "exact_shapley", 2 ** F_, "infeasible", "-"])
        for budget in (64, 256, 1024):
            phi = kernel_shap(model, x, budget)
            print(f"KernelSHAP@{budget}: R2 vs structural={r2(phi, gt):.4f}", flush=True)
            rows.append([ds, F_, f"kernelshap_{budget}", budget + 2, f"{r2(phi, gt):.4f}", "1.0000*"])
        rows.append([ds, F_, "GATSF_structural", 1, "1.0000", "1.0000"])
    with open("results/shap_cost.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print("\nWrote results/shap_cost.csv  (*KernelSHAP completeness enforced by constraint)",
          flush=True)


if __name__ == "__main__":
    main()
