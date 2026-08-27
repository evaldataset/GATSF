# GATSF: Transparent Generalized Additive Time Series Forecasting

Official code release for the IEEE ICDM 2026 paper
**"Transparent Generalized Additive Time Series Forecasting at Transformer-Level Accuracy"**
by [Suan Lee](https://github.com/suanlab) (Semyung University) and Jinho Kim (Kangwon National University).

GATSF is a fully interpretable multivariate forecaster built on the GA²M framework.
Its decomposition is **output-equivalent**: summing the per-feature attributions
returns the forecast *exactly* (completeness R² = 1.000 by construction), while
matching the state-of-the-art Transformer PatchTST on the standard ETT benchmark
(mean rank 1.56 vs. 1.50) with ~12× fewer parameters.

## Repository layout

```
gatsf/                          # package
  models/_gatsf_v8_1.py         #   GATSF (FITS frequency basis + data-driven cycle)
  models/_gatsf.py              #   GATSM predecessor backbone (LegacyGATSF)
  data/_datamodule.py           #   datasets + canonical ETT calendar split (12/4/4 months)
run_levers_calendar.py          # GATSF main results
run_interpretable_calendar.py   # NAM / DLinear baselines (identical pipeline)
run_gatsm_calendar.py           # GATSM head-to-head (identical pipeline)
run_patchtst_calendar.py        # PatchTST 3-seed reproduction (identical pipeline)
run_levers_ablation.py          # component ablation
run_faithfulness_comparison_final.py  # structural vs. post-hoc faithfulness
scripts/run_shap_cost.py        # exact Shapley / KernelSHAP cost accounting
tests/test_models.py            # completeness unit tests (R²=1 reconstruction)
results/*.csv                   # per-seed logs behind every table in the paper
```

## Installation

```bash
pip install -r requirements.txt        # version floors
# or, to reproduce bit-exactly, the frozen stack:
pip install -r requirements.lock.txt   # python 3.10, torch 2.7.1+cu126
```

## Data

- **ETTh1/ETTh2/ETTm1/ETTm2**: downloaded automatically into `./data/` on first run.
- **Weather / Exchange**: download from the standard Autoformer/Informer distribution
  (https://github.com/thuml/Autoformer) and place the CSVs under `./data/`.

All experiments use the community-canonical ETT **calendar split** (12/4/4 months),
lookback T=336, and per-sample test MSE/MAE — identical to published PatchTST numbers.

## Pretrained checkpoints

Seed-42 checkpoints for every (dataset, horizon) setting (23 files, 512 MB) are
attached to the Release of this repository
(`gatsf_checkpoints_seed42.tar.gz`, tag `v1.0`). Unpack into
`checkpoints/levers_calendar/`:

```bash
mkdir -p checkpoints/levers_calendar
# download the release asset, then:
tar -xzf gatsf_checkpoints_seed42.tar.gz -C checkpoints/levers_calendar
```

Every checkpoint can also be regenerated from scratch with
`python run_levers_calendar.py --variant fits_cycle` (~2 min per ETTh setting,
~13 min per ETTm setting on one GPU; bit-reproducible at fixed seed).

`scripts/run_shap_cost.py` and the interpretability examples below read these
checkpoints directly. All other numbers can be regenerated from scratch with the
commands in the next section (runs are bit-reproducible at fixed seed).

## Reproducing every table in the paper

| Paper table | Command | Output |
|---|---|---|
| Main comparison (GATSF rows) | `python run_levers_calendar.py --gpu 0 --variant fits_cycle` | `results/gatsf_levers_calendar.csv` |
| NAM / DLinear rows | `python run_interpretable_calendar.py --gpu 0` | `results/interpretable_calendar_split.csv` |
| GATSM rows | `python run_gatsm_calendar.py --gpu 0 --norm` | `results/gatsm_calendar_split.csv` |
| PatchTST reproduction (±σ) | `python run_patchtst_calendar.py --gpu 0` | `results/patchtst_calendar_split.csv` |
| Component ablation (ETTh2/ETTm2) | `python run_levers_ablation.py --gpu 0` | `results/levers_ablation.csv` |
| Component ablation (ETTh1/ETTm1, 3 seeds) | `python run_levers_ablation.py --gpu 0 --datasets etth1 ettm1 --seed 42` | `results/levers_ablation_etth1.csv`, `..._ettm1.csv` |
| Faithfulness (completeness/consistency) | `python run_faithfulness_comparison_final.py --gpu 0` | `results/faithfulness_comparison_final.csv` |
| SHAP cost accounting | `python scripts/run_shap_cost.py --gpu 1` | `results/shap_cost.csv` |

The shipped `results/*.csv` files are the exact per-seed logs used in the paper;
every table regenerates from them.

### Headline results (ETT, calendar split, T=336, avg MSE over H∈{96,192,336,720})

| Model | ETTh1 | ETTh2 | ETTm1 | ETTm2 | ETT avg | Mean rank | Params (F=7) | Complete attribution |
|---|---|---|---|---|---|---|---|---|
| **GATSF (ours)** | 0.421 | 0.350 | 0.351 | 0.253 | **0.344** | 1.56 | 0.48M | **exact, 1 forward** |
| GATSM (predecessor) | — | — | — | — | +18.5% vs GATSF | 5.00 | 0.17M | exact, 1 forward |
| NAM | — | — | — | — | 0.368 | 3.94 | 0.40M | exact, 1 forward |
| DLinear | 0.433 | 0.365 | 0.363 | 0.260 | 0.355 | 3.00 | 0.45M | exact, 1 forward |
| PatchTST (published) | 0.417 | 0.331 | 0.352 | 0.258 | 0.339 | 1.50 | ~5–10M | post hoc (2^F forwards) |

GATSF is the best **interpretable** model on all 16 ETT settings and wins-or-ties
PatchTST on 10 of 16; on high-dimensional Weather (F=21) it beats PatchTST on 3 of
4 horizons. See the paper for full per-horizon tables and statistics.

## Interpretability: exact explanations in one forward pass

```python
import torch
from gatsf.models import GATSFv8_1

model = GATSFv8_1.load_from_checkpoint(
    "checkpoints/levers_calendar/etth2-96-s42.ckpt", map_location="cpu").eval()
x = torch.randn(1, 336, 7)  # [B, T, F] (use a real window in practice)

decomp = model.get_full_decomposition(x)   # per-feature / cycle / path / spectral terms
print(model.explain_prediction(x))         # human-readable multi-level explanation
```

The decomposition is output-equivalent: the unit tests verify that summing the
returned terms reconstructs `model(x)` to machine precision for every component
configuration used in the paper.

```bash
pytest tests/ -v   # 16 tests, includes completeness (R²=1) checks
```

## Citation

```bibtex
@inproceedings{lee2026gatsf,
  title     = {Transparent Generalized Additive Time Series Forecasting at Transformer-Level Accuracy},
  author    = {Lee, Suan and Kim, Jinho},
  booktitle = {IEEE International Conference on Data Mining (ICDM)},
  year      = {2026}
}
```

## Acknowledgment

This work was supported by the Ministry of Science and ICT and the National Research
Foundation of Korea (NRF) grant funded by the Korean government (MSIT)
(No. RS-2026-25498341).

## License

MIT (see `LICENSE`).
