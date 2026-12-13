# TN (Total Nitrogen) Prediction Extension

This project additionally supports **total nitrogen (TN, 总氮 mg/L) prediction**
alongside the original dissolved oxygen (DO) prediction. The DO codebase,
configs, and data layout are unchanged; all TN content lives in separate
folders so the two tasks never overwrite each other's outputs.

## What was added

| Path | Content |
|---|---|
| `configs/TN/` | 9 TN experiment configs (LSTM / BiLSTM / CNN / iTransformer, 4-station, 5-station, and Fuxing-specific) |
| `data_TN/train/`, `data_TN/test/` | Station workbooks for TN prediction (5 stations, same station names as the DO data) |
| `run_tn_comparison.py` | One-command runner: baseline vs DS-WQF for all 4 backbones × 5 stations × 10 matched seeds, with auto-aggregation and figures |
| `README_TN.md` | This file |

## TN data

The TN workbooks are located in `data_TN/train/<Station>_train.xlsx` and
`data_TN/test/<Station>_test.xlsx` for GuanYan, HuangShaWan, BaiShaZhou,
FuXing, and DaRongJiang.

Input features (5): 水温℃, pH值无量纲, 总氮mg/L, 电导率μs/cm, 浊度NTU
Target column: 总氮mg/L

## Run a TN experiment

Single backbone, 4 main stations (GuanYan, HuangShaWan, BaiShaZhou,
DaRongJiang), baseline vs DS-WQF:

```bash
python run_experiments.py --config configs/TN/4stations.yaml --backbone lstm
```

Fuxing (station-specific hyperparameters, eps=0.01, lambda_s=0.2):

```bash
python run_experiments.py --config configs/TN/experiment_fuxing.yaml --backbone lstm
```

All backbones at once, with aggregation, metrics tables, improvement
percentages, and figures (outputs to `jizhunduibi_TN/`):

```bash
python run_tn_comparison.py
```

Useful options:

```bash
python run_tn_comparison.py --seeds 1234            # quick single-seed run
python run_tn_comparison.py --backbones lstm cnn    # subset of backbones
python run_tn_comparison.py --skip-train            # re-aggregate existing runs
```

## Hyperparameter notes

- `configs/TN/4stations.yaml` (LSTM/BiLSTM): `epsilon_f = epsilon_s = 0.05`,
  `lambda_s = 0.1` (lr 1e-4, weight decay 1e-5, 10 matched seeds).
- `configs/TN/4stations_cnn.yaml`: per-backbone tuned `epsilon_f = epsilon_s
  = 0.1`, `lambda_s = 0.05`.
- `configs/TN/4stations_itransformer.yaml`: per-backbone tuned
  `epsilon_f = epsilon_s = 0.01`, `lambda_s = 0.1`.
- `configs/TN/experiment_fuxing.yaml`: Fuxing station-specific
  `epsilon_f = epsilon_s = 0.01`, `lambda_s = 0.2` (all backbones).
- To reproduce the unified protocol used for the paper's final TN tables
  (all four backbones with `epsilon_f = epsilon_s = 0.05`, `lambda_s = 0.1`
  on the four main stations; Fuxing keeps 0.01/0.2), run
  `run_tn_comparison.py`, which drives every backbone through
  `configs/TN/4stations.yaml` and `configs/TN/experiment_fuxing.yaml`
  regardless of the per-backbone config files.

## DO / TN coexistence

- DO experiments keep using `configs/*.yaml` and `data/train`,
  `data/test` exactly as before; outputs go to `outputs_10seeds/...`.
- TN experiments use `configs/TN/*.yaml` and `data_TN/`; outputs go to
  `outputs_TN*/...` (or `jizhunduibi_TN/` for the batch runner).
