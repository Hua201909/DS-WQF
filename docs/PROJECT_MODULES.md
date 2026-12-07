# Project Module Guide

## Entry points

- `run_experiments.py`: runs the clean-baseline versus full DS-WQF comparison for one selected backbone, all configured stations, and the matched seed list.
- `run_ablation.py`: runs the three additional ablation objectives for one selected backbone using the same stations and seeds.
- `run_robustness.py`: evaluates completed baseline and DS-WQF checkpoints under matched input corruptions and parameter perturbations.
- `run_all_models_allstations.sh` / `.bat`: executes the full five-backbone reviewer-response pipeline, including completeness checks and result aggregation.

## Core modules

- `src/dswqf/config.py`: validates model IDs, optional backbone selection, seed lists, and data settings.
- `src/dswqf/data.py`: loads station-specific train/test workbooks, matches Excel headers, splits the development workbook chronologically, fits scalers on the training partition, and builds sequence-to-one loaders.
- `src/dswqf/models.py`: defines the LSTM, BiLSTM, CNN, TimeMixer, and iTransformer forecasting backbones.
- `src/dswqf/methods.py`: implements the clean baseline, FGSM, clean-gradient parameter-only, FGSM-guided parameter-only, and full two-branch DS-WQF objectives.
- `src/dswqf/tuning.py`: generates validation-only grids for `epsilon_f`, `epsilon_s`, and `lambda_s`.
- `src/dswqf/engine.py`: performs validation-based early stopping, optional validation-only grid search, test evaluation, prediction export, metric summaries, runtime measurement, and configuration-fingerprinted resume.
- `src/dswqf/metrics.py`: calculates RMSE, MAE, SMAPE, mean/sample-standard-deviation summaries, and paired seed-level tests for the three retained ablation comparisons, with confidence intervals and Holm correction.

## Full DS-WQF implementation

The full objective is `L_clean + lambda_s * L_guided_joint`. The FGSM adversarial loss supplies the parameter-gradient direction but is not directly added to the objective. The parameter perturbation is global-L2 normalized and detached before the guided loss is evaluated.

## Data scope

The five active monitoring workbooks are not included in this source package. The required filenames and locations are listed in `README_REVIEWER_EXPERIMENTS.md`. Raw monitoring workbooks are excluded from version control.
